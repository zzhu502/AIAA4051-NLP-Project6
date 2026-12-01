"""Unit tests for infrastructure-agnostic build_formal_data.py, run_formal_track.py & reporting.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import build_formal_data
import run_formal_track
from p6_core import (
    ContractError,
    CostLedger,
    Feedback,
    ModelCallResult,
    SplitQuota,
    TaskView,
    audit_dataset,
    build_dataset,
    execute,
    file_sha256,
    format_stcot_target,
    format_verdict,
    generate_synthetic_pool,
    sha256_canon,
    shortest_path,
)
from p6_models import ModelRunner, RenderedPrompt
from p6_models.reporting import (
    compute_pareto_frontier,
    paired_cluster_bootstrap_macro_f1_ci,
    select_primary_baseline,
)
from p6_upstream import OFFICIAL_EXECUTOR_SHA256, task_to_upstream_world
from p6_upstream.ppnl_importer import OFFICIAL_6X6_FILES


SMALL_TEST_QUOTAS: Dict[str, SplitQuota] = {
    "train": SplitQuota(
        env_count=None,
        generate=16,
        verify_optimal=6,
        verify_nonoptimal=6,
        verify_invalid_per_reason=(3, 3, 3, 3),
        repair_per_reason=(4, 4, 4, 4),
        is_double_error=False,
        control_length_bins=False,
    ),
    "dev": SplitQuota(
        env_count=6,
        generate=6,
        verify_optimal=3,
        verify_nonoptimal=3,
        verify_invalid_per_reason=(2, 2, 1, 1),
        repair_per_reason=(2, 2, 2, 2),
        is_double_error=False,
        control_length_bins=True,
    ),
    "test_id": SplitQuota(
        env_count=6,
        generate=6,
        verify_optimal=3,
        verify_nonoptimal=3,
        verify_invalid_per_reason=(2, 2, 1, 1),
        repair_per_reason=(2, 2, 2, 2),
        is_double_error=False,
        control_length_bins=True,
    ),
    "test_ood": SplitQuota(
        env_count=6,
        generate=6,
        verify_optimal=3,
        verify_nonoptimal=3,
        verify_invalid_per_reason=(2, 2, 1, 1),
        repair_per_reason=(2, 2, 2, 2),
        is_double_error=True,
        control_length_bins=True,
    ),
}


class _DeterministicMockRunner(ModelRunner):
    """Pure-CPU deterministic runner simulating zero-shot, M0, and M3 behavior cleanly."""

    def __init__(self, *, model_id: str, quality_tier: str, is_m3: bool) -> None:
        self._model_id = model_id
        self._quality_tier = quality_tier
        self._is_m3 = is_m3
        self._ckpt_hash = sha256_canon({"model_id": model_id, "tier": quality_tier, "m3": is_m3})
        self._cfg_hash = sha256_canon({"do_sample": False, "num_beams": 1, "mock": True})

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def checkpoint_hash(self) -> str:
        return self._ckpt_hash

    @property
    def config_hash(self) -> str:
        return self._cfg_hash

    def generate_plan(
        self, task: TaskView, prompt: RenderedPrompt, *, sample_id: str, request_id: str
    ) -> ModelCallResult:
        if self._quality_tier == "zero_shot":
            raw = "walk north"
        elif self._is_m3 or self._quality_tier == "strong":
            # Solve even-indexed samples, fail odd-indexed cleanly so E2E repair can rescue them
            num = int(sample_id.rsplit("_", 1)[-1])
            ref = shortest_path(task) or ["right"]
            raw = " ".join(ref) if (num % 2 == 0) else "down down"
        else:
            raw = "up"
        return ModelCallResult(
            request_id=request_id,
            status="ok",
            raw_text=raw,
            error_code=None,
            finish_reason="eos",
            input_tokens=80,
            output_tokens=6,
            latency_ms=1.5,
            model_id=self._model_id,
            checkpoint_hash=self._ckpt_hash,
            config_hash=self._cfg_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def verify_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        # Note: MockRunner must NOT call p6_core.executor.execute() because verify_plan
        # runs inside forbid_online_executor()! Compute a simple public-input-only simulation.
        cot_style = prompt.options.get("cot_style")
        r, c = task.start
        gr, gc = task.goal
        moves = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
        trace = [(r, c)]
        valid = True
        step = None
        reason = None
        for idx, act in enumerate(candidate_actions, start=1):
            if act not in moves:
                valid, step, reason = False, idx, "illegal_action"
                break
            dr, dc = moves[act]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < task.height and 0 <= nc < task.width):
                valid, step, reason = False, idx, "out_of_bounds"
                trace.append((nr, nc))
                break
            if task.cells[nr][nc] == 1:
                valid, step, reason = False, idx, "collision"
                trace.append((nr, nc))
                break
            r, c = nr, nc
            trace.append((r, c))
        if valid and (r, c) != (gr, gc):
            valid, step, reason = False, len(candidate_actions) + 1, "goal_not_reached"

        # Simulate weaker plain/M0 vs stronger numbered/M3
        if cot_style is None:
            if self._quality_tier == "weak":
                raw = "valid"
            else:
                raw = format_verdict(valid, step, reason)
        else:
            if not prompt.options.get("numbered_actions", True) and not valid:
                # Plain verify occasionally reports late step
                raw = f"0:{task.start[0]},{task.start[1]} 1:{task.start[0]},{task.start[1]}! || invalid | step={min(len(candidate_actions), (step or 1) + 1)} | reason={reason}"
            else:
                # Build exact indexed trace string
                parts = [f"0:{trace[0][0]},{trace[0][1]}"]
                if valid:
                    for k in range(1, len(trace)):
                        suf = "=G" if k == len(trace) - 1 else ""
                        parts.append(f"{k}:{trace[k][0]},{trace[k][1]}{suf}")
                    raw = f"{' '.join(parts)} || valid"
                elif reason in ("collision", "out_of_bounds"):
                    for k in range(1, len(trace)):
                        suf = "!" if k == len(trace) - 1 else ""
                        parts.append(f"{k}:{trace[k][0]},{trace[k][1]}{suf}")
                    raw = f"{' '.join(parts)} || invalid | step={step} | reason={reason}"
                elif reason == "illegal_action":
                    for k in range(1, len(trace)):
                        parts.append(f"{k}:{trace[k][0]},{trace[k][1]}")
                    parts.append(f"{step}:?")
                    raw = f"{' '.join(parts)} || invalid | step={step} | reason=illegal_action"
                else:
                    for k in range(1, len(trace)):
                        parts.append(f"{k}:{trace[k][0]},{trace[k][1]}")
                    parts.append(f"{step}:END!")
                    raw = f"{' '.join(parts)} || invalid | step={step} | reason=goal_not_reached"

        return ModelCallResult(
            request_id=request_id,
            status="ok",
            raw_text=raw,
            error_code=None,
            finish_reason="eos",
            input_tokens=160 if prompt.options.get("numbered_actions") else 150,
            output_tokens=28 if cot_style else 8,
            latency_ms=2.0,
            model_id=self._model_id,
            checkpoint_hash=self._ckpt_hash,
            config_hash=self._cfg_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def repair_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        feedback: Feedback,
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        ref = shortest_path(task) or ["right"]
        # M3 succeeds when coordinates are present; fails one item when state_null
        num = int(sample_id.rsplit("_", 1)[-1])
        if self._is_m3:
            if feedback.format == "state_null" and num == 1:
                raw = "up"
            elif ":r1:" in request_id and "test_ood" in sample_id and num == 2:
                # Fail Round 1, succeed Round 2 -> exercises K=1->K=2 rescue!
                raw = "up"
            else:
                raw = " ".join(ref)
        elif self._quality_tier == "strong":
            raw = " ".join(ref) if (num % 2 == 1) else "up"
        else:
            raw = "up"
        return ModelCallResult(
            request_id=request_id,
            status="ok",
            raw_text=raw,
            error_code=None,
            finish_reason="eos",
            input_tokens=170,
            output_tokens=6,
            latency_ms=1.8,
            model_id=self._model_id,
            checkpoint_hash=self._ckpt_hash,
            config_hash=self._cfg_hash,
            prompt_hash=prompt.prompt_hash,
        )


class TestFormalScriptsAndReporting(unittest.TestCase):
    def test_no_hardcoded_machine_paths_in_new_scripts(self) -> None:
        for rel in ("scripts/build_formal_data.py", "scripts/run_formal_track.py"):
            src = (ROOT_DIR / rel).read_text(encoding="utf-8")
            self.assertNotIn("/home/zzhu", src, f"Hardcoded machine path found in {rel}")
            self.assertNotIn(".cache/ppnl_official", src, f"Hardcoded cache path found in {rel}")

    def test_primary_selection_formula_and_smallest_param_tiebreak(self) -> None:
        cands = [
            {
                "model_key": "flan_t5_base",
                "model_id": "google/flan-t5-base",
                "n_params": 247577856,
                "dev_run_id": "formal-t5b-dev",
                "checkpoint_hash": "a" * 64,
                "config_hash": "b" * 64,
                "gen_sr": 0.30,
                "verify_macro_f1": 0.60,
                "ctrl_repair_e_sr": 0.30,
            },
            {
                "model_key": "flan_t5_small",
                "model_id": "google/flan-t5-small",
                "n_params": 76961152,
                "dev_run_id": "formal-t5s-dev",
                "checkpoint_hash": "c" * 64,
                "config_hash": "d" * 64,
                "gen_sr": 0.30,
                "verify_macro_f1": 0.60,
                "ctrl_repair_e_sr": 0.30,
            },
            {
                "model_key": "bart_base",
                "model_id": "facebook/bart-base",
                "n_params": 139420416,
                "dev_run_id": "formal-bart-dev",
                "checkpoint_hash": "e" * 64,
                "config_hash": "f" * 64,
                "gen_sr": 0.10,
                "verify_macro_f1": 0.50,
                "ctrl_repair_e_sr": 0.20,
            },
        ]
        sel = select_primary_baseline(
            cands,
            track="formal",
            dataset_version="formal-v2.2-test",
            data_manifest_sha256="0" * 64,
        )
        # Exact tie (0.4000 == 0.4000) MUST pick smaller parameter model (flan_t5_small)
        self.assertEqual(sel["selected_model_key"], "flan_t5_small")
        self.assertAlmostEqual(sel["selected_score_dev"], 0.4, places=6)

        pareto = compute_pareto_frontier(
            [
                {"model_key": "small", "q": 0.40, "c": 100.0},
                {"model_key": "base", "q": 0.40, "c": 300.0},
                {"model_key": "large", "q": 0.55, "c": 500.0},
            ],
            quality_key="q",
            cost_key="c",
        )
        self.assertTrue(pareto["small"])
        self.assertFalse(pareto["base"])  # dominated by small
        self.assertTrue(pareto["large"])

    def test_paired_cluster_bootstrap_macro_f1_ci(self) -> None:
        gold = {f"s{i}": ("valid" if i < 10 else "invalid") for i in range(20)}
        pred_a = dict(gold)  # perfect F1 = 1.0
        pred_b = {k: ("valid" if i < 15 else "invalid") for i, k in enumerate(gold)}  # lower F1
        env_map = {f"s{i}": f"env_{i % 5}" for i in range(20)}
        ci = paired_cluster_bootstrap_macro_f1_ci(
            gold, pred_a, pred_b, env_map, n_resamples=400, base_seed=405106
        )
        self.assertGreater(ci["point_diff"], 0.0)
        self.assertLessEqual(ci["ci_low"], ci["point_diff"])
        self.assertGreaterEqual(ci["ci_high"], ci["point_diff"])
        self.assertEqual(ci["n_clusters"], 5)

    def test_build_formal_data_gates_and_layer2_parity_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Missing PPNL dir -> ContractError
            with self.assertRaises(ContractError):
                build_formal_data.build_formal_dataset(
                    ppnl_dir=tmp_path / "does_not_exist",
                    output_dir=tmp_path / "out_bad",
                )

            # 2. Synthetic 4-file PPNL directory (strictly synthetic, never reading real official dev/test!)
            envs, tasks_by_env, _ = generate_synthetic_pool(
                num_envs=30, tasks_per_env=8, base_seed=999001
            )
            sg_dir = tmp_path / "ppnl_mock" / "single_goal"
            sg_dir.mkdir(parents=True)
            all_records = []
            for eh in sorted(tasks_by_env.keys()):
                for rec in tasks_by_env[eh]:
                    all_records.append(
                        {
                            "world": task_to_upstream_world(rec.task),
                            "start": [rec.task.start[0], rec.task.start[1]],
                            "goals": [[rec.task.goal[0], rec.task.goal[1]]],
                        }
                    )
            for idx, (fname, _) in enumerate(OFFICIAL_6X6_FILES):
                chunk = all_records[idx::4]
                (sg_dir / fname).write_text(json.dumps(chunk), encoding="utf-8")

            # 3. Tampered executor SHA-256 must fail loudly before building
            bad_exec = tmp_path / "bad_executor.py"
            bad_exec.write_text("def is_goal(g, p, a, nx, ny):\n    return 0\n", encoding="utf-8")
            with self.assertRaises(ContractError):
                build_formal_data.build_formal_dataset(
                    ppnl_dir=tmp_path / "ppnl_mock",
                    output_dir=tmp_path / "out_tampered",
                    executor_path=bad_exec,
                    quotas=SMALL_TEST_QUOTAS,
                )

            # 4. Valid Layer-2 build (uses real PPNL_EXECUTOR_PATH + OFFICIAL_EXECUTOR_SHA256 when set!)
            real_exec_env = os.environ.get("PPNL_EXECUTOR_PATH")
            if real_exec_env and Path(real_exec_env).is_file():
                exec_to_use = Path(real_exec_env)
                exp_sha = OFFICIAL_EXECUTOR_SHA256
            else:
                # Fallback pure-stdlib 5-arg reference matching upstream semantics for offline unit runs
                exec_to_use = tmp_path / "ppnl_mock" / "evaluate" / "executor-point-sg.py"
                exec_to_use.parent.mkdir(parents=True, exist_ok=True)
                exec_to_use.write_text(
                    "raise RuntimeError('Top-level must NEVER run')\n"
                    "def is_goal(grid, pos, actions, nx, ny):\n"
                    "    x, y = pos\n"
                    "    for tok in actions.split():\n"
                    "        if tok == 'up': x -= 1\n"
                    "        elif tok == 'down': x += 1\n"
                    "        elif tok == 'left': y -= 1\n"
                    "        elif tok == 'right': y += 1\n"
                    "        else: continue\n"
                    "        if not (0 <= x < nx and 0 <= y < ny): return 0\n"
                    "        if grid[x][y] == 1: return 2\n"
                    "    return 1 if grid[x][y] == 3 else 0\n",
                    encoding="utf-8",
                )
                exp_sha = file_sha256(exec_to_use)

            out_ds = tmp_path / "formal_ds"
            hash_export = tmp_path / "official_hashes.txt"
            res = build_formal_data.build_formal_dataset(
                ppnl_dir=tmp_path / "ppnl_mock",
                output_dir=out_ds,
                executor_path=exec_to_use,
                expected_executor_sha256=exp_sha,
                quotas=SMALL_TEST_QUOTAS,
                export_env_hashes_file=hash_export,
            )
            self.assertEqual(res["track"], "formal")
            self.assertEqual(res["layer2_parity_audit"]["layer"], "layer2_real_file_ast")
            self.assertEqual(res["layer2_parity_audit"]["executor_sha256"], exp_sha)
            self.assertEqual(res["layer2_parity_audit"]["canonical_mismatches"], 0)
            self.assertGreater(res["layer2_parity_audit"]["canonical_checked"], 0)
            self.assertTrue((out_ds / "build_cost_ledger.jsonl").is_file())
            self.assertEqual(len(hash_export.read_text(encoding="utf-8").splitlines()), 30)

            manifest = json.loads((out_ds / "data_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["upstream_metadata"]["layer2_parity_audit"]["canonical_mismatches"], 0
            )
            audit_dataset(out_ds)

    def test_run_formal_track_isolation_and_closed_loop_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_prac"
            envs, tasks_by_env, _ = generate_synthetic_pool(
                num_envs=30, tasks_per_env=8, base_seed=777001
            )
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="practice",
                dataset_version="prac-v2.2-unittest",
                base_seed=405106,
                quotas=SMALL_TEST_QUOTAS,
            )

            specs = (
                run_formal_track.BaselineModelSpec("flan_t5_small", "mock/flan-t5-small", 1e-3),
                run_formal_track.BaselineModelSpec("flan_t5_base", "mock/flan-t5-base", 5e-4),
                run_formal_track.BaselineModelSpec("bart_base", "mock/bart-base", 8e-5),
            )

            # 1. Cross-track guard: practice dataset with --track formal MUST raise ContractError!
            with self.assertRaises(ContractError):
                run_formal_track.run_formal_experiment(
                    track="formal",
                    dataset_dir=ds_dir,
                    output_dir=tmp_path / "bad_track",
                    baseline_specs=specs,
                )

            # 2. >3 epochs guard
            with self.assertRaises(ContractError):
                run_formal_track.run_formal_experiment(
                    track="practice",
                    dataset_dir=ds_dir,
                    output_dir=tmp_path / "bad_ep",
                    baseline_specs=specs,
                    epochs=4.0,
                )

            # 3. Full closed-loop rehearsal with pure-CPU MockModelRunner
            params_map = {
                "mock/flan-t5-small": 76961152,
                "mock/flan-t5-base": 247577856,
                "mock/bart-base": 139420416,
            }
            ds_sha = file_sha256(ds_dir / "data_manifest.json")

            def _mock_train(cfg: Any, dataset_dir: Path, output_dir: Path, pb: Any, ledger: CostLedger) -> Dict[str, Any]:
                del dataset_dir, pb, ledger
                final_dir = output_dir / "final_model"
                final_dir.mkdir(parents=True, exist_ok=True)
                (final_dir / "config.json").write_text("{}", encoding="utf-8")
                manifest = {
                    "schema_version": "2.0",
                    "contract_version": "2.2",
                    "data_manifest_sha256": ds_sha,
                    "config": {
                        "model_id": cfg.model_id,
                        "training_regime": cfg.training_regime,
                        "task_subset": cfg.task_subset,
                        "verify_cot_style": cfg.verify_cot_style,
                        "repair_use_state": cfg.repair_use_state,
                        "numbered_actions": cfg.numbered_actions,
                        "num_train_epochs": cfg.num_train_epochs,
                        "seed": cfg.seed,
                        "track": cfg.track,
                    },
                    "model_info": {"model_id": cfg.model_id, "n_params": params_map[cfg.model_id]},
                    "training_metrics": {
                        "wall_seconds": 10.0 if "small" in cfg.model_id else 25.0,
                        "peak_vram_allocated_mb": 1024.0,
                        "peak_vram_reserved_mb": 1280.0,
                    },
                    "checkpoint_dir": str(final_dir),
                    "checkpoint_hash": sha256_canon({"ckpt": str(output_dir)}),
                }
                (output_dir / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                return manifest

            def _mock_runner_factory(
                ckpt_spec: str | Mapping[str, str], base_model_id: str, max_input_tokens: int
            ) -> ModelRunner:
                del max_input_tokens
                if isinstance(ckpt_spec, str) and ckpt_spec == base_model_id:
                    return _DeterministicMockRunner(model_id=base_model_id, quality_tier="zero_shot", is_m3=False)
                is_m3 = isinstance(ckpt_spec, str) and "M3_" in ckpt_spec
                tier = "strong" if "flan-t5-base" in base_model_id else "weak"
                return _DeterministicMockRunner(model_id=base_model_id, quality_tier=tier, is_m3=is_m3)

            out_dir = tmp_path / "rehearsal_run"
            bundle = run_formal_track.run_formal_experiment(
                track="practice",
                dataset_dir=ds_dir,
                output_dir=out_dir,
                baseline_specs=specs,
                bootstrap_resamples=200,
                device_bucket="cpu",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner_factory,
            )

            # Verify all exported files exist and carry exact contract structure
            for fname in (
                "primary_selection.json",
                "run_manifest.json",
                "cost_ledger.jsonl",
                "summary_bundle.json",
                "summary_tables.md",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"Missing exported file {fname}")

            sel = bundle["primary_selection"]
            self.assertEqual(sel["selected_model_key"], "flan_t5_base")
            self.assertTrue(sel["sealed_test_not_yet_loaded"])
            self.assertEqual(len(bundle["pareto_baselines"]), 3)
            self.assertGreaterEqual(len(bundle["case_studies"]), 2)

            # Verify E zero-regression & K=1->2 transition identity on all rows
            self.assertGreaterEqual(len(bundle["iterative_transitions_m_k"]), 8)
            for row in bundle["iterative_transitions_m_k"]:
                self.assertTrue(row["identity_verified"])
                if row["condition"].startswith("E"):
                    self.assertEqual(row["n_regressed"], 0)

            # Verify shared InitialGenCache dual accounting (standalone calls > actual calls)
            cpu_cost = bundle["cost_ledger_summary"]["by_device_bucket"]["cpu"]
            self.assertGreater(
                cpu_cost["standalone_equivalent_spend"]["model_calls"],
                cpu_cost["actual_spend"]["model_calls"],
            )

            # Verify Markdown tables contain all 8 sections
            md = (out_dir / "summary_tables.md").read_text(encoding="utf-8")
            for heading in (
                "## 1. Three-Baseline Quality–Cost Pareto Table",
                "## 2. Frozen Primary Model Main Results",
                "## 3. Paired `env_hash`-Clustered Bootstrap 95% CIs",
                "## 4. Focused Ablations & Causal Diagnostics",
                "## 5. Error Order × Repair Rounds",
                "## 6. `test_ood` Stratified Breakdown",
                "## 7. `CostLedger` Dual-Accounting Table",
                "## 8. Deterministic Full-Chain Repair Case Studies",
            ):
                self.assertIn(heading, md)

            # 4. Verify cross-track reuse fails loudly!
            with self.assertRaises(ContractError):
                run_formal_track.validate_reused_checkpoint(
                    ckpt_root=out_dir / "checkpoints" / "flan_t5_base" / "pt_generate",
                    expected_track="formal",
                    expected_data_manifest_sha256=ds_sha,
                    expected_model_id="mock/flan-t5-base",
                    expected_training_regime="per_task",
                    expected_task_subset="generate",
                    expected_verify_cot_style=None,
                    expected_repair_use_state=False,
                    expected_numbered_actions=True,
                    expected_seed=405106,
                )

            # 5. Verify same-track reuse works with 0 trainer invocations!
            out_dir2 = tmp_path / "rehearsal_reuse"
            train_calls = []

            def _should_not_train(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                train_calls.append(1)
                return _mock_train(*args, **kwargs)

            run_formal_track.run_formal_experiment(
                track="practice",
                dataset_dir=ds_dir,
                output_dir=out_dir2,
                baseline_specs=specs,
                bootstrap_resamples=100,
                device_bucket="cpu",
                reuse_checkpoints_dirs=[str(out_dir / "checkpoints")],
                trainer_fn=_should_not_train,
                runner_factory=_mock_runner_factory,
            )
            self.assertEqual(len(train_calls), 0, "Expected 100% same-track checkpoint reuse!")

    def test_pilot_track_guard_tokenizer_sealed_splits_and_pyproject_gpu_deps(self) -> None:
        # 1. pyproject.toml [gpu] group must include sentencepiece & safetensors for fresh GPU installs
        pyproj = (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("sentencepiece", pyproj)
        self.assertIn("safetensors", pyproj)

        # 2. run_pilot_benchmark must reject cross-track datasets immediately
        from p6_models.trainer import run_pilot_benchmark

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_prac"
            envs, tasks_by_env, _ = generate_synthetic_pool(
                num_envs=30, tasks_per_env=8, base_seed=888001
            )
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="practice",
                dataset_version="prac-v2.2-pilotcheck",
                base_seed=405106,
                quotas=SMALL_TEST_QUOTAS,
            )

            with self.assertRaises(ContractError):
                run_pilot_benchmark(
                    model_id="google/flan-t5-small",
                    dataset_dir=ds_dir,
                    output_dir=tmp_path / "pilot_bad",
                    track="formal",
                    pilot_steps=10,
                )

            # 3. benchmark_tokenizers.py --splits train dev MUST NOT open test_id / test_ood!
            # Remove test_id & test_ood files completely to prove they are never touched.
            for sp in ("test_id", "test_ood"):
                (ds_dir / "environments" / f"{sp}.jsonl").unlink()
                (ds_dir / "tasks" / f"{sp}.jsonl").unlink()
                (ds_dir / "private" / "targets" / f"{sp}.jsonl").unlink()
                for tname in ("generate", "verify", "repair"):
                    (ds_dir / "samples" / f"{tname}_{sp}.jsonl").unlink()

            import benchmark_tokenizers

            out_json = tmp_path / "tok_sealed.json"
            benchmark_tokenizers.main(
                [
                    "--dataset-dir",
                    str(ds_dir),
                    "--output-json",
                    str(out_json),
                    "--models",
                    "google/flan-t5-small",
                    "--splits",
                    "train",
                    "dev",
                ]
            )
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["splits_checked"], ["train", "dev"])
            self.assertEqual(
                sorted(rep["models"]["google/flan-t5-small"]["stcot_targets_by_split"].keys()),
                ["dev", "train"],
            )
            self.assertEqual(
                rep["models"]["google/flan-t5-small"]["all_splits_combined"]["verify_stcot_indexed_numbered"]["inputs"]["unk_sample_count"],
                0,
            )

    def test_staged_phase_gates_and_4060ti_formal_bucket(self) -> None:
        """Verify 4060 Ti formal bucket, hardware disclosure, and phase_a -> phase_b -> all gates."""
        from p6_core.ledger import CostLedger, VALID_DEVICE_BUCKETS
        from p6_core.types import CostRecord
        import run_formal_track

        self.assertEqual(VALID_DEVICE_BUCKETS, ("cpu", "gpu_4060ti_practice", "gpu_4060ti_formal"))
        with self.assertRaises(ContractError):
            CostLedger().add(
                CostRecord(
                    call_id="bad_4090",
                    device_bucket="gpu_4090_formal",
                    phase="infer",
                    condition="G",
                    wall_ms=1.0,
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_formal_mock"
            envs, tasks_by_env, _ = generate_synthetic_pool(
                num_envs=40, tasks_per_env=8, base_seed=777101
            )
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="formal",
                dataset_version="formal-v2.2-gatecheck",
                base_seed=405106,
                quotas=SMALL_TEST_QUOTAS,
            )

            # Physically move test_id & test_ood aside during Phase A & Phase B to PROVE zero test access!
            sealed_backup = tmp_path / "sealed_backup"
            sealed_backup.mkdir()
            sealed_files: List[Tuple[Path, Path]] = []
            for sp in ("test_id", "test_ood"):
                for rel in (
                    Path("environments") / f"{sp}.jsonl",
                    Path("tasks") / f"{sp}.jsonl",
                    Path("private/targets") / f"{sp}.jsonl",
                    Path("samples") / f"generate_{sp}.jsonl",
                    Path("samples") / f"verify_{sp}.jsonl",
                    Path("samples") / f"repair_{sp}.jsonl",
                ):
                    src = ds_dir / rel
                    dst = sealed_backup / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src.rename(dst)
                    sealed_files.append((src, dst))

            out_dir = tmp_path / "run_staged"
            ds_sha = file_sha256(ds_dir / "data_manifest.json")
            specs = (
                run_formal_track.BaselineModelSpec("flan_t5_small", "mock/flan-t5-small", 1e-3),
                run_formal_track.BaselineModelSpec("flan_t5_base", "mock/flan-t5-base", 5e-4),
                run_formal_track.BaselineModelSpec("bart_base", "mock/bart-base", 8e-5),
            )
            train_events: List[str] = []

            def _mock_train(cfg: Any, dataset_dir: Path, output_dir: Path, pb: Any, ledger: Any) -> Dict[str, Any]:
                train_events.append(f"{cfg.model_id}:{cfg.task_subset}:{cfg.condition_label}")
                output_dir.mkdir(parents=True, exist_ok=True)
                final_dir = output_dir / "final_model"
                final_dir.mkdir(parents=True, exist_ok=True)
                (final_dir / "mock.bin").write_text(cfg.condition_label, encoding="utf-8")
                n_params = 77_000_000 if "small" in cfg.model_id else (139_000_000 if "bart" in cfg.model_id else 248_000_000)
                manifest = {
                    "schema_version": "2.0",
                    "contract_version": "2.2",
                    "data_manifest_sha256": ds_sha,
                    "is_resumable_pilot": False,
                    "pilot_resumed": False,
                    "config": {
                        "model_id": cfg.model_id,
                        "training_regime": cfg.training_regime,
                        "task_subset": cfg.task_subset,
                        "verify_cot_style": cfg.verify_cot_style,
                        "repair_use_state": cfg.repair_use_state,
                        "numbered_actions": cfg.numbered_actions,
                        "num_train_epochs": cfg.num_train_epochs,
                        "seed": cfg.seed,
                        "track": cfg.track,
                    },
                    "model_info": {"model_id": cfg.model_id, "n_params": n_params},
                    "training_metrics": {
                        "global_steps": 120,
                        "wall_seconds": 12.5,
                        "est_input_tokens": 5000,
                        "est_target_tokens": 500,
                        "peak_vram_allocated_mb": 1500.0,
                        "peak_vram_reserved_mb": 1800.0,
                    },
                    "checkpoint_dir": str(final_dir),
                    "checkpoint_hash": file_sha256(final_dir / "mock.bin"),
                }
                (output_dir / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                return manifest

            def _mock_runner_factory(
                ckpt_spec: Any, base_model_id: str, max_in: int
            ) -> Any:
                del max_in
                if isinstance(ckpt_spec, str) and ckpt_spec == base_model_id:
                    return _DeterministicMockRunner(model_id=base_model_id, quality_tier="zero_shot", is_m3=False)
                is_m3 = isinstance(ckpt_spec, str) and ("M3_" in ckpt_spec or "stcot" in ckpt_spec)
                tier = "strong" if "flan-t5-base" in base_model_id else "weak"
                return _DeterministicMockRunner(model_id=base_model_id, quality_tier=tier, is_m3=is_m3)

            # Gate 1: Phase A (test splits physically absent!)
            pa = run_formal_track.run_formal_experiment(
                track="formal",
                dataset_dir=ds_dir,
                output_dir=out_dir,
                baseline_specs=specs,
                bootstrap_resamples=50,
                device_bucket="gpu_4060ti_formal",
                stop_after="phase_a",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner_factory,
            )
            self.assertEqual(pa["stage_gate"], "phase_a")
            self.assertTrue(pa["sealed_test_not_yet_loaded"])
            self.assertEqual(len(train_events), 9)  # 3 baselines x 3 per-task heads only
            self.assertTrue((out_dir / "phase_a_summary.json").is_file())
            self.assertTrue((out_dir / "primary_selection.json").is_file())
            self.assertFalse((out_dir / "summary_bundle.json").is_file())

            # Gate 2: Phase B (test splits STILL physically absent; reuses all 9 Phase A ckpts!)
            train_events.clear()
            pb_res = run_formal_track.run_formal_experiment(
                track="formal",
                dataset_dir=ds_dir,
                output_dir=out_dir,
                baseline_specs=specs,
                bootstrap_resamples=50,
                device_bucket="gpu_4060ti_formal",
                stop_after="phase_b",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner_factory,
            )
            self.assertEqual(pb_res["stage_gate"], "phase_b")
            self.assertTrue(pb_res["sealed_test_not_yet_loaded"])
            self.assertEqual(len(train_events), 3)  # M3 + 2 Tier-1 #3 verify heads only
            self.assertIn("zero_shot_dev", pb_res)
            self.assertTrue((out_dir / "phase_b_summary.json").is_file())
            self.assertFalse((out_dir / "summary_bundle.json").is_file())

            # Restore sealed test splits for one-shot Phase C + D unsealing
            for src, dst in sealed_files:
                dst.rename(src)

            # Gate 3: All (0 retraining calls, unseals test_id & test_ood, exports hardware disclosure!)
            train_events.clear()
            full_bundle = run_formal_track.run_formal_experiment(
                track="formal",
                dataset_dir=ds_dir,
                output_dir=out_dir,
                baseline_specs=specs,
                bootstrap_resamples=50,
                device_bucket="gpu_4060ti_formal",
                stop_after="all",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner_factory,
            )
            self.assertEqual(len(train_events), 0)
            self.assertEqual(full_bundle["metadata"]["device_bucket"], "gpu_4060ti_formal")
            self.assertIn("hardware_profile", full_bundle["metadata"])
            md = (out_dir / "summary_tables.md").read_text(encoding="utf-8")
            self.assertIn("Hardware & Device Disclosure", md)
            self.assertIn("gpu_4060ti_formal", md)

    def test_option_a_resumable_pilot_real_gpu_continuation(self) -> None:
        """Verify Option A resumable Pilot saves full state at step K and resumes cleanly to exact epochs."""
        from p6_core.ledger import CostLedger
        from p6_models.trainer import TrainConfig, train_seq2seq_model
        import run_formal_track

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_prac_pilot_resume"
            envs, tasks_by_env, _ = generate_synthetic_pool(
                num_envs=30, tasks_per_env=8, base_seed=991122
            )
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="practice",
                dataset_version="prac-v2.2-pilot-resume-test",
                base_seed=405106,
                quotas=SMALL_TEST_QUOTAS,
            )
            ds_sha = file_sha256(ds_dir / "data_manifest.json")

            pilot_dir = tmp_path / "pilot_t5s_gen"
            cfg_pilot = TrainConfig(
                model_id="google/flan-t5-small",
                training_regime="per_task",
                task_subset="generate",
                verify_cot_style=None,
                repair_use_state=False,
                numbered_actions=True,
                num_train_epochs=1.0,
                pilot_stop_at_step=2,
                learning_rate=1e-3,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=1,
                seed=405106,
                track="practice",
                condition_label="pilot_test_gen",
                eval_each_epoch=False,
                save_checkpoint=True,
            )
            pm = train_seq2seq_model(cfg_pilot, dataset_dir=ds_dir, output_dir=pilot_dir)
            self.assertTrue(pm["is_resumable_pilot"])
            self.assertEqual(pm["training_metrics"]["global_steps"], 2)
            planned_total = pm["training_metrics"]["planned_total_steps"]
            self.assertGreater(planned_total, 2)
            resumable_ckpt = Path(pm["resumable_checkpoint_dir"])
            self.assertTrue((resumable_ckpt / "optimizer.pt").is_file())
            self.assertTrue((resumable_ckpt / "scheduler.pt").is_file())
            self.assertIn("hardware_profile", pm)

            # validate_reused_checkpoint must NEVER treat a 2-step pilot as a completed final checkpoint!
            self.assertIsNone(
                run_formal_track.validate_reused_checkpoint(
                    ckpt_root=pilot_dir,
                    expected_track="practice",
                    expected_data_manifest_sha256=ds_sha,
                    expected_model_id="google/flan-t5-small",
                    expected_training_regime="per_task",
                    expected_task_subset="generate",
                    expected_verify_cot_style=None,
                    expected_repair_use_state=False,
                    expected_numbered_actions=True,
                    expected_seed=405106,
                )
            )

            # Resume into formal full 1.0-epoch training and check exact step/ledger accounting
            cfg_full = TrainConfig(
                model_id="google/flan-t5-small",
                training_regime="per_task",
                task_subset="generate",
                verify_cot_style=None,
                repair_use_state=False,
                numbered_actions=True,
                num_train_epochs=1.0,
                learning_rate=1e-3,
                per_device_train_batch_size=4,
                gradient_accumulation_steps=1,
                seed=405106,
                track="practice",
                condition_label="resumed_test_gen",
                eval_each_epoch=True,
                save_checkpoint=True,
            )
            # Discovery via find_resumable_pilot works
            discovered = run_formal_track.find_resumable_pilot(
                pilot_global_dirs=[tmp_path],
                pilot_keyed_dirs={},
                model_key="flan_t5_small",
                ckpt_name="pt_generate",
                expected_cfg=cfg_full,
                expected_data_manifest_sha256=ds_sha,
            )
            self.assertEqual(discovered, pilot_dir.resolve())

            ledger = CostLedger()
            full_dir = tmp_path / "full_t5s_gen"
            fm = train_seq2seq_model(
                cfg_full,
                dataset_dir=ds_dir,
                output_dir=full_dir,
                ledger=ledger,
                resume_from_pilot_dir=discovered,
            )
            self.assertTrue(fm["pilot_resumed"])
            self.assertFalse(fm["is_resumable_pilot"])
            self.assertEqual(fm["training_metrics"]["pilot_steps"], 2)
            self.assertEqual(fm["training_metrics"]["resumed_steps"], planned_total - 2)
            self.assertEqual(fm["training_metrics"]["global_steps"], planned_total)
            self.assertAlmostEqual(fm["training_metrics"]["epochs_completed"], 1.0, places=3)

            # Ledger must contain BOTH :pilot (2 steps) and :resume (planned_total - 2 steps)
            call_ids = {r.call_id: r.model_calls for r in ledger.records}
            self.assertEqual(call_ids["train:resumed_test_gen:generate:pilot"], 2)
            self.assertEqual(call_ids["train:resumed_test_gen:generate:resume"], planned_total - 2)


if __name__ == "__main__":
    unittest.main()
