"""Unit tests for Stage 6 Tier-2 isolated appendix runner (`scripts/run_tier2_extensions.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import run_formal_track
import run_tier2_extensions
from p6_core import (
    ContractError,
    Feedback,
    ModelCallResult,
    SplitQuota,
    TaskView,
    build_dataset,
    file_sha256,
    generate_synthetic_pool,
    shortest_path,
)
from p6_models import ModelRunner, RenderedPrompt

SMALL_TIER2_QUOTAS: Mapping[str, SplitQuota] = {
    "train": SplitQuota(
        env_count=16,
        generate=12,
        verify_optimal=4,
        verify_nonoptimal=4,
        verify_invalid_per_reason=(2, 2, 2, 2),
        repair_per_reason=(3, 3, 3, 3),
    ),
    "dev": SplitQuota(
        env_count=8,
        generate=6,
        verify_optimal=2,
        verify_nonoptimal=2,
        verify_invalid_per_reason=(1, 1, 1, 1),
        repair_per_reason=(2, 2, 2, 2),
    ),
    "test_id": SplitQuota(
        env_count=8,
        generate=6,
        verify_optimal=2,
        verify_nonoptimal=2,
        verify_invalid_per_reason=(1, 1, 1, 1),
        repair_per_reason=(2, 2, 2, 2),
    ),
    "test_ood": SplitQuota(
        env_count=8,
        generate=6,
        verify_optimal=2,
        verify_nonoptimal=2,
        verify_invalid_per_reason=(1, 1, 1, 1),
        repair_per_reason=(2, 2, 2, 2),
    ),
}


class _SimpleMockRunner(ModelRunner):
    def __init__(self, model_id: str, ckpt_label: str) -> None:
        self._model_id = model_id
        self._ckpt_label = ckpt_label

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def checkpoint_hash(self) -> str:
        return f"mock-{self._ckpt_label}"

    @property
    def config_hash(self) -> str:
        return "mock-cfg"

    def _result(self, raw: str, prompt: RenderedPrompt, request_id: str, out_toks: int = 6) -> ModelCallResult:
        return ModelCallResult(
            request_id=request_id,
            status="ok",
            raw_text=raw,
            error_code=None,
            finish_reason="eos",
            input_tokens=64,
            output_tokens=out_toks,
            latency_ms=1.0,
            model_id=self._model_id,
            checkpoint_hash=self.checkpoint_hash,
            config_hash=self.config_hash,
            prompt_hash=prompt.prompt_hash,
        )

    def generate_plan(
        self, task: TaskView, prompt: RenderedPrompt, *, sample_id: str, request_id: str
    ) -> ModelCallResult:
        del sample_id
        ref = shortest_path(task) or ["right"]
        raw = " ".join(ref) if "M3" in self._ckpt_label else "up"
        return self._result(raw, prompt, request_id)

    def verify_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        del candidate_actions, sample_id
        r, c = task.start
        if prompt.options.get("cot_style"):
            raw = f"0:{r},{c} 1:{task.goal[0]},{task.goal[1]}=G || valid"
        else:
            raw = "valid"
        return self._result(raw, prompt, request_id, out_toks=16)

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
        del candidate_actions, feedback, sample_id
        ref = shortest_path(task) or ["right"]
        raw = " ".join(ref) if ("M3" in self._ckpt_label or "state" in self._ckpt_label) else "up"
        return self._result(raw, prompt, request_id)


def _snapshot_tree_hashes(root: Path) -> Dict[str, str]:
    return {
        str(p.relative_to(root)): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class TestTier2Extensions(unittest.TestCase):
    def test_stage6_6a_6b_6c_isolated_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_formal_mock"
            envs, tasks_by_env, _ = generate_synthetic_pool(
                num_envs=40, tasks_per_env=8, base_seed=882211
            )
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="formal",
                dataset_version="formal-v2.2-tier2test",
                base_seed=405106,
                quotas=SMALL_TIER2_QUOTAS,
            )
            ds_sha = file_sha256(ds_dir / "data_manifest.json")

            specs = (
                run_formal_track.BaselineModelSpec("flan_t5_small", "mock/flan-t5-small", 1e-3),
                run_formal_track.BaselineModelSpec("bart_base", "mock/bart-base", 8e-5),
                run_formal_track.BaselineModelSpec("flan_t5_base", "mock/flan-t5-base", 5e-4),
            )

            train_calls: List[str] = []

            def _mock_train(
                cfg: Any,
                dataset_dir: Path,
                output_dir: Path,
                pb: Any,
                ledger: Any,
                *,
                resume_from_pilot_dir: Path | None = None,
            ) -> Dict[str, Any]:
                del dataset_dir, pb, ledger, resume_from_pilot_dir
                train_calls.append(f"{cfg.model_id}|{cfg.training_regime}|{cfg.task_subset}|s={cfg.seed}|{cfg.condition_label}")
                output_dir.mkdir(parents=True, exist_ok=True)
                final_dir = output_dir / "final_model"
                final_dir.mkdir(parents=True, exist_ok=True)
                (final_dir / "weights.bin").write_text(
                    f"{cfg.model_id}:{cfg.condition_label}:{cfg.seed}", encoding="utf-8"
                )
                n_params = (
                    76_961_152
                    if "small" in cfg.model_id
                    else (139_420_416 if "bart" in cfg.model_id else 247_577_856)
                )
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
                        "wall_seconds": 10.0,
                        "est_input_tokens": 4000,
                        "est_target_tokens": 400,
                        "peak_vram_allocated_mb": 1400.0,
                        "peak_vram_reserved_mb": 1700.0,
                    },
                    "checkpoint_dir": str(final_dir),
                    "checkpoint_hash": file_sha256(final_dir / "weights.bin"),
                }
                (output_dir / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                return manifest

            def _mock_runner(ckpt_spec: Any, base_model_id: str, max_in: int) -> ModelRunner:
                del max_in
                label = "dict" if isinstance(ckpt_spec, Mapping) else Path(str(ckpt_spec)).parent.name
                return _SimpleMockRunner(base_model_id, label)

            # 1. Produce sealed Stage 5 primary run first
            sealed_dir = tmp_path / "run_formal_v22"
            run_formal_track.run_formal_experiment(
                track="formal",
                dataset_dir=ds_dir,
                output_dir=sealed_dir,
                baseline_specs=specs,
                bootstrap_resamples=20,
                device_bucket="gpu_4060ti_formal",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner,
            )
            sealed_snapshot_before = _snapshot_tree_hashes(sealed_dir)
            train_calls.clear()

            # 2. Isolation guards: same output_dir, wrong track, epochs > 3.0 must fail fast
            with self.assertRaises(ContractError):
                run_tier2_extensions.run_tier2_extensions(
                    track="formal",
                    dataset_dir=ds_dir,
                    primary_run_dir=sealed_dir,
                    output_dir=sealed_dir,
                    baseline_specs=specs,
                    trainer_fn=_mock_train,
                    runner_factory=_mock_runner,
                )
            with self.assertRaises(ContractError):
                run_tier2_extensions.run_tier2_extensions(
                    track="practice",
                    dataset_dir=ds_dir,
                    primary_run_dir=sealed_dir,
                    output_dir=tmp_path / "tier2_bad_track",
                    baseline_specs=specs,
                    trainer_fn=_mock_train,
                    runner_factory=_mock_runner,
                )
            with self.assertRaises(ContractError):
                run_tier2_extensions.run_tier2_extensions(
                    track="formal",
                    dataset_dir=ds_dir,
                    primary_run_dir=sealed_dir,
                    output_dir=tmp_path / "tier2_bad_ep",
                    epochs=3.5,
                    baseline_specs=specs,
                    trainer_fn=_mock_train,
                    runner_factory=_mock_runner,
                )

            # 3. Execute Stage 6 Tier-2 (6A + 6B + 6C)
            tier2_dir = tmp_path / "tier2_stage6"
            summary = run_tier2_extensions.run_tier2_extensions(
                track="formal",
                dataset_dir=ds_dir,
                primary_run_dir=sealed_dir,
                output_dir=tier2_dir,
                tasks=("6a", "6b", "6c"),
                baseline_specs=specs,
                extra_seeds=(405107, 405108),
                bootstrap_resamples=20,
                device_bucket="gpu_4060ti_formal",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner,
            )

            # Verify sealed Stage 5 directory is 100% byte-for-byte untouched!
            self.assertEqual(sealed_snapshot_before, _snapshot_tree_hashes(sealed_dir))

            # Exactly 6 new trainings: 2 secondary M3 (6A) + 2 extra seeds (6B) + pt_repair_state + M2 (6C)
            self.assertEqual(len(train_calls), 6)

            # 6A: 3 models x 2 systems = 6 rows, each having dev/test_id/test_ood
            rows_6a = summary["task_6a_cross_scale_m3"]["rows"]
            self.assertEqual(len(rows_6a), 6)
            for r in rows_6a:
                self.assertEqual(set(r["splits"].keys()), {"dev", "test_id", "test_ood"})

            # 6B: 3 seeds aggregated across all 3 splits
            t6b = summary["task_6b_multiseed_robustness"]
            self.assertEqual(t6b["seeds"], [405106, 405107, 405108])
            for sp in ("dev", "test_id", "test_ood"):
                self.assertEqual(t6b["aggregate_by_split"][sp]["gen_sr"]["n"], 3)

            # 6C: complete 2x2 (M0/M1/M2/M3) + super-additivity check
            t6c = summary["task_6c_formal_2x2_synergy"]
            self.assertEqual([r["system"] for r in t6c["rows"]], ["M0", "M1", "M2", "M3"])
            self.assertEqual(set(t6c["super_additivity_check"].keys()), {"dev", "test_id", "test_ood"})

            # Zero online executor leakage in S/S+ conditions in tier2 ledger
            ledger_rows = [
                json.loads(line)
                for line in (tier2_dir / "cost_ledger_tier2.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for lr in ledger_rows:
                cond = lr["condition"]
                if ":S" in cond or ":ctrl_S" in cond or ":verify" in cond or ":G" in cond or ":regen" in cond:
                    self.assertEqual(lr["executor_calls_online"], 0, f"Leak in {cond}")

            # Markdown tables exported cleanly
            md_text = (tier2_dir / "tier2_stage6_tables.md").read_text(encoding="utf-8")
            self.assertIn("Hardware & Device Disclosure", md_text)
            self.assertIn("Table 6A.", md_text)
            self.assertIn("Table 6B.", md_text)
            self.assertIn("Table 6C.", md_text)
            self.assertIn("Table 6D.", md_text)

            # 4. Re-running on same tier2_dir must reuse ALL 6 checkpoints (0 retraining!)
            train_calls.clear()
            run_tier2_extensions.run_tier2_extensions(
                track="formal",
                dataset_dir=ds_dir,
                primary_run_dir=sealed_dir,
                output_dir=tier2_dir,
                tasks=("6a", "6b", "6c"),
                baseline_specs=specs,
                extra_seeds=(405107, 405108),
                bootstrap_resamples=20,
                device_bucket="gpu_4060ti_formal",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner,
            )
            self.assertEqual(len(train_calls), 0)
            self.assertEqual(sealed_snapshot_before, _snapshot_tree_hashes(sealed_dir))


if __name__ == "__main__":
    unittest.main()
