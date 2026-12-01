"""Comprehensive unit & GPU integration tests for Stage 6.2 innovations (CPAT + Grid-Only)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import run_formal_track
import run_stage6_innovations
from p6_core import (
    ContractError,
    CostLedger,
    CostRecord,
    Feedback,
    ModelCallResult,
    SplitQuota,
    TaskView,
    build_dataset,
    execute,
    file_sha256,
    generate_synthetic_pool,
    parse_plan,
    shortest_path,
)
from p6_models import (
    ModelRunner,
    PromptBuilder,
    RenderedPrompt,
    parse_grid_only_text,
)
from p6_models.cpat import (
    CounterfactualTabuLogitsProcessor,
    EOS_ACTION,
    TabuEdge,
    extract_cpat_tabu_edge,
    extract_whole_path_ban_edge,
    invoke_repair_with_cpat,
    route_violates_hard_bans,
)
from p6_models.dataset_io import load_split_bundle
from p6_models.hf_runner import compute_checkpoint_hash
from p6_models.trainer import TrainConfig

SMALL_S62_QUOTAS: Mapping[str, SplitQuota] = {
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


class _SharedPrefixMockTokenizer:
    """Synthetic tokenizer where 'up' ([10, 11]) and 'down' ([10, 12]) share subword token 10."""

    eos_token_id = 1
    pad_token_id = 0

    _FIRST = {
        "up": [10, 11],
        "down": [10, 12],
        "left": [13],
        "right": [14],
    }
    _CONT = {
        "up": [20, 21],
        "down": [20, 22],
        "left": [23],
        "right": [24],
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        parts = text.split()
        out: List[int] = []
        for idx, w in enumerate(parts):
            out.extend(self._FIRST[w] if idx == 0 else self._CONT[w])
        return out


class _MockS62Runner(ModelRunner):
    def __init__(self, model_id: str, label: str) -> None:
        self._model_id = model_id
        self._label = label

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def checkpoint_hash(self) -> str:
        return f"mock-{self._label}"

    @property
    def config_hash(self) -> str:
        return "mock-cfg"

    def _res(self, raw: str, prompt: RenderedPrompt, request_id: str, out_toks: int = 6) -> ModelCallResult:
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

    def generate_plan(self, task: TaskView, prompt: RenderedPrompt, *, sample_id: str, request_id: str) -> ModelCallResult:
        del sample_id
        # Deliberately produce an imperfect route on coords so CPAT has failed routes to repair
        if "grid_only" in self._label:
            ref = shortest_path(task) or ["right"]
            return self._res(" ".join(ref), prompt, request_id)
        return self._res("up", prompt, request_id)

    def verify_plan(
        self,
        task: TaskView,
        candidate_actions: Sequence[str],
        prompt: RenderedPrompt,
        *,
        sample_id: str,
        request_id: str,
    ) -> ModelCallResult:
        del sample_id
        r, c = task.start
        if prompt.options.get("cot_style"):
            if candidate_actions == ["up"]:
                raw = f"0:{r},{c} 1:{r - 1},{c}! || invalid | step=1 | reason=out_of_bounds"
            else:
                raw = f"0:{r},{c} 1:{task.goal[0]},{task.goal[1]}=G || valid"
        else:
            raw = "valid"
        return self._res(raw, prompt, request_id, out_toks=16)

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
        del task, feedback, sample_id
        # Simulate fixed-point collapse: greedy repeats the candidate unchanged
        return self._res(" ".join(candidate_actions), prompt, request_id)


def _snapshot_tree_hashes(root: Path) -> Dict[str, str]:
    return {
        str(p.relative_to(root)): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class TestStage62CPATAndGridOnly(unittest.TestCase):
    def test_cpat_edge_extraction_and_formal_postcheck(self) -> None:
        fb_col = Feedback(
            origin="executor",
            format="state",
            text="invalid | step=2 | reason=collision",
            verdict={"valid": False, "step": 2, "reason": "collision"},
        )
        edge = extract_cpat_tabu_edge(["down", "down", "right"], fb_col)
        self.assertEqual(edge, TabuEdge(("down",), "down"))
        self.assertTrue(route_violates_hard_bans(["down", "down", "left"], [edge]))
        self.assertFalse(route_violates_hard_bans(["down", "right", "down"], [edge]))
        self.assertFalse(route_violates_hard_bans(["right", "down", "down"], [edge]))

        fb_gnr = Feedback(
            origin="executor",
            format="state",
            text="invalid | step=3 | reason=goal_not_reached",
            verdict={"valid": False, "step": 3, "reason": "goal_not_reached"},
        )
        edge_gnr = extract_cpat_tabu_edge(["up", "right"], fb_gnr)
        self.assertEqual(edge_gnr, TabuEdge(("up", "right"), EOS_ACTION))
        self.assertTrue(route_violates_hard_bans(["up", "right"], [edge_gnr]))
        self.assertFalse(route_violates_hard_bans(["up", "right", "right"], [edge_gnr]))

        # Non-canonical 'jump' is already excluded by 4-action grammar -> no extra canonical edge
        fb_jump = Feedback(
            origin="executor",
            format="state",
            text="invalid | step=2 | reason=illegal_action",
            verdict={"valid": False, "step": 2, "reason": "illegal_action"},
        )
        self.assertIsNone(extract_cpat_tabu_edge(["up", "jump", "right"], fb_jump))
        self.assertIsNone(extract_whole_path_ban_edge(["up", "jump"]))
        self.assertEqual(
            extract_whole_path_ban_edge(["up", "right"]),
            TabuEdge(("up", "right"), EOS_ACTION),
        )

        # Out-of-range step or valid verdict -> None
        fb_bad_step = Feedback(
            origin="self",
            format="state",
            text="invalid | step=9 | reason=collision",
            verdict={"valid": False, "step": 9, "reason": "collision"},
        )
        self.assertIsNone(extract_cpat_tabu_edge(["up", "right"], fb_bad_step))

    def test_cpat_processor_shared_subword_prefix_and_soft_penalty(self) -> None:
        tok = _SharedPrefixMockTokenizer()

        # 1. Hard-ban ONLY 'up' at prefix (): shared prefix 10 must stay allowed (for 'down'),
        #    and at [0, 10] token 11 ('up') must be -inf while token 12 ('down') stays finite!
        proc = CounterfactualTabuLogitsProcessor(
            tok, hard_bans=[TabuEdge((), "up")], max_actions=4
        )
        scores0 = torch.zeros((1, 30), dtype=torch.float32)
        scores0[0, 10] = 5.0
        out0 = proc(torch.tensor([[0]], dtype=torch.long), scores0.clone())
        self.assertTrue(torch.isfinite(out0[0, 10]))
        self.assertTrue(torch.isfinite(out0[0, 13]))
        self.assertTrue(torch.isfinite(out0[0, 14]))
        self.assertTrue(torch.isinf(out0[0, 1]))  # EOS disallowed at empty prefix

        scores1 = torch.zeros((1, 30), dtype=torch.float32)
        scores1[0, 11] = 10.0  # greedy wanted 'up'
        scores1[0, 12] = 2.0   # 'down'
        out1 = proc(torch.tensor([[0, 10]], dtype=torch.long), scores1.clone())
        self.assertTrue(torch.isinf(out1[0, 11]))
        self.assertTrue(torch.isfinite(out1[0, 12]))
        self.assertEqual(proc.hard_ban_triggered_steps, 1)

        # 2. Hard-ban BOTH 'up' and 'down' -> shared prefix 10 itself must be masked to -inf!
        proc_both = CounterfactualTabuLogitsProcessor(
            tok, hard_bans=[TabuEdge((), "up"), TabuEdge((), "down")], max_actions=4
        )
        out_both = proc_both(torch.tensor([[0]], dtype=torch.long), scores0.clone())
        self.assertTrue(torch.isinf(out_both[0, 10]))
        self.assertTrue(torch.isfinite(out_both[0, 13]))
        self.assertTrue(torch.isfinite(out_both[0, 14]))

        # 3. Soft penalty ONLY on 'up' (weight=1.0, lambda=5.0): shared prefix 10 receives 0 penalty,
        #    diverging token 11 receives -5.0 penalty, flipping argmax to token 12 ('down').
        proc_soft = CounterfactualTabuLogitsProcessor(
            tok,
            hard_bans=[],
            soft_penalties={TabuEdge((), "up"): 1.0},
            soft_lambda=5.0,
            max_actions=4,
        )
        s0 = torch.zeros((1, 30), dtype=torch.float32)
        s0[0, 10] = 3.0
        o0 = proc_soft(torch.tensor([[0]], dtype=torch.long), s0.clone())
        self.assertAlmostEqual(float(o0[0, 10]), 3.0, places=5)

        s1 = torch.zeros((1, 30), dtype=torch.float32)
        s1[0, 11] = 4.0
        s1[0, 12] = 2.0
        o1 = proc_soft(torch.tensor([[0, 10]], dtype=torch.long), s1.clone())
        self.assertAlmostEqual(float(o1[0, 11]), -1.0, places=5)
        self.assertAlmostEqual(float(o1[0, 12]), 2.0, places=5)
        self.assertEqual(proc_soft.soft_penalty_changed_steps, 1)

    def test_cpat_infeasibility_flags_empty_allowed_set_explicitly(self) -> None:
        tok = _SharedPrefixMockTokenizer()
        # Ban all 4 first actions -> empty allowed set at step 0
        all_four = [TabuEdge((), a) for a in ("up", "down", "left", "right")]
        proc = CounterfactualTabuLogitsProcessor(tok, hard_bans=all_four, max_actions=4)
        proc(torch.tensor([[0]], dtype=torch.long), torch.zeros((1, 30)))
        self.assertIn(0, proc.infeasible_rows)
        self.assertEqual(proc.infeasible_reasons[0], "empty_allowed_set")

        # Ban EOS at max_actions=1 -> empty allowed set after emitting 'left' ([13])
        proc_max = CounterfactualTabuLogitsProcessor(
            tok, hard_bans=[TabuEdge(("left",), EOS_ACTION)], max_actions=1
        )
        proc_max(torch.tensor([[0]], dtype=torch.long), torch.zeros((1, 30)))
        self.assertNotIn(0, proc_max.infeasible_rows)
        proc_max(torch.tensor([[0, 13]], dtype=torch.long), torch.zeros((1, 30)))
        self.assertIn(0, proc_max.infeasible_rows)
        self.assertEqual(proc_max.infeasible_reasons[0], "max_actions_eos_hard_banned")

    def test_grid_only_roundtrip_and_coords_hash_backward_compatibility(self) -> None:
        pb_coords = PromptBuilder()
        # Bit-for-bit Stage 5 template_bundle_hash preserved!
        self.assertEqual(
            pb_coords.template_bundle_hash,
            "7c0ca5692a135c388d0be236fcfdd73d8e0ec8f3d76355010a76aaf8516bd288",
        )
        pb_grid = PromptBuilder(grid_representation="grid_only")
        self.assertNotEqual(pb_grid.template_bundle_hash, pb_coords.template_bundle_hash)

        # Semantic round-trip across diverse shapes, corners, horizontal & vertical walls
        test_tasks = [
            # Empty 6x6
            TaskView.from_raw(6, 6, [[0] * 6 for _ in range(6)], (0, 0), (5, 5)),
            # 4 corners blocked (start/goal interior)
            TaskView.from_raw(
                6,
                6,
                [
                    [1, 0, 0, 0, 0, 1],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0, 1],
                ],
                (2, 2),
                (3, 4),
            ),
            # Asymmetric 4x7 with vertical & horizontal walls
            TaskView.from_raw(
                4,
                7,
                [
                    [0, 0, 1, 0, 0, 0, 0],
                    [0, 0, 1, 0, 1, 1, 1],
                    [0, 0, 0, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0, 0, 0],
                ],
                (0, 0),
                (3, 6),
            ),
        ]
        for tv in test_tasks:
            rendered = pb_grid.render_grid(tv)
            self.assertNotIn("Obstacles:", rendered)
            self.assertIn("Columns:", rendered)
            parsed_tv = parse_grid_only_text(rendered)
            self.assertEqual(parsed_tv, tv)

        # TrainConfig validation guard
        with self.assertRaises(ContractError):
            TrainConfig(
                model_id="google/flan-t5-small",
                training_regime="multitask",
                task_subset="all",
                grid_representation="invalid_rep",
            )

    def test_live_flan_t5_and_bart_grid_only_zero_unk_and_cpat_gpu_integration(self) -> None:
        from transformers import AutoTokenizer
        from p6_models.hf_runner import DecodingConfig, HFModelRunner

        os.environ["HF_HUB_OFFLINE"] = "1"
        pb_grid = PromptBuilder(grid_representation="grid_only")
        tv = TaskView.from_raw(
            6,
            6,
            [
                [0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0],
                [1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 1],
                [0, 0, 0, 0, 0, 0],
            ],
            (0, 0),
            (5, 5),
        )
        fb = Feedback(
            origin="executor",
            format="state",
            text="invalid | step=2 | reason=collision | failed_action=down | last_safe_position=[0,1] | attempted_position=[1,1]",
            verdict={"valid": False, "step": 2, "reason": "collision"},
            failed_action="down",
            last_safe_position=(0, 1),
            attempted_position=(1, 1),
            coords_usable=True,
        )
        prompts = [
            pb_grid.render_generate(tv).text,
            pb_grid.render_verify(tv, ["right", "down", "down"], cot_style="indexed", numbered_actions=True).text,
            pb_grid.render_repair(tv, ["right", "down"], fb, use_state_template=True, numbered_actions=True).text,
        ]
        for model_id in ("google/flan-t5-small", "facebook/bart-base"):
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            for ptxt in prompts:
                ids = tok(ptxt, add_special_tokens=True, truncation=False)["input_ids"]
                self.assertLessEqual(len(ids), 384)
                if tok.unk_token_id is not None:
                    self.assertNotIn(tok.unk_token_id, ids)
            # Verify CPAT processor initializes cleanly on both tokenizers
            proc = CounterfactualTabuLogitsProcessor(tok, hard_bans=[TabuEdge((), "up")])
            self.assertEqual(len(proc.first_seqs), 4)

        # Live GPU test on sealed Stage 5 Flan-T5-small M3 (strictly read-only!)
        sealed_m3 = ROOT_DIR / "artifacts/formal/run_formal_v22/checkpoints/flan_t5_small/M3_multitask_stcot_indexed/final_model"
        if sealed_m3.is_dir():
            pb_coords = PromptBuilder(grid_representation="coords")
            r_prompt = pb_coords.render_repair(
                tv, ["right", "down"], fb, use_state_template=True, numbered_actions=True
            )
            runner = HFModelRunner.from_pretrained(
                sealed_m3,
                base_model_id="google/flan-t5-small",
                decoding=DecodingConfig(constrained_decoding=False),
            )
            try:
                base_call = runner.repair_plan(
                    tv, ["right", "down"], fb, r_prompt, sample_id="live_test", request_id="live_base"
                )
                self.assertEqual(base_call.status, "ok")
                base_acts = parse_plan(base_call.raw_text or "")
                self.assertTrue(len(base_acts) >= 1 and base_acts[0] in ("up", "down", "left", "right"))

                # Hard-ban the exact first action chosen by unconstrained greedy!
                ban = [TabuEdge((), base_acts[0])]
                cpat_call, tel = invoke_repair_with_cpat(
                    runner, prompt=r_prompt, request_id="live_cpat", hard_bans=ban
                )
                self.assertEqual(cpat_call.status, "ok")
                self.assertFalse(tel["cpat_infeasible"])
                self.assertGreaterEqual(tel["hard_ban_triggered_steps"], 1)
                cpat_acts = parse_plan(cpat_call.raw_text or "")
                self.assertFalse(route_violates_hard_bans(cpat_acts, ban))
                self.assertNotEqual(cpat_acts[0], base_acts[0])
            finally:
                runner.release_cuda_memory()

    def test_stage62_strict_dev_split_gate_isolation_and_reuse_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_formal_mock"
            envs, tasks_by_env, _ = generate_synthetic_pool(
                num_envs=40, tasks_per_env=8, base_seed=991122
            )
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="formal",
                dataset_version="formal-v2.2-s62test",
                base_seed=405106,
                quotas=SMALL_S62_QUOTAS,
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
                pb: PromptBuilder,
                ledger: Any,
                *,
                resume_from_pilot_dir: Path | None = None,
            ) -> Dict[str, Any]:
                del dataset_dir, ledger, resume_from_pilot_dir
                # Verify PromptBuilder and TrainConfig grid_representation match
                if pb.grid_representation != getattr(cfg, "grid_representation", "coords"):
                    raise ContractError("grid_representation mismatch")
                train_calls.append(f"{cfg.model_id}|{getattr(cfg, 'grid_representation', 'coords')}|{cfg.condition_label}")
                output_dir.mkdir(parents=True, exist_ok=True)
                final_dir = output_dir / "final_model"
                final_dir.mkdir(parents=True, exist_ok=True)
                (final_dir / "config.json").write_text(
                    json.dumps({"model_type": "t5", "model_id": cfg.model_id}), encoding="utf-8"
                )
                (final_dir / "pytorch_model.bin").write_text(
                    f"{cfg.model_id}:{pb.grid_representation}:{cfg.seed}", encoding="utf-8"
                )
                ckpt_hash = compute_checkpoint_hash(final_dir, None, dtype_str="float32")
                manifest = {
                    "schema_version": "2.0",
                    "contract_version": "2.2",
                    "data_manifest_sha256": ds_sha,
                    "prompt_template_bundle_hash": pb.template_bundle_hash,
                    "is_resumable_pilot": False,
                    "pilot_resumed": False,
                    "config": {
                        "model_id": cfg.model_id,
                        "training_regime": cfg.training_regime,
                        "task_subset": cfg.task_subset,
                        "verify_cot_style": cfg.verify_cot_style,
                        "repair_use_state": cfg.repair_use_state,
                        "numbered_actions": cfg.numbered_actions,
                        "grid_representation": getattr(cfg, "grid_representation", "coords"),
                        "coord_null_ratio": cfg.coord_null_ratio,
                        "coord_null_seed": cfg.coord_null_seed,
                        "learning_rate": cfg.learning_rate,
                        "per_device_train_batch_size": cfg.per_device_train_batch_size,
                        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                        "num_train_epochs": cfg.num_train_epochs,
                        "bf16": False,
                        "seed": cfg.seed,
                        "track": cfg.track,
                    },
                    "data_export": {
                        "train": {"coord_null_count": 210, "coord_null_ids_hash": "mock-mask-hash-210"},
                        "train_token_stats": {
                            "mean_input_tokens": 250.0,
                            "p95_input_tokens": 310,
                            "max_input_tokens_seen": 330,
                            "unk_count": 0,
                        },
                    },
                    "model_info": {"model_id": cfg.model_id, "n_params": 76_961_152, "bf16_active": False},
                    "training_metrics": {
                        "global_steps": 120,
                        "epochs_completed": 3.0,
                        "wall_seconds": 10.0,
                        "est_input_tokens": 4000,
                        "est_target_tokens": 400,
                        "peak_vram_allocated_mb": 1500.0,
                        "peak_vram_reserved_mb": 2000.0,
                    },
                    "checkpoint_dir": str(final_dir),
                    "checkpoint_hash": ckpt_hash,
                }
                (output_dir / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                return manifest

            def _mock_runner(ckpt_spec: Any, base_model_id: str, max_in: int) -> ModelRunner:
                del max_in
                label = "dict" if isinstance(ckpt_spec, Mapping) else Path(str(ckpt_spec)).parent.name
                return _MockS62Runner(base_model_id, label)

            def _mock_cpat_repair(
                runner: ModelRunner,
                *,
                prompt: RenderedPrompt,
                request_id: str,
                hard_bans: Sequence[TabuEdge] = (),
                soft_penalties: Optional[Mapping[TabuEdge, float]] = None,
                soft_lambda: float = 0.0,
            ) -> Tuple[ModelCallResult, Dict[str, Any]]:
                del soft_lambda
                # Pick first canonical route not violating hard_bans
                candidates = [["up"], ["down"], ["left"], ["right"], ["down", "right"]]
                chosen = ["down", "right"]
                triggered = 0
                for cand in candidates:
                    if not route_violates_hard_bans(cand, hard_bans):
                        if cand != ["up"] and hard_bans:
                            triggered = 1
                        chosen = cand
                        break
                call = ModelCallResult(
                    request_id=request_id,
                    status="ok",
                    raw_text=" ".join(chosen),
                    error_code=None,
                    finish_reason="eos",
                    input_tokens=64,
                    output_tokens=len(chosen),
                    latency_ms=1.0,
                    model_id=runner.model_id,
                    checkpoint_hash=runner.checkpoint_hash,
                    config_hash=runner.config_hash,
                    prompt_hash=prompt.prompt_hash,
                )
                return call, {
                    "hard_ban_count": len(list(hard_bans)),
                    "soft_penalty_count": len(soft_penalties or {}),
                    "hard_ban_triggered_steps": triggered,
                    "soft_penalty_changed_steps": 1 if soft_penalties else 0,
                    "cpat_infeasible": False,
                    "infeasible_reason": None,
                }

            # 1. Create sealed Stage 5 run first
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
            sealed_snapshot = _snapshot_tree_hashes(sealed_dir)
            train_calls.clear()

            # 2. REMOVE ALL test_id & test_ood files from ds_dir to PROVE `--splits dev` NEVER touches them!
            removed_test_files = 0
            for pat in ("*test_id*", "*test_ood*"):
                for tf in list(ds_dir.rglob(pat)):
                    if tf.is_file():
                        tf.unlink()
                        removed_test_files += 1
            self.assertGreater(removed_test_files, 0)

            # Isolation guards must fail fast
            with self.assertRaises(ContractError):
                run_stage6_innovations.run_stage6_innovations(
                    track="formal",
                    dataset_dir=ds_dir,
                    primary_run_dir=sealed_dir,
                    output_dir=sealed_dir,
                    splits=("dev",),
                    trainer_fn=_mock_train,
                    runner_factory=_mock_runner,
                    cpat_repair_fn=_mock_cpat_repair,
                )
            with self.assertRaises(ContractError):
                run_stage6_innovations.run_stage6_innovations(
                    track="formal",
                    dataset_dir=ds_dir,
                    primary_run_dir=sealed_dir,
                    output_dir=tmp_path / "bad_ep",
                    splits=("dev",),
                    epochs=3.5,
                    trainer_fn=_mock_train,
                    runner_factory=_mock_runner,
                    cpat_repair_fn=_mock_cpat_repair,
                )

            # 3. Execute Stage 6.2 strictly on `--splits dev` (all 4 components)
            out_s62 = tmp_path / "tier2_stage6_innovations"
            summary = run_stage6_innovations.run_stage6_innovations(
                track="formal",
                dataset_dir=ds_dir,
                primary_run_dir=sealed_dir,
                output_dir=out_s62,
                splits=("dev",),
                components=("cpat", "grid_only", "grid_cpat", "dev_fb_probe"),
                bootstrap_resamples=20,
                device_bucket="gpu_4060ti_formal",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner,
                cpat_repair_fn=_mock_cpat_repair,
            )

            # Sealed Stage 5 dir untouched byte-for-byte
            self.assertEqual(sealed_snapshot, _snapshot_tree_hashes(sealed_dir))
            # Only 1 new training (Grid-Only M3)
            self.assertEqual(len(train_calls), 1)
            self.assertIn("grid_only", train_calls[0])

            # Check all 4 components present and strictly dev-only
            self.assertEqual(summary["metadata"]["splits_evaluated"], ["dev"])
            self.assertIn("dev", summary["innovation_a_cpat_coords_m3"])
            self.assertIn("dev", summary["innovation_b_grid_only_m3"]["splits"])
            self.assertIn("dev", summary["innovation_ab_grid_cpat"])
            fbp = summary["dev_feedback_attribution_probe"]
            self.assertEqual(fbp["length_valid_shuffle_meta"]["out_of_range_steps"], 0)
            self.assertEqual(fbp["length_valid_shuffle_meta"]["fixed_points"], 0)

            # Check zero online executor leakage in ALL S+ and cross-verifier ledger entries
            lrows = [
                json.loads(line)
                for line in (out_s62 / "cost_ledger_stage62.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for r in lrows:
                cond = r["condition"]
                if any(tok in cond for tok in ("splus", ":S+", ":ctrl_S+", "cross_verifier", ":verify", ":G")):
                    self.assertEqual(r["executor_calls_online"], 0, f"Online leak in {cond}")

            # Check Markdown output renders cleanly with MiB and Post-Diagnostic notice
            md = (out_s62 / "stage62_tables.md").read_text(encoding="utf-8")
            self.assertIn("Post-Diagnostic Exploration", md)
            self.assertIn("MiB", md)
            self.assertIn("Table 6.2A.", md)
            self.assertIn("Table 6.2B.", md)
            self.assertIn("Table 6.2B-2.", md)
            self.assertIn("Table 6.2C.", md)
            self.assertIn("Table 6.2D.", md)
            self.assertIn("Table 6.2E.", md)
            self.assertIn("步号上界受限置换", md)
            self.assertIn("Standalone Equiv.", md)
            self.assertIn("记账口径说明", md)
            self.assertIn("step_upper_bound_only", fbp["length_valid_shuffle_meta"]["constraint_scope"])

            # 4. Re-running with identical config reuses Grid-Only checkpoint (0 retraining)
            train_calls.clear()
            run_stage6_innovations.run_stage6_innovations(
                track="formal",
                dataset_dir=ds_dir,
                primary_run_dir=sealed_dir,
                output_dir=out_s62,
                splits=("dev",),
                components=("grid_only",),
                bootstrap_resamples=20,
                device_bucket="gpu_4060ti_formal",
                trainer_fn=_mock_train,
                runner_factory=_mock_runner,
                cpat_repair_fn=_mock_cpat_repair,
            )
            self.assertEqual(len(train_calls), 0)

            # 5. Changing LR or coord_null_seed must NOT reuse old Grid-Only checkpoint!
            prim_key = summary["metadata"]["primary_model_key"]
            prim_mid = summary["metadata"]["primary_model_id"]
            prim_lr = summary["metadata"]["learning_rate"]
            grid_ckpt_root = (
                out_s62 / "checkpoints" / "grid_only" / prim_key / "M3_grid_only_stcot_indexed"
            )
            pb_grid = PromptBuilder(grid_representation="grid_only")
            self.assertIsNone(
                run_stage6_innovations.validate_stage62_checkpoint(
                    ckpt_root=grid_ckpt_root,
                    expected_track="formal",
                    expected_data_manifest_sha256=ds_sha,
                    expected_template_bundle_hash=pb_grid.template_bundle_hash,
                    expected_model_id=prim_mid,
                    expected_training_regime="multitask",
                    expected_task_subset="all",
                    expected_verify_cot_style="indexed",
                    expected_repair_use_state=True,
                    expected_numbered_actions=True,
                    expected_grid_representation="grid_only",
                    expected_coord_null_ratio=0.15,
                    expected_coord_null_seed=405107,  # different mask seed!
                    expected_coord_null_ids_hash="mock-mask-hash-210",
                    expected_learning_rate=prim_lr,
                    expected_batch_size=4,
                    expected_grad_accum=1,
                    expected_epochs=3.0,
                    expected_seed=405106,
                )
            )
            self.assertIsNone(
                run_stage6_innovations.validate_stage62_checkpoint(
                    ckpt_root=grid_ckpt_root,
                    expected_track="formal",
                    expected_data_manifest_sha256=ds_sha,
                    expected_template_bundle_hash=PromptBuilder("prompts", grid_representation="coords").template_bundle_hash,
                    expected_model_id=prim_mid,
                    expected_training_regime="multitask",
                    expected_task_subset="all",
                    expected_verify_cot_style="indexed",
                    expected_repair_use_state=True,
                    expected_numbered_actions=True,
                    expected_grid_representation="coords",  # different template!
                    expected_coord_null_ratio=0.15,
                    expected_coord_null_seed=405106,
                    expected_coord_null_ids_hash="mock-mask-hash-210",
                    expected_learning_rate=prim_lr,
                    expected_batch_size=4,
                    expected_grad_accum=1,
                    expected_epochs=3.0,
                    expected_seed=405106,
                )
            )

    def _build_mock_stage5_and_gate1(
        self, tmp_path: Path
    ) -> Tuple[Path, Path, Path, Path, List[str], Any, Any, Any]:
        """Build a small formal dataset, sealed Stage 5 run, and Gate 1 Grid-Only checkpoint."""
        ds_dir = tmp_path / "data_formal_mock"
        envs, tasks_by_env, _ = generate_synthetic_pool(num_envs=40, tasks_per_env=8, base_seed=991122)
        build_dataset(
            envs_by_hash=envs,
            tasks_by_env_hash=tasks_by_env,
            output_dir=ds_dir,
            track="formal",
            dataset_version="formal-v2.2-s62gate2test",
            base_seed=405106,
            quotas=SMALL_S62_QUOTAS,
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
            pb: PromptBuilder,
            ledger: Any,
            *,
            resume_from_pilot_dir: Path | None = None,
        ) -> Dict[str, Any]:
            del dataset_dir, ledger, resume_from_pilot_dir
            train_calls.append(f"{cfg.model_id}|{getattr(cfg, 'grid_representation', 'coords')}")
            output_dir.mkdir(parents=True, exist_ok=True)
            final_dir = output_dir / "final_model"
            final_dir.mkdir(parents=True, exist_ok=True)
            (final_dir / "config.json").write_text(
                json.dumps({"model_type": "t5", "model_id": cfg.model_id}), encoding="utf-8"
            )
            (final_dir / "pytorch_model.bin").write_text(
                f"{cfg.model_id}:{pb.grid_representation}:{cfg.seed}", encoding="utf-8"
            )
            ckpt_hash = compute_checkpoint_hash(final_dir, None, dtype_str="float32")
            manifest = {
                "schema_version": "2.0",
                "contract_version": "2.2",
                "data_manifest_sha256": ds_sha,
                "prompt_template_bundle_hash": pb.template_bundle_hash,
                "is_resumable_pilot": False,
                "pilot_resumed": False,
                "config": {
                    "model_id": cfg.model_id,
                    "training_regime": cfg.training_regime,
                    "task_subset": cfg.task_subset,
                    "verify_cot_style": cfg.verify_cot_style,
                    "repair_use_state": cfg.repair_use_state,
                    "numbered_actions": cfg.numbered_actions,
                    "grid_representation": getattr(cfg, "grid_representation", "coords"),
                    "coord_null_ratio": cfg.coord_null_ratio,
                    "coord_null_seed": cfg.coord_null_seed,
                    "learning_rate": cfg.learning_rate,
                    "per_device_train_batch_size": cfg.per_device_train_batch_size,
                    "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
                    "num_train_epochs": cfg.num_train_epochs,
                    "bf16": False,
                    "seed": cfg.seed,
                    "track": cfg.track,
                },
                "data_export": {
                    "train": {"coord_null_count": 210, "coord_null_ids_hash": "mock-mask-hash-210"},
                    "train_token_stats": {"mean_input_tokens": 250.0, "p95_input_tokens": 310, "max_input_tokens_seen": 330, "unk_count": 0},
                },
                "model_info": {"model_id": cfg.model_id, "n_params": 76_961_152, "bf16_active": False},
                "training_metrics": {
                    "global_steps": 120,
                    "epochs_completed": 3.0,
                    "wall_seconds": 10.0,
                    "est_input_tokens": 4000,
                    "est_target_tokens": 400,
                    "peak_vram_allocated_mb": 1500.0,
                    "peak_vram_reserved_mb": 2000.0,
                },
                "checkpoint_dir": str(final_dir),
                "checkpoint_hash": ckpt_hash,
            }
            (output_dir / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            return manifest

        def _mock_runner(ckpt_spec: Any, base_model_id: str, max_in: int) -> ModelRunner:
            del max_in
            label = "dict" if isinstance(ckpt_spec, Mapping) else Path(str(ckpt_spec)).parent.name
            return _MockS62Runner(base_model_id, label)

        def _mock_cpat_repair(
            runner: ModelRunner,
            *,
            prompt: RenderedPrompt,
            request_id: str,
            hard_bans: Sequence[TabuEdge] = (),
            soft_penalties: Optional[Mapping[TabuEdge, float]] = None,
            soft_lambda: float = 0.0,
        ) -> Tuple[ModelCallResult, Dict[str, Any]]:
            del soft_lambda
            candidates = [["up"], ["down"], ["left"], ["right"], ["down", "right"]]
            chosen = ["down", "right"]
            triggered = 0
            for cand in candidates:
                if not route_violates_hard_bans(cand, hard_bans):
                    if cand != ["up"] and hard_bans:
                        triggered = 1
                    chosen = cand
                    break
            call = ModelCallResult(
                request_id=request_id,
                status="ok",
                raw_text=" ".join(chosen),
                error_code=None,
                finish_reason="eos",
                input_tokens=64,
                output_tokens=len(chosen),
                latency_ms=1.0,
                model_id=runner.model_id,
                checkpoint_hash=runner.checkpoint_hash,
                config_hash=runner.config_hash,
                prompt_hash=prompt.prompt_hash,
            )
            return call, {
                "hard_ban_count": len(list(hard_bans)),
                "soft_penalty_count": len(soft_penalties or {}),
                "hard_ban_triggered_steps": triggered,
                "soft_penalty_changed_steps": 1 if soft_penalties else 0,
                "cpat_infeasible": False,
                "infeasible_reason": None,
            }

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
        gate1_dir = tmp_path / "tier2_stage6_innovations"
        train_calls.clear()
        s1 = run_stage6_innovations.run_stage6_innovations(
            track="formal",
            dataset_dir=ds_dir,
            primary_run_dir=sealed_dir,
            output_dir=gate1_dir,
            splits=("dev",),
            components=("grid_only",),
            bootstrap_resamples=20,
            device_bucket="gpu_4060ti_formal",
            trainer_fn=_mock_train,
            runner_factory=_mock_runner,
            cpat_repair_fn=_mock_cpat_repair,
        )
        prim_key = s1["metadata"]["primary_model_key"]
        gate1_grid_ckpt = gate1_dir / "checkpoints" / "grid_only" / prim_key / "M3_grid_only_stcot_indexed"
        return ds_dir, sealed_dir, gate1_dir, gate1_grid_ckpt, train_calls, _mock_train, _mock_runner, _mock_cpat_repair

    def test_require_existing_grid_ckpt_missing_or_tampered_aborts_before_test_load(self) -> None:
        """Gate 2 Blocker #1: missing or tampered weights MUST raise ContractError BEFORE loading test splits."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir, sealed_dir, gate1_dir, gate1_grid_ckpt, train_calls, mock_train, mock_runner, mock_cpat = (
                self._build_mock_stage5_and_gate1(tmp_path)
            )
            gate1_snapshot = _snapshot_tree_hashes(gate1_dir)
            sealed_snapshot = _snapshot_tree_hashes(sealed_dir)

            # Remove test_id/test_ood files: if validation didn't run BEFORE load_split_bundle,
            # FileNotFoundError would occur instead of checkpoint ContractError.
            for pat in ("*test_id*", "*test_ood*"):
                for tf in list(ds_dir.rglob(pat)):
                    if tf.is_file():
                        tf.unlink()

            # 1a. Missing Grid-Only checkpoint with --require-existing-grid-ckpt -> ContractError, 0 retrain
            train_calls.clear()
            with self.assertRaisesRegex(ContractError, "Required checkpoint missing"):
                run_stage6_innovations.run_stage6_innovations(
                    track="formal",
                    dataset_dir=ds_dir,
                    primary_run_dir=sealed_dir,
                    output_dir=tmp_path / "gate2_missing",
                    grid_ckpt_dir=tmp_path / "does_not_exist_ckpt",
                    require_existing_grid_ckpt=True,
                    splits=("dev", "test_id", "test_ood"),
                    components=("cpat", "grid_only", "grid_cpat"),
                    device_bucket="gpu_4060ti_formal",
                    trainer_fn=mock_train,
                    runner_factory=mock_runner,
                    cpat_repair_fn=mock_cpat,
                )
            self.assertEqual(len(train_calls), 0)
            self.assertFalse((tmp_path / "gate2_missing").exists())

            # 1b. Tampered Grid-Only checkpoint weight bytes -> compute_checkpoint_hash mismatch BEFORE test load
            tampered_grid = tmp_path / "tampered_grid_ckpt"
            shutil.copytree(gate1_grid_ckpt, tampered_grid)
            bin_path = tampered_grid / "final_model" / "pytorch_model.bin"
            bin_path.write_text(bin_path.read_text(encoding="utf-8") + "TAMPERED", encoding="utf-8")

            with self.assertRaisesRegex(ContractError, "Checkpoint weight hash mismatch"):
                run_stage6_innovations.run_stage6_innovations(
                    track="formal",
                    dataset_dir=ds_dir,
                    primary_run_dir=sealed_dir,
                    output_dir=tmp_path / "gate2_tampered_grid",
                    grid_ckpt_dir=tampered_grid,
                    require_existing_grid_ckpt=True,
                    splits=("dev", "test_id", "test_ood"),
                    components=("cpat", "grid_only", "grid_cpat"),
                    device_bucket="gpu_4060ti_formal",
                    trainer_fn=mock_train,
                    runner_factory=mock_runner,
                    cpat_repair_fn=mock_cpat,
                )
            self.assertEqual(len(train_calls), 0)

            # 1c. Tampered Stage 5 Coords-M3 checkpoint weight bytes -> ContractError BEFORE test load
            tampered_stage5 = tmp_path / "tampered_stage5"
            shutil.copytree(sealed_dir, tampered_stage5)
            prim_key = json.loads((sealed_dir / "summary_bundle.json").read_text(encoding="utf-8"))[
                "primary_selection"
            ]["selected_model_key"]
            coords_bin = (
                tampered_stage5 / "checkpoints" / prim_key / "M3_multitask_stcot_indexed" / "final_model" / "pytorch_model.bin"
            )
            coords_bin.write_text(coords_bin.read_text(encoding="utf-8") + "X", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "Checkpoint weight hash mismatch"):
                run_stage6_innovations.run_stage6_innovations(
                    track="formal",
                    dataset_dir=ds_dir,
                    primary_run_dir=tampered_stage5,
                    output_dir=tmp_path / "gate2_tampered_coords",
                    grid_ckpt_dir=gate1_grid_ckpt,
                    require_existing_grid_ckpt=True,
                    splits=("dev", "test_id", "test_ood"),
                    components=("cpat", "grid_only", "grid_cpat"),
                    device_bucket="gpu_4060ti_formal",
                    trainer_fn=mock_train,
                    runner_factory=mock_runner,
                    cpat_repair_fn=mock_cpat,
                )

            # 1d. Valid external Gate 1 checkpoint + isolated Gate 2 dir -> 0 retrain, Gate 1 untouched,
            #     and historical Grid-Only training replayed with cache_hit=True (standalone-only)!
            gate2_out = tmp_path / "tier2_stage6_innovations_gate2"
            s2 = run_stage6_innovations.run_stage6_innovations(
                track="formal",
                dataset_dir=ds_dir,
                primary_run_dir=sealed_dir,
                output_dir=gate2_out,
                grid_ckpt_dir=gate1_grid_ckpt,
                require_existing_grid_ckpt=True,
                splits=("dev",),
                components=("cpat", "grid_only", "grid_cpat"),
                bootstrap_resamples=20,
                device_bucket="gpu_4060ti_formal",
                trainer_fn=mock_train,
                runner_factory=mock_runner,
                cpat_repair_fn=mock_cpat,
            )
            self.assertEqual(len(train_calls), 0)
            self.assertEqual(gate1_snapshot, _snapshot_tree_hashes(gate1_dir))
            self.assertEqual(sealed_snapshot, _snapshot_tree_hashes(sealed_dir))
            self.assertTrue(s2["innovation_b_grid_only_m3"]["reused"])
            train_cond = f"stage62_grid_only:{prim_key}:M3"
            train_led = s2["cost_ledger_summary"]["by_condition"][train_cond]
            self.assertEqual(train_led["actual_spend"]["model_calls"], 0)
            self.assertEqual(train_led["actual_spend"]["wall_ms"], 0.0)
            self.assertEqual(train_led["standalone_equivalent_spend"]["model_calls"], 120)
            self.assertAlmostEqual(train_led["standalone_equivalent_spend"]["wall_seconds"], 10.0, places=3)
            self.assertEqual(train_led["cache_hits"], 1)

    def test_shared_g_import_validation_and_dual_cost_accounting(self) -> None:
        """Gate 2 Blocker #2: reject duplicate/extra G IDs, keep missing in denominator, log cache_hit=True dual costs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_s62"
            envs, tasks_by_env, _ = generate_synthetic_pool(num_envs=40, tasks_per_env=8, base_seed=991122)
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="formal",
                dataset_version="formal-v2.2-gimport",
                base_seed=405106,
                quotas=SMALL_S62_QUOTAS,
            )
            bundle = load_split_bundle(ds_dir, "dev", include_private_targets=True)
            gen_manifest = bundle.samples_by_task["generate"]
            pb = PromptBuilder(grid_representation="coords")
            runner = _MockS62Runner("mock/flan-t5-small", "coords")

            def _mock_cpat(
                r: ModelRunner,
                *,
                prompt: RenderedPrompt,
                request_id: str,
                hard_bans: Sequence[TabuEdge] = (),
                soft_penalties: Optional[Mapping[TabuEdge, float]] = None,
                soft_lambda: float = 0.0,
            ) -> Tuple[ModelCallResult, Dict[str, Any]]:
                del soft_lambda
                candidates = [["up"], ["down"], ["left"], ["right"], ["down", "right"]]
                chosen = next((c for c in candidates if not route_violates_hard_bans(c, hard_bans)), ["down", "right"])
                call = ModelCallResult(
                    request_id=request_id,
                    status="ok",
                    raw_text=" ".join(chosen),
                    error_code=None,
                    finish_reason="eos",
                    input_tokens=50,
                    output_tokens=len(chosen),
                    latency_ms=2.0,
                    model_id=r.model_id,
                    checkpoint_hash=r.checkpoint_hash,
                    config_hash=r.config_hash,
                    prompt_hash=prompt.prompt_hash,
                )
                return call, {
                    "hard_ban_count": len(list(hard_bans)),
                    "soft_penalty_count": len(soft_penalties or {}),
                    "hard_ban_triggered_steps": 1 if hard_bans else 0,
                    "soft_penalty_changed_steps": 1 if soft_penalties else 0,
                    "cpat_infeasible": False,
                    "infeasible_reason": None,
                }

            src_cond = "dev:flan_t5_small:M3:G"
            base_rows: List[Dict[str, Any]] = []
            src_ledger = CostLedger()
            for idx, rec in enumerate(gen_manifest):
                sid = rec["sample_id"]
                tv = bundle.tasks_by_hash[rec["task_hash"]]
                ex = execute(tv, ["up"]).to_dict()
                base_rows.append(
                    {
                        "run_id": "stage5-mock",
                        "sample_id": sid,
                        "condition": src_cond,
                        "status": "ok",
                        "error_code": None,
                        "final_actions": ["up"],
                        "final_execution": ex,
                        "round1_valid": ex["valid"],
                    }
                )
                src_ledger.add(
                    CostRecord(
                        call_id=f"s5:{src_cond}:{sid}:gen",
                        device_bucket="gpu_4060ti_formal",
                        phase="infer",
                        condition=src_cond,
                        sample_id=sid,
                        cache_hit=False,
                        input_tokens=110 + idx,
                        output_tokens=5 + idx,
                        wall_ms=40.0 + idx,
                        model_calls=1,
                    )
                )
            src_ledger_path = tmp_path / "stage5_cost_ledger.jsonl"
            src_ledger.write_jsonl(src_ledger_path)

            # 2a. Duplicate sample_id -> ContractError
            dup_path = tmp_path / "dup_g.jsonl"
            run_formal_track._write_jsonl(dup_path, base_rows + [base_rows[0]])
            with self.assertRaisesRegex(ContractError, "Duplicate sample_id"):
                run_stage6_innovations.run_cpat_study_on_split(
                    label="coords_m3",
                    bundle=bundle,
                    runner=runner,
                    pb=pb,
                    out_dir=tmp_path / "out_dup",
                    ledger=CostLedger(),
                    device_bucket="gpu_4060ti_formal",
                    cot_style="indexed",
                    numbered_actions=True,
                    k_rounds=2,
                    soft_lambda=4.0,
                    seed=405106,
                    bootstrap_resamples=20,
                    cpat_repair_fn=_mock_cpat,
                    preloaded_g_path=dup_path,
                    preloaded_g_ledger_path=src_ledger_path,
                    preloaded_g_condition=src_cond,
                    run_ctrl_cpat=False,
                )

            # 2b. Extra unknown sample_id -> ContractError
            extra_path = tmp_path / "extra_g.jsonl"
            extra_row = {**base_rows[0], "sample_id": "p6v22_dev_generate_EXTRA999"}
            run_formal_track._write_jsonl(extra_path, base_rows + [extra_row])
            with self.assertRaisesRegex(ContractError, "Unexpected extra sample_id"):
                run_stage6_innovations.run_cpat_study_on_split(
                    label="coords_m3",
                    bundle=bundle,
                    runner=runner,
                    pb=pb,
                    out_dir=tmp_path / "out_extra",
                    ledger=CostLedger(),
                    device_bucket="gpu_4060ti_formal",
                    cot_style="indexed",
                    numbered_actions=True,
                    k_rounds=2,
                    soft_lambda=4.0,
                    seed=405106,
                    bootstrap_resamples=20,
                    cpat_repair_fn=_mock_cpat,
                    preloaded_g_path=extra_path,
                    preloaded_g_ledger_path=src_ledger_path,
                    preloaded_g_condition=src_cond,
                    run_ctrl_cpat=False,
                )

            # 2c. Missing 1 manifest sample_id -> kept in denominator as status="error", error_code="missing_initial_gen"
            missing_sid = base_rows[-1]["sample_id"]
            miss_path = tmp_path / "miss_g.jsonl"
            run_formal_track._write_jsonl(miss_path, base_rows[:-1])
            led_miss = CostLedger()
            res_miss = run_stage6_innovations.run_cpat_study_on_split(
                label="coords_m3",
                bundle=bundle,
                runner=runner,
                pb=pb,
                out_dir=tmp_path / "out_miss",
                ledger=led_miss,
                device_bucket="gpu_4060ti_formal",
                cot_style="indexed",
                numbered_actions=True,
                k_rounds=2,
                soft_lambda=4.0,
                seed=405106,
                bootstrap_resamples=20,
                cpat_repair_fn=_mock_cpat,
                preloaded_g_path=miss_path,
                preloaded_g_ledger_path=src_ledger_path,
                preloaded_g_condition=src_cond,
                run_ctrl_cpat=False,
            )
            self.assertEqual(res_miss["G_shared"]["n_total"], len(gen_manifest))
            self.assertEqual(res_miss["g_missing_initial_gen_count"], 1)
            shared_g_written = [
                json.loads(line)
                for line in (tmp_path / "out_miss" / "pred_e2e_G_shared.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            miss_rec = [r for r in shared_g_written if r["sample_id"] == missing_sid][0]
            self.assertEqual(miss_rec["status"], "error")
            self.assertEqual(miss_rec["error_code"], "missing_initial_gen")
            for arm_name, adata in res_miss["e2e_arms"].items():
                self.assertEqual(adata["k2"]["n_total"], len(gen_manifest))
                self.assertEqual(adata["spend"]["cache_hits"], len(gen_manifest) - 1, arm_name)

            # 2d. Full valid preloaded G -> ALL 6 CPAT arms get exact cache_hit=True dual costs from source ledger!
            full_path = tmp_path / "full_g.jsonl"
            run_formal_track._write_jsonl(full_path, base_rows)
            led_full = CostLedger()
            res_full = run_stage6_innovations.run_cpat_study_on_split(
                label="coords_m3",
                bundle=bundle,
                runner=runner,
                pb=pb,
                out_dir=tmp_path / "out_full",
                ledger=led_full,
                device_bucket="gpu_4060ti_formal",
                cot_style="indexed",
                numbered_actions=True,
                k_rounds=2,
                soft_lambda=4.0,
                seed=405106,
                bootstrap_resamples=20,
                cpat_repair_fn=_mock_cpat,
                preloaded_g_path=full_path,
                preloaded_g_ledger_path=src_ledger_path,
                preloaded_g_condition=src_cond,
                run_ctrl_cpat=False,
            )
            exp_g_in = sum(110 + i for i in range(len(gen_manifest)))
            exp_g_out = sum(5 + i for i in range(len(gen_manifest)))
            exp_g_wall_ms = sum(40.0 + i for i in range(len(gen_manifest)))
            self.assertEqual(res_full["G_spend"]["actual_model_calls"], 0)
            self.assertEqual(res_full["G_spend"]["standalone_model_calls"], len(gen_manifest))
            self.assertEqual(res_full["G_spend"]["standalone_output_tokens"], exp_g_out)

            led_sum = led_full.summarize()["by_condition"]
            for arm_name, adata in res_full["e2e_arms"].items():
                cond = f"dev:coords_m3:{arm_name}"
                sp = adata["spend"]
                self.assertEqual(sp["cache_hits"], len(gen_manifest))
                self.assertEqual(sp["standalone_model_calls"], sp["actual_model_calls"] + len(gen_manifest))
                self.assertEqual(sp["standalone_input_tokens"], sp["actual_input_tokens"] + exp_g_in)
                self.assertEqual(sp["standalone_output_tokens"], sp["actual_output_tokens"] + exp_g_out)
                self.assertAlmostEqual(
                    sp["standalone_wall_seconds"] - sp["actual_wall_seconds"],
                    round(exp_g_wall_ms / 1000.0, 3),
                    places=2,
                )
                # Confirm ledger records carry shared_source_condition and cache_hit=True
                arm_cached = [r for r in led_full.records if r.condition == cond and r.cache_hit]
                self.assertEqual(len(arm_cached), len(gen_manifest))
                self.assertTrue(all(r.shared_source_condition == src_cond for r in arm_cached))
                self.assertEqual(led_sum[cond]["cache_hits"], len(gen_manifest))
                self.assertEqual(
                    led_sum[cond]["standalone_equivalent_spend"]["output_tokens"],
                    sp["standalone_output_tokens"],
                )

            # 2e. Source ledger missing CostRecord for an imported G sample -> ContractError (no silent omission)
            empty_ledger_path = tmp_path / "empty_cost_ledger.jsonl"
            empty_ledger_path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "Missing source G CostRecord"):
                run_stage6_innovations.run_cpat_study_on_split(
                    label="coords_m3",
                    bundle=bundle,
                    runner=runner,
                    pb=pb,
                    out_dir=tmp_path / "out_no_cost",
                    ledger=CostLedger(),
                    device_bucket="gpu_4060ti_formal",
                    cot_style="indexed",
                    numbered_actions=True,
                    k_rounds=2,
                    soft_lambda=4.0,
                    seed=405106,
                    bootstrap_resamples=20,
                    cpat_repair_fn=_mock_cpat,
                    preloaded_g_path=full_path,
                    preloaded_g_ledger_path=empty_ledger_path,
                    preloaded_g_condition=src_cond,
                    run_ctrl_cpat=False,
                )

    def test_eplus_cpat_k1_to_k2_regression_raises_contract_error(self) -> None:
        """Gate 2 Blocker #3: K1=True -> K2=False on arm3_cpat_E+ MUST raise ContractError (no silent bypass)."""
        regressed_preds = [
            {
                "sample_id": "s1",
                "round1_valid": True,
                "final_execution": {"valid": False, "feasible": False},
            },
            {
                "sample_id": "s2",
                "round1_valid": False,
                "final_execution": {"valid": False, "feasible": False},
            },
        ]
        # Must trigger scorer.py's E+ falsifiable invariant via canonical E+__arm3_cpat_E+ naming
        with self.assertRaisesRegex(ContractError, "E\\+__arm3_cpat_E\\+"):
            run_stage6_innovations._compute_arm_k1_to_k2_transitions(
                regressed_preds, arm_name="arm3_cpat_E+", is_s_branch=False
            )
        with self.assertRaisesRegex(ContractError, "E\\+__ctrl_arm3_cpat_E\\+"):
            run_stage6_innovations._compute_arm_k1_to_k2_transitions(
                regressed_preds, arm_name="ctrl_arm3_cpat_E+", is_s_branch=False
            )
        # S+ branch is allowed to report regression honestly without raising
        s_trans = run_stage6_innovations._compute_arm_k1_to_k2_transitions(
            regressed_preds, arm_name="arm4_splus_baseline", is_s_branch=True
        )
        self.assertEqual(s_trans["n_regressed"], 1)

        # End-to-end wiring check inside run_cpat_study_on_split with a deliberately regressed arm3_cpat_E+
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_reg"
            envs, tasks_by_env, _ = generate_synthetic_pool(num_envs=40, tasks_per_env=8, base_seed=991122)
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="formal",
                dataset_version="formal-v2.2-reg",
                base_seed=405106,
                quotas=SMALL_S62_QUOTAS,
            )
            bundle = load_split_bundle(ds_dir, "dev", include_private_targets=True)
            pb = PromptBuilder(grid_representation="coords")
            runner = _MockS62Runner("mock/flan-t5-small", "coords")
            real_chain = run_stage6_innovations._run_cpat_repair_chain_for_sample

            def _sabotaged_chain(**kwargs: Any) -> Dict[str, Any]:
                if kwargs["arm_kind"] == "cpat_E":
                    tv: TaskView = kwargs["task"]
                    good = shortest_path(tv) or ["right"]
                    # Find an invalid route to simulate K1=True -> K2=False regression
                    bad = ["jump"]
                    return {
                        "final_actions": bad,
                        "round1_actions": good,
                        "rounds": [],
                        "hard_ban_triggered_steps": 0,
                        "soft_penalty_changed_steps": 0,
                        "cpat_infeasible_calls": 0,
                    }
                return real_chain(**kwargs)

            def _noop_cpat(
                r: ModelRunner,
                *,
                prompt: RenderedPrompt,
                request_id: str,
                hard_bans: Sequence[TabuEdge] = (),
                **kw: Any,
            ) -> Tuple[ModelCallResult, Dict[str, Any]]:
                del kw
                candidates = [["right"], ["down"], ["left"], ["up"], ["down", "right"]]
                chosen = next((c for c in candidates if not route_violates_hard_bans(c, hard_bans)), ["down", "right"])
                return (
                    ModelCallResult(
                        request_id=request_id,
                        status="ok",
                        raw_text=" ".join(chosen),
                        error_code=None,
                        finish_reason="eos",
                        input_tokens=32,
                        output_tokens=len(chosen),
                        latency_ms=1.0,
                        model_id=r.model_id,
                        checkpoint_hash=r.checkpoint_hash,
                        config_hash=r.config_hash,
                        prompt_hash=prompt.prompt_hash,
                    ),
                    {
                        "hard_ban_count": len(list(hard_bans)),
                        "soft_penalty_count": 0,
                        "hard_ban_triggered_steps": 1 if hard_bans else 0,
                        "soft_penalty_changed_steps": 0,
                        "cpat_infeasible": False,
                        "infeasible_reason": None,
                    },
                )

            with patch.object(run_stage6_innovations, "_run_cpat_repair_chain_for_sample", side_effect=_sabotaged_chain):
                with self.assertRaisesRegex(ContractError, "E\\+__arm3_cpat_E\\+"):
                    run_stage6_innovations.run_cpat_study_on_split(
                        label="coords_m3",
                        bundle=bundle,
                        runner=runner,
                        pb=pb,
                        out_dir=tmp_path / "out_reg",
                        ledger=CostLedger(),
                        device_bucket="gpu_4060ti_formal",
                        cot_style="indexed",
                        numbered_actions=True,
                        k_rounds=2,
                        soft_lambda=4.0,
                        seed=405106,
                        bootstrap_resamples=20,
                        cpat_repair_fn=_noop_cpat,
                        run_ctrl_cpat=False,
                    )

    def test_cross_verifier_parse_error_abstain_excluded_from_false_accepted(self) -> None:
        """Gate 2 Refinement #4: parse errors / abstains MUST NOT be counted in n_collision_false_accepted."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_dir = tmp_path / "data_cv"
            envs, tasks_by_env, _ = generate_synthetic_pool(num_envs=40, tasks_per_env=8, base_seed=991122)
            build_dataset(
                envs_by_hash=envs,
                tasks_by_env_hash=tasks_by_env,
                output_dir=ds_dir,
                track="formal",
                dataset_version="formal-v2.2-cv",
                base_seed=405106,
                quotas=SMALL_S62_QUOTAS,
            )
            bundle = load_split_bundle(ds_dir, "dev", include_private_targets=True)
            gen_manifest = bundle.samples_by_task["generate"]
            pb_grid = PromptBuilder(grid_representation="grid_only")

            # Construct synthetic sealed G predictions containing 3 collision failures + valid routes for the rest
            sealed_rows: List[Dict[str, Any]] = []
            col_sids: List[str] = []
            for rec in gen_manifest:
                sid = rec["sample_id"]
                tv = bundle.tasks_by_hash[rec["task_hash"]]
                if len(col_sids) < 3:
                    col_sids.append(sid)
                    sealed_rows.append(
                        {
                            "sample_id": sid,
                            "status": "ok",
                            "final_actions": ["right", "down"],
                            "final_execution": {
                                "valid": False,
                                "feasible": False,
                                "step": 2,
                                "reason": "collision",
                            },
                        }
                    )
                else:
                    ref = shortest_path(tv) or ["right"]
                    sealed_rows.append(
                        {
                            "sample_id": sid,
                            "status": "ok",
                            "final_actions": ref,
                            "final_execution": execute(tv, ref).to_dict(),
                        }
                    )

            sealed_g_path = tmp_path / "sealed_g.jsonl"
            run_formal_track._write_jsonl(sealed_g_path, sealed_rows)

            class _TriOutcomeVerifier(_MockS62Runner):
                def verify_plan(
                    self,
                    task: TaskView,
                    candidate_actions: Sequence[str],
                    prompt: RenderedPrompt,
                    *,
                    sample_id: str,
                    request_id: str,
                ) -> ModelCallResult:
                    del candidate_actions
                    r, c = task.start
                    if sample_id == col_sids[0]:
                        # Detected collision with exact step
                        raw = f"0:{r},{c} 1:{r},{c+1} 2:{r+1},{c+1}! || invalid | step=2 | reason=collision"
                    elif sample_id == col_sids[1]:
                        # True false-accept: parsed.valid is True
                        raw = f"0:{r},{c} 1:{r},{c+1} 2:{task.goal[0]},{task.goal[1]}=G || valid"
                    else:
                        # Unparseable abstain output: parsed.parse_ok is False
                        raw = "UNPARSEABLE_GARBLED_ABSTAIN_NO_VERDICT"
                    return self._res(raw, prompt, request_id, out_toks=12)

            cv = run_stage6_innovations.run_cross_verifier_fixed_candidate_audit(
                bundle=bundle,
                sealed_g_path=sealed_g_path,
                grid_runner=_TriOutcomeVerifier("mock/flan-t5-small", "grid_only"),
                pb_grid=pb_grid,
                out_dir=tmp_path / "cv_out",
                ledger=CostLedger(),
                device_bucket="gpu_4060ti_formal",
                cot_style="indexed",
                numbered_actions=True,
            )
            self.assertEqual(cv["n_collision_g_failed"], 3)
            self.assertEqual(cv["n_collision_detected"], 1)
            self.assertEqual(cv["n_collision_localized"], 1)
            self.assertEqual(cv["n_collision_false_accepted"], 1)  # strictly parsed.valid is True!
            self.assertEqual(cv["n_collision_parse_error"], 1)     # abstain separated cleanly!
            self.assertEqual(cv["n_parse_error"], 1)
            self.assertEqual(
                cv["n_collision_detected"] + cv["n_collision_false_accepted"] + cv["n_collision_parse_error"],
                cv["n_collision_g_failed"],
            )


if __name__ == "__main__":
    unittest.main()
