#!/usr/bin/env python3
"""Single declarative CLI for AIAA 4051 Project 6 V3 Clean-Slate Rebuild.

Subcommands: build-data, pilot, train-planner, train-verifier, eval-dev,
select-primary, oof-collect, oof-eval-verifier, oof-eval-2err, test-once, trace.
"""

from __future__ import annotations

# =============================================================================
# 模块 8（run_v3.py）：统一声明式实验 CLI 与一次性封存开箱编排器
# 核心职责：
#   1. 全命令统一走 _run_logged() 结算壁钟耗时、GPU-h 与峰值显存（GiB），失败同样入账
#   2. train-planner / train-verifier：先设全局种子再建模型，严格校验 4,000 跨 run 并集与 Step-40 Pilot
#   3. _parse_and_validate_freeze_manifest()：建锁前全量校验代码摘要、权重角色/SHA-256 与单因素消融
#   4. cmd_test_once()：双确认 + 排他锁一次性执行 16 项封存评测与 D4 聚类配对 Bootstrap
# =============================================================================

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from transformers import AutoTokenizer

from v3.cpat import generate_cpat_candidates
from v3.data import (
    PROTECTED_V3_FILENAMES, SealedTestAuthorization, acquire_sealed_test_lock,
    audit_and_register_training_run, build_explore_v3_dataset, build_sealed_v3_test_splits,
    collect_canonical_audit_cases, compute_record_fingerprint, load_split, propose_double_error,
    read_jsonl, verify_perturbation_replay, write_jsonl,
)
from v3.engine import (
    VALID_SEARCH_PROTOCOLS, build_twin_aware_batches, calibrate_verifier_temperature,
    collate_planner_batch, collate_verifier_batch, prepare_planner_examples,
    prepare_verifier_examples, run_arm_e_one, run_arm_s_one, run_training_loop,
    score_plan_with_verifier, seed_everything,
)
from v3.eval import (
    ComputeLedger, cluster_paired_bootstrap, score_plan_predictions,
    score_verification, select_primary_model,
)
from v3.grid import (
    ContractError, Coord, TaskView, assert_v3_output_path,
    audit_upstream_parity, execute, file_sha256, sha256_canon,
)
from v3.model import (
    GroundedSurvivalVerifier, SpatialPlanner, compute_head_init_sha256,
    compute_planner_chunk_denominators, compute_verifier_chunk_denominators,
)
from v3.prompts import (
    ALPHA_UNARY_MAX_LEN, DEFAULT_MAX_LEN, choose_shift,
    encode_prompt_with_spans, get_action_token_tables,
)

CODE_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT
SEALED_SPLITS = frozenset({"test_id", "test_ood", "test_dense", "test_7x7"})
REQUIRED_SEALED_SPLITS = frozenset({"test_id", "test_ood"})


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dev_type(dev: torch.device) -> str:
    return "gpu_4060ti" if dev.type == "cuda" else "cpu"


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=CODE_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _git_dirty() -> bool:
    try:
        cmd = ["git", "status", "--porcelain", "--", "v3", "run_v3.py", "configs/v3.json"]
        return bool(subprocess.check_output(cmd, cwd=CODE_ROOT, text=True).strip())
    except Exception:
        return True


def _code_manifest_sha256() -> str:
    """Content digest of all V3 production code & config for exact provenance."""
    h = hashlib.sha256()
    paths = sorted((CODE_ROOT / "v3").glob("*.py")) + [CODE_ROOT / "run_v3.py", CODE_ROOT / "configs/v3.json"]
    for p in paths:
        if p.is_file():
            h.update(str(p.relative_to(CODE_ROOT)).encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def _safe_oof_path(runs_dir: Path, name: str) -> Path:
    """Confine OOF files strictly under runs_dir/oof/ with no traversal or protected names."""
    if not name or Path(name).name != name or "/" in name or "\\" in name or ".." in name:
        raise ContractError(f"Unsafe OOF filename rejected (path traversal forbidden): {name!r}")
    if not name.endswith(".jsonl") or name in PROTECTED_V3_FILENAMES:
        raise ContractError(f"Invalid or protected OOF filename rejected: {name!r}")
    oof_dir = assert_v3_output_path(runs_dir / "oof", project_root=ROOT)
    target = assert_v3_output_path(oof_dir / name, project_root=ROOT)
    if target.parent != oof_dir:
        raise ContractError(f"Resolved OOF path escaped oof directory: {target}")
    return target


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    p = assert_v3_output_path(path, project_root=ROOT)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _validate_oof_fold(fold: Optional[int]) -> Optional[int]:
    if fold is not None and fold not in (0, 1):
        raise ContractError(f"oof_exclude_fold must be None, 0, or 1; got {fold}")
    return fold


def _resolve_model_and_lrs(cfg: Mapping[str, Any], exp: Mapping[str, Any]) -> Tuple[str, str, float, float]:
    model_id = str(exp["model_id"])
    if model_id == "PRIMARY":
        sel_p = ROOT / cfg["paths"]["primary_selection"]
        if not sel_p.is_file():
            raise ContractError(f"Primary model not selected yet: missing {sel_p}")
        model_id = str(json.loads(sel_p.read_text(encoding="utf-8"))["primary_model_id"])
    rev = cfg["pinned_revisions"].get(model_id)
    if not rev:
        raise ContractError(f"Unpinned model_id {model_id!r} missing from pinned_revisions.")
    dfl = cfg["backbone_defaults"][model_id]
    b_lr = float(exp.get("backbone_lr") or dfl["backbone_lr"])
    h_lr = float(exp.get("head_lr") or dfl["head_lr"])
    return model_id, str(rev), b_lr, h_lr


def _save_run(run_dir: Path, summary: Mapping[str, Any], preds: Optional[List[Dict[str, Any]]] = None) -> None:
    d = assert_v3_output_path(run_dir, project_root=ROOT)
    _write_json(d / "summary.json", summary)
    if preds is not None:
        write_jsonl(d / "predictions.jsonl", preds, project_root=ROOT)


def _cuda_vram_gb(dev: torch.device) -> Tuple[float, float]:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0
    gb = float(1024**3)
    return (
        round(torch.cuda.max_memory_allocated(dev) / gb, 4),
        round(torch.cuda.max_memory_reserved(dev) / gb, 4),
    )


# 统一账本包装器：运行前检查 20 GPU-h 余量，重置显存峰值，结束及异常时均自动结算入账
def _run_logged(
    ledger: ComputeLedger, run_id: str, phase: str, stage: str, dev: torch.device,
    fn: Callable[[], Tuple[Any, Dict[str, Any]]],
) -> Any:
    """Unified wrapper: pre-run cap guard, full wall timing, peak VRAM, & failure settlement."""
    ledger.assert_within_cap(require_headroom=(dev.type == "cuda"))
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
    t0, status, meta = time.perf_counter(), "ok", {}
    try:
        res, meta = fn()
        return res
    except Exception:
        status = "failed"
        raise
    finally:
        wall = time.perf_counter() - t0
        va_live, vr_live = _cuda_vram_gb(dev)
        va = float(meta.get("vram_alloc_gb", 0.0)) or va_live
        vr = float(meta.get("vram_res_gb", 0.0)) or vr_live
        ledger.log(
            run_id=run_id, phase=phase, stage=stage, device_type=_dev_type(dev), wall_sec=wall,
            gpu_hours=(wall / 3600.0 if dev.type == "cuda" else 0.0),
            vram_alloc_gb=va, vram_res_gb=vr, status=status, meta=meta,
        )


def _load_ckpt_model(kind: str, ckpt_dir: Path, dev: torch.device, *, temp_override: Optional[float] = None):
    ck = torch.load(ckpt_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    exp, prov = ck["exp"], ck["provenance"]
    mid, rev = exp["resolved_model_id"], prov["pinned_revision"]
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, revision=rev)
    if kind == "planner":
        m: torch.nn.Module = SpatialPlanner(
            mid, use_2d_pos=bool(exp.get("use_2d_pos", True)),
            use_affordance=bool(exp.get("use_affordance", False)), revision=rev,
        )
    else:
        m = GroundedSurvivalVerifier(
            mid, arch=exp.get("arch", "grounded_survival"), gru_dim=int(exp.get("gru_dim", 192)),
            use_2d_pos=bool(exp.get("use_2d_pos", True)), revision=rev,
        )
    m.load_state_dict(ck["state_dict"])
    if kind == "verifier" and temp_override is not None:
        with torch.no_grad():
            m.log_temperature.fill_(float(math.log(temp_override)))
    return m.to(dev).eval(), tok, ck


def _decode_greedy(
    planner: SpatialPlanner, tok: Any, task: TaskView, repr_mode: str, dev: torch.device, shift: Coord
) -> Tuple[List[str], float]:
    t0 = time.perf_counter()
    enc = encode_prompt_with_spans(tok, task, "generate", repr_mode=repr_mode, shift=shift)
    ids = torch.tensor([enc.input_ids], dtype=torch.long, device=dev)
    mask = torch.tensor([enc.attention_mask], dtype=torch.long, device=dev)
    cpos = (
        None if enc.canvas_positions is None
        else torch.tensor([enc.canvas_positions], dtype=torch.long, device=dev)
    )
    cands = generate_cpat_candidates(planner, tok, ids, mask, cpos)
    return (cands[0][0] if cands else []), (time.perf_counter() - t0) * 1000.0


def _verify_record(
    verifier: GroundedSurvivalVerifier, tok: Any, rec: Mapping[str, Any], dev: torch.device, *,
    reciprocal: bool = False, fixed_shift: Optional[Coord] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tv = TaskView.from_dict(rec["task"])
    vp, sc = score_plan_with_verifier(
        verifier, tok, tv, rec["candidate_actions"], dev,
        reciprocal=reciprocal, fixed_shift=fixed_shift,
    )
    return {
        "sample_id": rec["sample_id"], "arm": "verify", "valid": vp.valid, "step": vp.step,
        "reason": vp.reason, "p_valid": sc, "verdict_str": vp.verdict_str,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _check_ga_parity(
    model: torch.nn.Module, full_b: Dict[str, Any], chunks: Sequence[Dict[str, Any]],
    loss_fn: Callable[[torch.nn.Module, Dict[str, Any], Optional[Dict[str, int]]], torch.Tensor],
    denoms: Dict[str, int],
) -> float:
    """Zero-deepcopy exact-FP32 GA parity check (MATH SDPA on CUDA; 3x lower VRAM)."""
    was_train = model.training
    dev_cuda = next(model.parameters()).device.type == "cuda"
    old_mm, old_cd = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    model.eval()
    try:
        if dev_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        ctx = torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        with ctx:
            model.zero_grad(set_to_none=True)
            loss_fn(model, full_b, None).backward()
            full_grads: Dict[int, torch.Tensor] = {
                id(p): p.grad.detach().float().cpu().clone()
                for p in model.parameters()
                if p.grad is not None
            }
            model.zero_grad(set_to_none=True)
            for bm in chunks:
                loss_fn(model, bm, denoms).backward()
        diff_sq = norm_sq = 0.0
        for p in model.parameters():
            g1 = full_grads.get(id(p))
            g2 = None if p.grad is None else p.grad.detach().float().cpu()
            if g1 is None and g2 is None:
                continue
            if g1 is None:
                g1 = torch.zeros_like(g2)  # type: ignore[arg-type]
            if g2 is None:
                g2 = torch.zeros_like(g1)
            diff_sq += float(torch.sum((g1 - g2).double() ** 2).item())
            norm_sq += float(torch.sum(g1.double() ** 2).item())
        return float(math.sqrt(diff_sq) / (math.sqrt(norm_sq) + 1e-12))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_mm
        torch.backends.cudnn.allow_tf32 = old_cd
        model.zero_grad(set_to_none=True)
        model.train(was_train)


def cmd_build_data(cfg: Mapping[str, Any], ledger: ComputeLedger) -> None:
    """Pre-lock builder: reads ONLY 1_train_set_6x6_samples.json & audits BEFORE publish."""
    def _work():
        data_dir = ROOT / cfg["paths"]["data_dir"]
        manifest = build_explore_v3_dataset(
            ROOT / cfg["paths"]["ppnl_single_goal_dir"], data_dir, seed=int(cfg["seed"]),
            dev_groups=int(cfg["data"]["dev_groups"]),
            sealed_reserve_groups=int(cfg["data"]["sealed_reserve_groups"]),
            upstream_executor_path=ROOT / cfg["paths"]["upstream_executor"],
            project_root=ROOT,
        )
        parity = manifest["upstream_parity"]
        out = {"d4_groups": manifest["d4_group_counts"], "rows": manifest["row_counts"], "parity": parity}
        print(json.dumps(out, indent=2))
        return manifest, parity

    _run_logged(ledger, "build_data_v3", "phase1", "cat1_build_data", torch.device("cpu"), _work)


def cmd_pilot(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    """Cat 2: Verify requested Planner & Verifier exact GA (<1e-4), len <=256, & VRAM <7.2GB."""
    dev = _device()

    def _work():
        seed_everything(int(cfg["seed"]))
        p_exp, v_exp = cfg["planner_exps"][args.planner_exp], cfg["verifier_exps"][args.verifier_exp]
        p_mid, p_rev, _, _ = _resolve_model_and_lrs(cfg, p_exp)
        v_mid, v_rev, _, _ = _resolve_model_and_lrs(cfg, v_exp)
        p_tok = AutoTokenizer.from_pretrained(p_mid, local_files_only=True, revision=p_rev)
        v_tok = AutoTokenizer.from_pretrained(v_mid, local_files_only=True, revision=v_rev)
        data_dir = ROOT / cfg["paths"]["data_dir"]
        tr = load_split(data_dir, "train", mode="explore", project_root=ROOT)
        dv = load_split(data_dir, "dev", mode="explore", project_root=ROOT)
        p_rm = p_exp.get("repr_mode", "beta")
        p_2d = bool(p_exp.get("use_2d_pos", True))
        p_aff = bool(p_exp.get("use_affordance", False))
        p_set_lam = float(p_exp.get("set_loss_lambda", 0.0))
        p_aff_lam = float(p_exp.get("affordance_lambda", 0.0))
        all_p = prepare_planner_examples(
            tr + dv, p_tok, repr_mode=p_rm, use_rem=bool(p_exp.get("use_rem", True))
        )
        all_v = prepare_verifier_examples(tr + dv, v_tok)
        max_p, max_v = max(len(x["input_ids"]) for x in all_p), max(len(x["input_ids"]) for x in all_v)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        pl = SpatialPlanner(p_mid, use_2d_pos=p_2d, use_affordance=p_aff, revision=p_rev).to(dev)
        g_rows = [r for r in tr if r["task_type"] == "generate"][:5]
        p_sub = prepare_planner_examples(
            g_rows, p_tok, repr_mode=p_rm, use_set_loss=(p_set_lam > 0.0), use_affordance=p_aff,
            use_rem=bool(p_exp.get("use_rem", True)),
        )
        fs, cs = get_action_token_tables(p_tok)
        f_tids = [fs[a][0] for a in ("up", "down", "left", "right")]
        c_tids = [cs[a][0] for a in ("up", "down", "left", "right")]
        pad_p = int(p_tok.pad_token_id)
        p_ch = [collate_planner_batch(p_sub[:2], pad_p, dev), collate_planner_batch(p_sub[2:], pad_p, dev)]
        p_err = _check_ga_parity(
            pl, collate_planner_batch(p_sub, pad_p, dev), p_ch,
            lambda m, b, d: m.compute_loss(
                b["input_ids"], b["attention_mask"], b["labels"], canvas_pos=b["canvas_pos"],
                opt_action_mask=b["opt_action_mask"], first_action_tids=f_tids, cont_action_tids=c_tids,
                set_loss_lambda=p_set_lam, affordance_labels=b["affordance_labels"],
                affordance_lambda=p_aff_lam, chunk_denoms=d,
            )[0],
            compute_planner_chunk_denominators(p_ch),
        )
        del pl

        v_arch = v_exp.get("arch", "grounded_survival")
        ver = GroundedSurvivalVerifier(
            v_mid, arch=v_arch, gru_dim=int(v_exp.get("gru_dim", 192)),
            use_2d_pos=bool(v_exp.get("use_2d_pos", True)), revision=v_rev,
        ).to(dev)
        v_raw = build_twin_aware_batches(all_v[:15], 8, random.Random(42))
        pad_v = int(v_tok.pad_token_id)
        v_ch = [collate_verifier_batch(b, pad_v, dev) for b in v_raw]
        v_full = collate_verifier_batch([x for b in v_raw for x in b], pad_v, dev)
        v_err = _check_ga_parity(
            ver, v_full, v_ch,
            lambda m, b, d: m.compute_loss(
                b, cell_lambda=float(v_exp.get("cell_lambda", 0.5)),
                end_lambda=float(v_exp.get("end_lambda", 0.2)),
                twin_lambda=float(v_exp.get("twin_lambda", 0.5)), chunk_denoms=d,
            )[0],
            compute_verifier_chunk_denominators(v_ch),
        )
        del ver
        p_lim = ALPHA_UNARY_MAX_LEN if p_rm == "alpha_unary" else DEFAULT_MAX_LEN
        va, vr = _cuda_vram_gb(dev)
        rep = {
            "planner_exp": args.planner_exp, "planner_model": p_mid, "planner_rev": p_rev,
            "planner_repr": p_rm, "planner_2d_pos": p_2d, "planner_affordance": p_aff,
            "verifier_exp": args.verifier_exp, "verifier_model": v_mid, "verifier_rev": v_rev,
            "verifier_arch": v_arch, "max_planner_len": max_p, "max_verifier_len": max_v,
            "planner_len_limit": p_lim, "verifier_len_limit": DEFAULT_MAX_LEN,
            "planner_ga_rel_err": p_err, "verifier_ga_rel_err": v_err,
            "vram_alloc_gb": va, "vram_res_gb": vr,
            "pass": (max_p <= p_lim and max_v <= DEFAULT_MAX_LEN and p_err < 1e-4 and v_err < 1e-4 and vr < 7.2),
        }
        print(json.dumps(rep, indent=2))
        if not rep["pass"]:
            raise ContractError(f"Cat 2 Pilot failed: {rep}")
        return rep, rep

    _run_logged(ledger, f"pilot_{args.planner_exp}", "phase1", "cat2_pilot", dev, _work)


def _train_component(kind: str, cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()
    exp = dict(cfg["planner_exps" if kind == "planner" else "verifier_exps"][args.exp])
    run_id = args.run_id or f"{kind}_{args.exp}"

    def _work():
        excl = _validate_oof_fold(args.oof_exclude_fold)
        seed_everything(int(cfg["seed"]))  # P0-05: seed strictly BEFORE model initialization.
        mid, rev, b_lr, h_lr = _resolve_model_and_lrs(cfg, exp)
        exp["resolved_model_id"] = mid
        data_dir = ROOT / cfg["paths"]["data_dir"]
        tr = load_split(data_dir, "train", mode="explore", project_root=ROOT)
        dv = load_split(data_dir, "dev", mode="explore", project_root=ROOT)
        if kind == "planner":
            subset = [
                r for r in tr
                if (r["task_type"] == "generate" or (exp.get("use_r", True) and r["task_type"] == "repair"))
                and (excl is None or r["oof_fold"] != excl)
            ]
        else:
            subset = [
                r for r in tr
                if r["task_type"] == "verify"
                and (exp.get("allow_swap_aug", False) or not r.get("is_swap_aug", False))
                and (excl is None or r["oof_fold"] != excl)
            ]
        budget = audit_and_register_training_run(
            run_id, subset, budget_manifest_path=data_dir / "train_budget_manifest.json",
            registry_path=ROOT / cfg["paths"]["runs_dir"] / "training_union_registry.jsonl",
            require_parity=True, project_root=ROOT,
        )
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, revision=rev)
        pad_id = int(tok.pad_token_id)

        if kind == "planner":
            model: torch.nn.Module = SpatialPlanner(
                mid, use_2d_pos=bool(exp.get("use_2d_pos", True)),
                use_affordance=bool(exp.get("use_affordance", False)), revision=rev,
            )
            items = prepare_planner_examples(
                subset, tok, repr_mode=exp.get("repr_mode", "beta"),
                use_set_loss=float(exp.get("set_loss_lambda", 0.0)) > 0.0,
                use_affordance=bool(exp.get("use_affordance", False)), use_rem=bool(exp.get("use_rem", True)),
            )
            fs, cs = get_action_token_tables(tok)
            ft = [fs[a][0] for a in ("up", "down", "left", "right")]
            ct = [cs[a][0] for a in ("up", "down", "left", "right")]
            bs, rm = int(exp.get("micro_bs", 4)), exp.get("repr_mode", "beta")

            def _batches(ep: int) -> List[Dict[str, Any]]:
                sh = list(items)
                random.Random(int(cfg["seed"]) + ep).shuffle(sh)
                return [collate_planner_batch(sh[i : i + bs], pad_id, dev) for i in range(0, len(sh), bs)]

            def _loss(b, den):
                return model.compute_loss(
                    b["input_ids"], b["attention_mask"], b["labels"], canvas_pos=b["canvas_pos"],
                    opt_action_mask=b["opt_action_mask"], first_action_tids=ft, cont_action_tids=ct,
                    set_loss_lambda=float(exp.get("set_loss_lambda", 0.0)),
                    affordance_labels=b["affordance_labels"],
                    affordance_lambda=float(exp.get("affordance_lambda", 0.0)), chunk_denoms=den,
                )

            def _pilot(ctx: Dict[str, Any]) -> Dict[str, Any]:
                probes = [r for r in dv if r["task_type"] == "generate"][:8]
                tp = time.perf_counter()
                for r in probes:
                    _decode_greedy(model, tok, TaskView.from_dict(r["task"]), rm, dev, (1, 1))
                ctx["eval_ms_per_ex"] = round((time.perf_counter() - tp) * 1000.0 / max(1, len(probes)), 3)
                ctx["max_input_len"] = max(len(x["input_ids"]) for x in items)
                return ctx

            den_fn, def_ga = compute_planner_chunk_denominators, 4
        else:
            model = GroundedSurvivalVerifier(
                mid, arch=exp.get("arch", "grounded_survival"), gru_dim=int(exp.get("gru_dim", 192)),
                use_2d_pos=bool(exp.get("use_2d_pos", True)), revision=rev,
            )
            items = prepare_verifier_examples(subset, tok)
            bs = int(exp.get("micro_bs", 8))

            def _batches(ep: int) -> List[Dict[str, Any]]:
                rng = random.Random(int(cfg["seed"]) + ep)
                return [collate_verifier_batch(b, pad_id, dev) for b in build_twin_aware_batches(items, bs, rng)]

            def _loss(b, den):
                return model.compute_loss(
                    b, cell_lambda=float(exp.get("cell_lambda", 0.5)),
                    end_lambda=float(exp.get("end_lambda", 0.2)),
                    twin_lambda=float(exp.get("twin_lambda", 0.5)),
                    twin_margin=float(exp.get("twin_margin", 1.0)), chunk_denoms=den,
                )

            def _pilot(ctx: Dict[str, Any]) -> Dict[str, Any]:
                probes = [r for r in dv if r["task_type"] == "verify"][:16]
                tp = time.perf_counter()
                for r in probes:
                    score_plan_with_verifier(model, tok, TaskView.from_dict(r["task"]), r["candidate_actions"], dev)
                ctx["eval_ms_per_ex"] = round((time.perf_counter() - tp) * 1000.0 / max(1, len(probes)), 3)
                ctx["max_input_len"] = max(len(x["input_ids"]) for x in items)
                return ctx

            den_fn, def_ga = compute_verifier_chunk_denominators, 2

        init_sha = compute_head_init_sha256(model)
        stats = run_training_loop(
            model, _batches, _loss, chunk_denoms_fn=den_fn, epochs=float(exp.get("epochs", 3.0)),
            grad_accum=int(exp.get("grad_accum", def_ga)), backbone_lr=b_lr, head_lr=h_lr,
            seed=int(cfg["seed"]), pilot_at_update=args.pilot_at_update,
            pilot_hook=_pilot if args.pilot_at_update is not None else None, device=dev,
        )
        prov = {
            "git_commit": _git_head(), "git_dirty": _git_dirty(),
            "code_manifest_sha256": _code_manifest_sha256(),
            "pinned_revision": rev, "init_weight_sha256": init_sha,
            "oof_exclude_fold": excl, "train_d4_hashes": sorted({r["canonical_env_hash"] for r in subset}),
            "dataset_manifest_sha256": budget["dataset_manifest_sha256"], "n_train": len(subset),
        }
        run_dir = assert_v3_output_path(ROOT / cfg["paths"]["runs_dir"] / run_id, project_root=ROOT)
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "exp": exp, "provenance": prov}, run_dir / "checkpoint.pt")
        summary = {
            "run_id": run_id, "phase": args.phase, "exp": exp,
            "provenance": prov, "budget_audit": budget, "train_stats": stats,
        }
        _save_run(run_dir, summary)
        print(json.dumps(summary, indent=2))
        meta = {"model_id": mid, "vram_alloc_gb": stats["vram_alloc_gb"], "vram_res_gb": stats["vram_res_gb"]}
        return summary, meta

    _run_logged(ledger, run_id, args.phase, exp.get("stage", "phase1"), dev, _work)


def _stratified_sample_rows(rows: Sequence[Mapping[str, Any]], max_n: int, seed: int) -> List[Dict[str, Any]]:
    by_b: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        lb = "le5" if r["shortest_length"] <= 5 else ("6" if r["shortest_length"] == 6 else "ge7")
        by_b[(str(r["rf_stratum"]), lb)].append(dict(r))
    rng, keys = random.Random(seed), sorted(by_b.keys())
    for k in keys:
        rng.shuffle(by_b[k])
    out, idx = [], 0
    while len(out) < min(max_n, len(rows)):
        prog = False
        for k in keys:
            if idx < len(by_b[k]) and len(out) < max_n:
                out.append(by_b[k][idx])
                prog = True
        if not prog:
            break
        idx += 1
    return out


def _load_oof_verified(
    kind: str, ck_dir: Path, fold_idx: int, eval_rows: Sequence[Mapping[str, Any]], dev: torch.device
):
    m, tok, ck = _load_ckpt_model(kind, ck_dir, dev)
    prov = ck["provenance"]
    if prov.get("oof_exclude_fold") != fold_idx:
        raise ContractError(
            f"OOF fold mismatch on {ck_dir}: excluded {prov.get('oof_exclude_fold')}, need {fold_idx}."
        )
    if {r["canonical_env_hash"] for r in eval_rows} & set(prov["train_d4_hashes"]):
        raise ContractError(f"D4 leakage detected in OOF fold {fold_idx} for {ck_dir}!")
    return m, tok, ck["exp"]


def cmd_oof_collect(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()

    def _work():
        if int(args.max_per_fold) <= 0:
            raise ContractError(f"max_per_fold must be > 0, got {args.max_per_fold}")
        out_p = _safe_oof_path(ROOT / cfg["paths"]["runs_dir"], args.out_name)
        tr_all = load_split(ROOT / cfg["paths"]["data_dir"], "train", mode="explore", project_root=ROOT)
        tr = [r for r in tr_all if r["task_type"] == "generate"]
        out_rows: List[Dict[str, Any]] = []
        for f_i, cdir in ((0, Path(args.fold0_planner_dir)), (1, Path(args.fold1_planner_dir))):
            held = _stratified_sample_rows(
                [x for x in tr if x["oof_fold"] == f_i], int(args.max_per_fold), int(cfg["seed"]) + f_i
            )
            pl, tok, exp = _load_oof_verified("planner", cdir, f_i, held, dev)
            rm = exp.get("repr_mode", "beta")
            for r in held:
                tv = TaskView.from_dict(r["task"])
                acts, _ = _decode_greedy(pl, tok, tv, rm, dev, (1, 1))
                derived = {
                    **r, "task_type": "verify", "candidate_actions": acts,
                    "exec_result": execute(tv, acts).to_dict(), "source": "oof_real_rollout",
                    "source_fingerprint": r.get("record_fingerprint"),
                }
                derived["record_fingerprint"] = compute_record_fingerprint(derived)
                out_rows.append(derived)
        write_jsonl(out_p, out_rows, project_root=ROOT)
        print(json.dumps({"oof_rows": len(out_rows), "out_path": str(out_p)}, indent=2))
        return out_rows, {"n": len(out_rows)}

    _run_logged(ledger, "oof_collect", "phase1", "e4_oof_collect", dev, _work)


def cmd_oof_eval_verifier(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()

    def _work():
        oof_p_in = _safe_oof_path(ROOT / cfg["paths"]["runs_dir"], args.oof_file)
        oof_rows = read_jsonl(oof_p_in)
        if not oof_rows or any(r.get("source") != "oof_real_rollout" for r in oof_rows):
            raise ContractError(f"OOF file {oof_p_in} must contain valid oof_real_rollout records.")
        tr_all = load_split(ROOT / cfg["paths"]["data_dir"], "train", mode="explore", project_root=ROOT)
        tr_v = [r for r in tr_all if r["task_type"] == "verify" and r.get("twin_pair_id")]
        oof_p, tw_p = [], []
        for f_i, cdir in ((0, Path(args.fold0_verifier_dir)), (1, Path(args.fold1_verifier_dir))):
            s_oof = [r for r in oof_rows if r["oof_fold"] == f_i]
            s_tw = [r for r in tr_v if r["oof_fold"] == f_i]
            ver, tok, _ = _load_oof_verified("verifier", cdir, f_i, s_oof + s_tw, dev)
            for sub, dst, arm_tag in ((s_oof, oof_p, "verify_oof"), (s_tw, tw_p, "verify_twins")):
                for r in sub:
                    rec = _verify_record(ver, tok, r, dev, reciprocal=bool(args.reciprocal_verify))
                    rec["arm"] = arm_tag
                    dst.append(rec)
        summary = {
            "run_id": args.run_id, "oof_file": str(oof_p_in),
            "fold0_verifier_dir": str(args.fold0_verifier_dir),
            "fold1_verifier_dir": str(args.fold1_verifier_dir),
            "oof_rollout_metrics": score_verification(oof_rows, oof_p),
            "heldout_twins_metrics": score_verification(tr_v, tw_p) if tr_v else None,
        }
        _save_run(ROOT / cfg["paths"]["runs_dir"] / args.run_id, summary, preds=oof_p + tw_p)
        print(json.dumps(summary, indent=2))
        return summary, {}

    _run_logged(ledger, args.run_id, "phase1", "e4_oof_eval", dev, _work)


def cmd_oof_eval_2err(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()

    def _work():
        per_reason = int(getattr(args, "per_reason", 8))
        if per_reason <= 0:
            raise ContractError(f"per_reason must be > 0, got {per_reason}")
        tr_all = load_split(ROOT / cfg["paths"]["data_dir"], "train", mode="explore", project_root=ROOT)
        tr_g = [r for r in tr_all if r["task_type"] == "generate"]
        gold, preds, rng = [], [], random.Random(int(cfg["seed"]) + 99)
        for f_i, cdir in ((0, Path(args.fold0_planner_dir)), (1, Path(args.fold1_planner_dir))):
            held = _stratified_sample_rows([x for x in tr_g if x["oof_fold"] == f_i], 80, int(cfg["seed"]) + 50 + f_i)
            pl, tok, exp = _load_oof_verified("planner", cdir, f_i, held, dev)
            for reason in ("collision", "goal_not_reached", "out_of_bounds", "illegal_action"):
                got = 0
                for idx, r in enumerate(held):
                    if got >= per_reason:
                        break
                    tv = TaskView.from_dict(r["task"])
                    prop = propose_double_error(tv, r["reference_actions"], reason, rng, idx)
                    if prop is None:
                        continue
                    cand, res, ops = prop
                    verify_perturbation_replay(tv, r["reference_actions"], cand, ops)
                    sid = f"oof2_f{f_i}_{reason}_{got:02d}"
                    g_rec = {
                        **r, "sample_id": sid, "task_type": "repair",
                        "candidate_actions": cand, "exec_result": res.to_dict(), "edits": ops,
                        "source_fingerprint": r.get("record_fingerprint"),
                    }
                    g_rec["record_fingerprint"] = compute_record_fingerprint(g_rec)
                    gold.append(g_rec)
                    out = run_arm_e_one(
                        pl, tok, tv, cand, dev, repr_mode=exp.get("repr_mode", "beta"),
                        max_rounds=int(args.k_rounds), use_r_prompt=bool(exp.get("use_r", True)),
                        use_rem=bool(args.use_rem), use_reciprocal=bool(args.reciprocal_plan),
                    )
                    preds.append({"sample_id": sid, "arm": "ctrl_repair_oof2", **out})
                    got += 1
                if got != per_reason:
                    raise ContractError(
                        f"OOF 2-err quota shortfall in fold {f_i} ({reason}): got {got}, required {per_reason}."
                    )
        run_dir = ROOT / cfg["paths"]["runs_dir"] / args.run_id
        summary = {
            "run_id": args.run_id, "per_reason": per_reason,
            "fold0_planner_dir": str(args.fold0_planner_dir),
            "fold1_planner_dir": str(args.fold1_planner_dir),
            "oof_2err_ctrl_repair": score_plan_predictions(gold, preds),
        }
        _save_run(run_dir, summary, preds=preds)
        write_jsonl(run_dir / "oof_2err_gold.jsonl", gold, project_root=ROOT)
        print(json.dumps(summary, indent=2))
        return summary, {}

    _run_logged(ledger, args.run_id, "phase1", "e5_oof_2err", dev, _work)


# 统一评测流水线：按共享初始 Direct G 缓存分别执行 Arm E 与严格零执行器 Arm S，禁止两臂反馈交叉
def cmd_eval_split(
    cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger, *,
    mode: str, split: str, auth: Optional[SealedTestAuthorization] = None,
) -> Dict[str, Any]:
    dev = _device()

    def _work():
        seed_everything(int(cfg["seed"]))
        t_ov = getattr(args, "temperature", None)
        if args.calibrate_temp and split != "dev":
            raise ContractError(f"Temperature calibration forbidden on split {split!r} (dev only).")
        if args.calibrate_temp and t_ov is not None:
            raise ContractError("Specify either --calibrate-temp 1 or explicit --temperature, not both.")
        data_dir = ROOT / cfg["paths"]["data_dir"]
        rows = load_split(data_dir, split, mode=mode, auth=auth, project_root=ROOT)
        planner, p_tok, p_ck = _load_ckpt_model("planner", Path(args.planner_dir), dev)
        verifier, v_tok, v_ck = _load_ckpt_model("verifier", Path(args.verifier_dir), dev, temp_override=t_ov)
        p_exp, v_exp = p_ck["exp"], v_ck["exp"]
        sh_ov = tuple(int(x) for x in args.shift.split(",")) if args.shift else None
        g_rows = [r for r in rows if r["task_type"] == "generate"]
        v_rows = [r for r in rows if r["task_type"] == "verify"]
        r_rows = [r for r in rows if r["task_type"] == "repair"]
        cal_temp = float(torch.exp(verifier.log_temperature).detach().item())
        if args.calibrate_temp and split == "dev":
            vi = prepare_verifier_examples(v_rows, v_tok, split_mode="eval", fixed_shift=sh_ov)
            v_bs = [
                collate_verifier_batch(vi[i : i + 16], int(v_tok.pad_token_id), dev)
                for i in range(0, len(vi), 16)
            ]
            cal_temp = calibrate_verifier_temperature(verifier, v_bs)

        dir_p, e_p, s_p = [], [], []
        rm, use_r = p_exp.get("repr_mode", "beta"), bool(p_exp.get("use_r", True))
        s_proto = str(getattr(args, "search_protocol", "v3_multiscale"))
        for r in g_rows:
            task = TaskView.from_dict(r["task"])
            sh = choose_shift(r["sample_id"], task.height, task.width, split_mode="eval", fixed_shift=sh_ov)
            g_acts, g_ms = _decode_greedy(planner, p_tok, task, rm, dev, sh)
            dir_p.append({"sample_id": r["sample_id"], "arm": "direct_g", "final_actions": g_acts, "latency_ms": g_ms})
            e_out = run_arm_e_one(
                planner, p_tok, task, g_acts, dev, repr_mode=rm, max_rounds=int(args.k_rounds),
                use_r_prompt=use_r, use_rem=bool(args.use_rem), use_reciprocal=bool(args.reciprocal_plan),
                search_protocol=s_proto, direct_g_latency_ms=g_ms, fixed_shift=sh_ov,
            )
            e_p.append({"sample_id": r["sample_id"], "arm": "arm_e", **e_out})
            s_out = run_arm_s_one(
                planner, verifier, p_tok, v_tok, task, g_acts, dev, repr_mode=rm,
                max_rounds=int(args.k_rounds), use_r_prompt=use_r,
                use_reciprocal_plan=bool(args.reciprocal_plan),
                use_reciprocal_verify=bool(args.reciprocal_verify),
                skip_thresh=float(args.skip_thresh), abs_thresh=float(args.abs_thresh),
                delta_thresh=float(args.delta_thresh), soft_lambda=float(args.soft_lambda),
                search_protocol=s_proto, direct_g_latency_ms=g_ms, fixed_shift=sh_ov,
            )
            s_p.append({"sample_id": r["sample_id"], "arm": "arm_s", **s_out})

        v_p = [
            _verify_record(verifier, v_tok, r, dev, reciprocal=bool(args.reciprocal_verify), fixed_shift=sh_ov)
            for r in v_rows
        ]
        r_p = []
        for r in r_rows:
            r_out = run_arm_e_one(
                planner, p_tok, TaskView.from_dict(r["task"]), r["candidate_actions"], dev, repr_mode=rm,
                max_rounds=int(args.k_rounds), use_r_prompt=use_r, use_rem=bool(args.use_rem),
                use_reciprocal=bool(args.reciprocal_plan), search_protocol=s_proto, fixed_shift=sh_ov,
            )
            r_p.append({"sample_id": r["sample_id"], "arm": "ctrl_repair", **r_out})

        va, vr = _cuda_vram_gb(dev)
        eff_cfg = {
            "phase": args.phase, "stage": p_exp.get("stage", "eval"),
            "verifier_stage": v_exp.get("stage", "eval"), "k_rounds": int(args.k_rounds),
            "use_rem": bool(args.use_rem), "reciprocal_plan": bool(args.reciprocal_plan),
            "reciprocal_verify": bool(args.reciprocal_verify), "calibrate_temp": bool(args.calibrate_temp),
            "temperature": cal_temp, "shift": args.shift, "skip_thresh": float(args.skip_thresh),
            "abs_thresh": float(args.abs_thresh), "delta_thresh": float(args.delta_thresh),
            "soft_lambda": float(args.soft_lambda), "search_protocol": s_proto,
        }
        summary = {
            "run_id": args.run_id, "split": split, "mode": mode,
            "git_commit": _git_head(), "git_dirty": _git_dirty(),
            "code_manifest_sha256": _code_manifest_sha256(),
            "planner_model_id": p_exp["resolved_model_id"], "planner_rev": p_ck["provenance"]["pinned_revision"],
            "verifier_model_id": v_exp["resolved_model_id"], "verifier_rev": v_ck["provenance"]["pinned_revision"],
            "planner_dir": str(args.planner_dir), "verifier_dir": str(args.verifier_dir),
            "effective_config": eff_cfg,
            "vram_alloc_gb": va, "vram_res_gb": vr,
            "direct_g": score_plan_predictions(g_rows, dir_p), "arm_e": score_plan_predictions(g_rows, e_p),
            "arm_s": score_plan_predictions(g_rows, s_p), "verify": score_verification(v_rows, v_p),
            "ctrl_repair": score_plan_predictions(r_rows, r_p),
        }
        run_dir = ROOT / cfg["paths"]["runs_dir"] / args.run_id
        _save_run(run_dir, summary, preds=dir_p + e_p + s_p + v_p + r_p)
        if split == "dev":
            _write_json(
                run_dir / "calibrated_verifier.json",
                {
                    "verifier_dir": str(Path(args.verifier_dir).resolve()),
                    "temperature": cal_temp, "calibrated": bool(args.calibrate_temp), "run_id": args.run_id,
                },
            )
        brief = {
            k: summary[k].get("success_rate", summary[k].get("macro_f1"))
            for k in ("direct_g", "arm_e", "arm_s", "verify", "ctrl_repair")
        }
        print(json.dumps(brief, indent=2))
        return summary, {"split": split, "vram_alloc_gb": va, "vram_res_gb": vr}

    return _run_logged(ledger, args.run_id, args.phase, f"eval_{split}", dev, _work)


def cmd_select_primary(cfg: Mapping[str, Any], args: argparse.Namespace) -> None:
    if len(args.dev_run_dirs) < 2:
        raise ContractError("select-primary requires >=2 dev baseline run directories.")
    cands, seen = {}, set()
    for d in args.dev_run_dirs:
        s = json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
        eff = s.get("effective_config", {})
        p_st, v_st = eff.get("stage"), eff.get("verifier_stage", "e1_baselines")
        if s.get("split") != "dev" or s.get("mode") != "explore" or p_st != "e1_baselines" or v_st != "e1_baselines":
            raise ContractError(f"Run {d} is not a valid explore-mode e1_baselines dev evaluation.")
        mid = str(s["planner_model_id"])
        v_mid = str(s.get("verifier_model_id", mid))
        if v_mid != mid:
            raise ContractError(f"Mixed baseline planner ({mid}) != verifier ({v_mid}) in {d}.")
        if mid in seen:
            raise ContractError(f"Duplicate baseline model_id {mid!r} in select-primary.")
        seen.add(mid)
        cands[Path(d).name] = {
            "model_id": mid, "sr_g": s["direct_g"]["success_rate"],
            "f1_v": s["verify"]["macro_f1"], "sr_ctrl_e": s["ctrl_repair"]["success_rate"],
        }
    res = select_primary_model(cands)
    res["pinned_revision"] = cfg["pinned_revisions"][res["primary_model_id"]]
    res["selection_sha256"] = sha256_canon(res["ranking"])
    _write_json(ROOT / cfg["paths"]["primary_selection"], res)
    print(json.dumps(res, indent=2))


def _strict_int(val: Any, name: str, *, lo: int, hi: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ContractError(f"Freeze parameter {name!r} must be int, got {val!r}")
    if val < lo or (hi is not None and val > hi):
        raise ContractError(f"Freeze parameter {name!r}={val} out of bounds [{lo}, {hi}]")
    return val


def _strict_float(val: Any, name: str, *, lo: float, hi: Optional[float] = None, gt: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ContractError(f"Freeze parameter {name!r} must be numeric, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or (f <= lo if gt else f < lo) or (hi is not None and f > hi):
        raise ContractError(f"Freeze parameter {name!r}={f} invalid.")
    return f


# 建锁前冻结矩阵严格预检：全部参数解析、代码哈希、权重 SHA-256/角色校验及消融差分检查均在建锁前完成
def _parse_and_validate_freeze_manifest(
    cfg: Mapping[str, Any], fm: Mapping[str, Any], *, require_clean_git: bool = False
) -> Tuple[List[Tuple[str, argparse.Namespace]], str, str]:
    """Eagerly validate & parse entire freeze manifest BEFORE acquiring sealed lock."""
    if require_clean_git and _git_dirty():
        raise ContractError("Production git tree is dirty; commit cleanly before sealed test-once.")
    cur_code_sha = _code_manifest_sha256()
    if fm.get("code_manifest_sha256") != cur_code_sha:
        raise ContractError(
            f"Freeze manifest code_manifest_sha256 mismatch: {fm.get('code_manifest_sha256')} != {cur_code_sha}"
        )
    sel_p = ROOT / cfg["paths"]["primary_selection"]
    if not sel_p.is_file():
        raise ContractError(f"Missing primary_selection.json: {sel_p}")
    sel = json.loads(sel_p.read_text(encoding="utf-8"))
    if fm.get("primary_selection_sha256") != sel["selection_sha256"]:
        raise ContractError("Freeze manifest primary_selection_sha256 mismatch.")
    systems = fm.get("systems")
    if not isinstance(systems, list) or sum(1 for s in systems if s.get("role") == "baseline") < 2:
        raise ContractError("Freeze manifest requires >=2 matched baselines + primary_full + primary_ablation.")
    roles = {s.get("role") for s in systems}
    if not {"baseline", "primary_full", "primary_ablation"}.issubset(roles):
        raise ContractError("Freeze manifest missing baseline / primary_full / primary_ablation roles.")

    dm_p = ROOT / cfg["paths"]["data_dir"] / "dataset_manifest.json"
    expected_ds_sha = (
        json.loads(dm_p.read_text(encoding="utf-8")).get("train_fingerprints_sha256")
        if dm_p.is_file()
        else None
    )

    seen_tags, seen_runs = set(), set()
    base_models, all_dsets = set(), set()
    role_meta: Dict[str, Dict[str, Any]] = {}
    pf_tag = pa_tag = ""
    exec_plan: List[Tuple[str, argparse.Namespace]] = []

    req_keys = (
        "tag", "role", "planner_dir", "verifier_dir",
        "planner_ckpt_sha256", "verifier_ckpt_sha256",
        "splits", "temperature", "calibration_file",
    )
    for s in systems:
        if not isinstance(s, Mapping):
            raise ContractError("Freeze manifest system entry must be a JSON object.")
        for req in req_keys:
            if req not in s:
                raise ContractError(f"System entry missing {req!r}")
        tag, role = str(s["tag"]), str(s["role"])
        if not tag or tag in seen_tags or role not in ("baseline", "primary_full", "primary_ablation"):
            raise ContractError(f"Invalid or duplicate tag/role in freeze manifest: {tag!r}/{role!r}")
        seen_tags.add(tag)

        temp = _strict_float(s["temperature"], "temperature", lo=1.0)
        k_rnd = _strict_int(s.get("k_rounds", 2), "k_rounds", lo=1, hi=5)
        u_rem = _strict_int(s.get("use_rem", 1), "use_rem", lo=0, hi=1)
        r_pln = _strict_int(s.get("reciprocal_plan", 1), "reciprocal_plan", lo=0, hi=1)
        r_ver = _strict_int(s.get("reciprocal_verify", 1), "reciprocal_verify", lo=0, hi=1)
        sk_t = _strict_float(s.get("skip_thresh", 0.85), "skip_thresh", lo=0.0, hi=1.0)
        ab_t = _strict_float(s.get("abs_thresh", 0.55), "abs_thresh", lo=0.0, hi=1.0)
        dl_t = _strict_float(s.get("delta_thresh", 0.15), "delta_thresh", lo=0.0, hi=1.0)
        sf_l = _strict_float(s.get("soft_lambda", 2.0), "soft_lambda", lo=0.0)
        s_proto = str(s.get("search_protocol", "v3_multiscale"))
        if s_proto not in VALID_SEARCH_PROTOCOLS:
            raise ContractError(f"Invalid search_protocol {s_proto!r} for freeze system {tag}")

        splits = s["splits"]
        if (
            not isinstance(splits, list) or not splits
            or len(set(splits)) != len(splits) or not set(splits).issubset(SEALED_SPLITS)
        ):
            raise ContractError(f"Invalid or duplicate splits {splits} for freeze system {tag}")
        if "test_id" not in splits or (role == "primary_full" and "test_ood" not in splits):
            raise ContractError(f"System {tag} ({role}) missing required test_id/test_ood split.")

        p_dir, v_dir = Path(s["planner_dir"]).resolve(), Path(s["verifier_dir"]).resolve()
        p_ck_p, v_ck_p = p_dir / "checkpoint.pt", v_dir / "checkpoint.pt"
        if not p_ck_p.is_file() or not v_ck_p.is_file():
            raise ContractError(f"Missing checkpoint in freeze manifest system {tag}")
        if file_sha256(p_ck_p) != s["planner_ckpt_sha256"]:
            raise ContractError(f"Planner checkpoint SHA-256 mismatch on {tag}")
        if file_sha256(v_ck_p) != s["verifier_ckpt_sha256"]:
            raise ContractError(f"Verifier checkpoint SHA-256 mismatch on {tag}")
        p_ck = torch.load(p_ck_p, map_location="cpu", weights_only=False)
        v_ck = torch.load(v_ck_p, map_location="cpu", weights_only=False)
        p_exp_ck, v_exp_ck = p_ck.get("exp", {}), v_ck.get("exp", {})
        if "repr_mode" not in p_exp_ck or "arch" in p_exp_ck:
            raise ContractError(f"System {tag} planner_dir does not contain a Planner checkpoint.")
        if "arch" not in v_exp_ck or "repr_mode" in v_exp_ck:
            raise ContractError(f"System {tag} verifier_dir does not contain a Verifier checkpoint.")
        p_sd, v_sd = p_ck.get("state_dict"), v_ck.get("state_dict")
        if isinstance(p_sd, Mapping) and (
            not any(str(k).startswith("base.") for k in p_sd) or "log_temperature" in p_sd
        ):
            raise ContractError(f"System {tag} planner state_dict incompatible with SpatialPlanner.")
        if isinstance(v_sd, Mapping) and (
            "log_temperature" not in v_sd or any(str(k).startswith("base.") for k in v_sd)
        ):
            raise ContractError(f"System {tag} verifier state_dict incompatible with GroundedSurvivalVerifier.")
        p_mid, v_mid = str(p_exp_ck["resolved_model_id"]), str(v_exp_ck["resolved_model_id"])
        p_ds = p_ck["provenance"].get("dataset_manifest_sha256")
        v_ds = v_ck["provenance"].get("dataset_manifest_sha256")
        all_dsets.update((p_ds, v_ds))
        if expected_ds_sha is not None and (p_ds != expected_ds_sha or v_ds != expected_ds_sha):
            raise ContractError(f"System {tag} dataset_manifest_sha256 does not match frozen dataset.")

        cal_p = Path(s["calibration_file"])
        if not cal_p.is_file():
            raise ContractError(f"Missing calibration_file {cal_p} for freeze system {tag}")
        cal = json.loads(cal_p.read_text(encoding="utf-8"))
        cal_t = float(cal.get("temperature", -1.0))
        if (
            cal.get("calibrated") is not True
            or cal_t < 1.0
            or Path(cal.get("verifier_dir", "")).resolve() != v_dir
            or abs(cal_t - temp) > 1e-6
        ):
            raise ContractError(f"Calibration provenance mismatch on {tag}: {cal_p}")

        if role == "baseline":
            if p_ck["exp"].get("stage") != "e1_baselines" or v_ck["exp"].get("stage") != "e1_baselines":
                raise ContractError(f"Baseline {tag} checkpoints must come from e1_baselines.")
            if p_mid != v_mid:
                raise ContractError(f"Baseline {tag} mixes planner {p_mid} with verifier {v_mid}.")
            base_models.add(p_mid)
        else:
            if p_mid != sel["primary_model_id"] or v_mid != sel["primary_model_id"]:
                raise ContractError(f"{role} {tag} must bind primary_model_id {sel['primary_model_id']}.")
            dec_sig = (k_rnd, u_rem, r_pln, r_ver, sk_t, ab_t, dl_t, sf_l, s_proto)
            role_meta[role] = {
                "p_dir": str(p_dir), "v_dir": str(v_dir), "dec_sig": dec_sig,
                "v_exp": v_ck["exp"], "v_prov": v_ck["provenance"],
            }
            if role == "primary_full":
                pf_tag = tag
            else:
                pa_tag = tag

        for sp in splits:
            rid = f"sealed_{tag}_{sp}"
            if rid in seen_runs:
                raise ContractError(f"Duplicate sealed run_id {rid}")
            seen_runs.add(rid)
            ns = argparse.Namespace(
                planner_dir=str(p_dir), verifier_dir=str(v_dir), run_id=rid, phase="phase2",
                k_rounds=k_rnd, use_rem=u_rem, reciprocal_plan=r_pln, reciprocal_verify=r_ver,
                calibrate_temp=0, temperature=temp, shift=None,
                skip_thresh=sk_t, abs_thresh=ab_t, delta_thresh=dl_t, soft_lambda=sf_l,
                search_protocol=s_proto,
            )
            exec_plan.append((sp, ns))

    if len(base_models) < 2 or len(all_dsets) != 1:
        raise ContractError(f"Freeze manifest needs >=2 matched baselines on 1 dataset: {base_models}/{all_dsets}")
    pf_m, pa_m = role_meta["primary_full"], role_meta["primary_ablation"]
    if pf_m["p_dir"] != pa_m["p_dir"] or pf_m["v_dir"] == pa_m["v_dir"] or pf_m["dec_sig"] != pa_m["dec_sig"]:
        raise ContractError("Single-factor ablation contract violated: planner/decoding must match & verifier differ.")
    pf_ve, pa_ve = pf_m["v_exp"], pa_m["v_exp"]
    for k in ("arch", "gru_dim", "use_2d_pos", "allow_swap_aug", "end_lambda", "twin_lambda"):
        if pf_ve.get(k) != pa_ve.get(k):
            raise ContractError(f"Ablation verifier factor mismatch on {k!r}: {pf_ve.get(k)} != {pa_ve.get(k)}")
    if pf_m["v_prov"].get("n_train") != pa_m["v_prov"].get("n_train"):
        raise ContractError("Ablation verifier n_train mismatch.")
    if pf_m["v_prov"].get("train_d4_hashes") != pa_m["v_prov"].get("train_d4_hashes"):
        raise ContractError("Ablation verifier train_d4_hashes mismatch.")
    if not (float(pf_ve.get("cell_lambda", 0.0)) > 0.0 and float(pa_ve.get("cell_lambda", -1.0)) == 0.0):
        raise ContractError("Single-factor ablation requires full cell_lambda > 0 and ablation cell_lambda == 0.")
    return exec_plan, pf_tag, pa_tag


def _validate_freeze_manifest(cfg: Mapping[str, Any], fm: Mapping[str, Any]) -> None:
    _parse_and_validate_freeze_manifest(cfg, fm, require_clean_git=False)


# Gate 4 一次性封存开箱主入口：先预检再建排他锁，隔离可选集异常，依次完成 16 项评测与配对 Bootstrap
def cmd_test_once(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    if not (args.unlock_sealed_test and args.confirm_once):
        raise ContractError("test-once requires BOTH --unlock-sealed-test and --confirm-once.")
    ledger.assert_within_cap(require_headroom=(_device().type == "cuda"))
    fm = json.loads(Path(args.freeze_manifest).read_text(encoding="utf-8"))
    exec_plan, pf, pa = _parse_and_validate_freeze_manifest(cfg, fm, require_clean_git=True)
    auth = acquire_sealed_test_lock(args.freeze_manifest, fm, project_root=ROOT)
    data_dir = ROOT / cfg["paths"]["data_dir"]

    def _build_and_audit():
        s_meta = build_sealed_v3_test_splits(
            ROOT / cfg["paths"]["ppnl_single_goal_dir"], data_dir, auth, seed=int(cfg["seed"]), project_root=ROOT
        )
        sp_stat = s_meta.get("split_status")
        if not isinstance(sp_stat, dict):
            sp_stat = {sp: {"status": "ok"} for sp in ("test_id", "test_ood", "test_dense", "test_7x7")}
            s_meta["split_status"] = sp_stat
        for req_sp in sorted(REQUIRED_SEALED_SPLITS):
            if sp_stat.get(req_sp, {}).get("status") != "ok":
                raise ContractError(f"Required sealed split {req_sp} unavailable: {sp_stat.get(req_sp)}")

        up_path = ROOT / cfg["paths"]["upstream_executor"]
        req_rows = [
            r for sp in ("test_id", "test_ood")
            for r in load_split(data_dir, sp, mode="test_once", auth=auth, project_root=ROOT)
        ]
        parity_by_split: Dict[str, Any] = {
            "required_id_ood": audit_upstream_parity(collect_canonical_audit_cases(req_rows), up_path)
        }
        ok_splits = ["test_id", "test_ood"]
        for opt_sp in ("test_dense", "test_7x7"):
            if sp_stat.get(opt_sp, {}).get("status") != "ok":
                continue
            try:
                opt_rows = load_split(data_dir, opt_sp, mode="test_once", auth=auth, project_root=ROOT)
                parity_by_split[opt_sp] = audit_upstream_parity(collect_canonical_audit_cases(opt_rows), up_path)
                ok_splits.append(opt_sp)
            except Exception as exc:
                sp_stat[opt_sp] = {"status": "unavailable", "reason": str(exc)}
        s_meta["ok_splits"] = ok_splits
        s_meta["upstream_parity"] = parity_by_split
        _write_json(data_dir / "sealed_dataset_manifest.json", s_meta)
        return s_meta, parity_by_split

    s_meta = _run_logged(
        ledger, "sealed_build_and_audit", "phase2", "sealed_data_build", torch.device("cpu"), _build_and_audit
    )
    ok_set = set(s_meta.get("ok_splits", SEALED_SPLITS))
    eval_status: Dict[str, Dict[str, Any]] = {}
    for sp, ns in exec_plan:
        if sp not in ok_set:
            eval_status[ns.run_id] = {"split": sp, "status": "skipped_unavailable"}
            continue
        if sp in REQUIRED_SEALED_SPLITS:
            cmd_eval_split(cfg, ns, ledger, mode="test_once", split=sp, auth=auth)
            eval_status[ns.run_id] = {"split": sp, "status": "ok"}
        else:
            try:
                cmd_eval_split(cfg, ns, ledger, mode="test_once", split=sp, auth=auth)
                eval_status[ns.run_id] = {"split": sp, "status": "ok"}
            except Exception as exc:
                eval_status[ns.run_id] = {"split": sp, "status": "failed_optional", "error": str(exc)}
    _write_json(ROOT / cfg["paths"]["runs_dir"] / "sealed_eval_status.json", eval_status)

    def _run_bootstrap():
        id_all = load_split(data_dir, "test_id", mode="test_once", auth=auth, project_root=ROOT)
        g_id = {r["sample_id"]: r for r in id_all if r["task_type"] == "generate"}
        runs_dir = ROOT / cfg["paths"]["runs_dir"]

        def _arm_s_rows(tag: str) -> List[Dict[str, Any]]:
            by_sid: Dict[str, Dict[str, Any]] = {}
            for r in read_jsonl(runs_dir / f"sealed_{tag}_test_id" / "predictions.jsonl"):
                if r.get("arm") != "arm_s":
                    continue
                sid = str(r["sample_id"])
                if sid in by_sid:
                    raise ContractError(f"Duplicate arm_s sample_id {sid!r} in sealed_{tag}_test_id.")
                if sid not in g_id:
                    raise ContractError(f"Unknown extra arm_s sample_id {sid!r} in sealed_{tag}_test_id.")
                by_sid[sid] = r
            out = []
            for sid in sorted(g_id.keys()):
                g = g_id[sid]
                p = by_sid.get(sid)
                acts = [] if p is None else p["final_actions"]
                ok = 0.0 if p is None else float(execute(TaskView.from_dict(g["task"]), acts).valid)
                out.append({"sample_id": sid, "canonical_env_hash": g["canonical_env_hash"], "ok": ok})
            return out

        boot = cluster_paired_bootstrap(
            _arm_s_rows(pf), _arm_s_rows(pa), lambda xs: sum(x["ok"] for x in xs) / len(xs), seed=int(cfg["seed"])
        )
        _save_run(
            runs_dir / "sealed_bootstrap_primary_vs_ablation",
            {"test_id_arm_s_bootstrap": boot, "eval_status": eval_status, "ledger": ledger.summarize()},
        )
        return boot, {"n_clusters": boot["n_clusters"]}

    _run_logged(ledger, "sealed_bootstrap", "phase2", "sealed_bootstrap", torch.device("cpu"), _run_bootstrap)


def cmd_trace(cfg: Mapping[str, Any], args: argparse.Namespace) -> None:
    """Strictly read-only <10s Code Interview Q2 provenance lookup."""
    runs_dir = ROOT / cfg["paths"]["runs_dir"]
    if args.run:
        sp = runs_dir / args.run / "summary.json"
        print(sp.read_text(encoding="utf-8") if sp.is_file() else f"Run not found: {sp}")
    elif args.metric:
        hits = []
        for sp in sorted(runs_dir.glob("*/summary.json")):
            cur: Any = json.loads(sp.read_text(encoding="utf-8"))
            for part in args.metric.split("."):
                cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is not None:
                hits.append({"run_id": sp.parent.name, "metric": args.metric, "value": cur, "summary_path": str(sp)})
        print(json.dumps(hits, indent=2, ensure_ascii=False))
    elif args.sample:
        hits = [
            {"run_id": pp.parent.name, "arm": rec.get("arm"), "record": rec}
            for pp in sorted(runs_dir.glob("*/predictions.jsonl"))
            for rec in read_jsonl(pp)
            if rec.get("sample_id") == args.sample and (args.arm is None or rec.get("arm") == args.arm)
        ]
        print(json.dumps(hits, indent=2, ensure_ascii=False))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AIAA 4051 Project 6 V3 Clean-Slate Runner")
    ap.add_argument("--config", default=str(ROOT / "configs/v3.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")

    pp = sub.add_parser("pilot")
    pp.add_argument("--planner-exp", default="e1_t5_base")
    pp.add_argument("--verifier-exp", default="e1_t5_linear")

    for name in ("train-planner", "train-verifier"):
        p = sub.add_parser(name)
        p.add_argument("--exp", required=True)
        p.add_argument("--run-id", default=None)
        p.add_argument("--phase", default="phase1")
        p.add_argument("--oof-exclude-fold", type=int, default=None)
        p.add_argument("--pilot-at-update", type=int, default=None)

    po = sub.add_parser("oof-collect")
    po.add_argument("--fold0-planner-dir", required=True)
    po.add_argument("--fold1-planner-dir", required=True)
    po.add_argument("--out-name", default="oof_real_rollouts.jsonl")
    po.add_argument("--max-per-fold", type=int, default=200)

    pov = sub.add_parser("oof-eval-verifier")
    pov.add_argument("--fold0-verifier-dir", required=True)
    pov.add_argument("--fold1-verifier-dir", required=True)
    pov.add_argument("--oof-file", default="oof_real_rollouts.jsonl")
    pov.add_argument("--run-id", required=True)
    pov.add_argument("--reciprocal-verify", type=int, default=0)

    po2 = sub.add_parser("oof-eval-2err")
    po2.add_argument("--fold0-planner-dir", required=True)
    po2.add_argument("--fold1-planner-dir", required=True)
    po2.add_argument("--run-id", required=True)
    po2.add_argument("--k-rounds", type=int, default=2)
    po2.add_argument("--use-rem", type=int, default=1)
    po2.add_argument("--reciprocal-plan", type=int, default=1)
    po2.add_argument("--per-reason", type=int, default=8)

    pe = sub.add_parser("eval-dev")
    eval_flags = (
        ("--planner-dir", {"required": True}), ("--verifier-dir", {"required": True}),
        ("--run-id", {"required": True}), ("--phase", {"default": "phase1"}),
        ("--k-rounds", {"type": int, "default": 2}), ("--use-rem", {"type": int, "default": 1}),
        ("--reciprocal-plan", {"type": int, "default": 1}), ("--reciprocal-verify", {"type": int, "default": 1}),
        ("--calibrate-temp", {"type": int, "default": 1}), ("--temperature", {"type": float, "default": None}),
        ("--skip-thresh", {"type": float, "default": 0.85}), ("--abs-thresh", {"type": float, "default": 0.55}),
        ("--delta-thresh", {"type": float, "default": 0.15}), ("--soft-lambda", {"type": float, "default": 2.0}),
        ("--search-protocol", {"default": "v3_multiscale"}), ("--shift", {"default": None}),
    )
    for flag, kw in eval_flags:
        pe.add_argument(flag, **kw)

    sub.add_parser("select-primary").add_argument("--dev-run-dirs", nargs="+", required=True)
    pt = sub.add_parser("test-once")
    pt.add_argument("--freeze-manifest", required=True)
    pt.add_argument("--unlock-sealed-test", action="store_true")
    pt.add_argument("--confirm-once", action="store_true")
    ptr = sub.add_parser("trace")
    for flag in ("--metric", "--sample", "--arm", "--run"):
        ptr.add_argument(flag, default=None)
    return ap


def main() -> None:
    args = _build_parser().parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.cmd == "trace":
        cmd_trace(cfg, args)
        return
    if args.cmd == "select-primary":
        cmd_select_primary(cfg, args)
        return
    ledger = ComputeLedger(ROOT / cfg["paths"]["ledger"], project_root=ROOT)
    handlers = {
        "build-data": lambda: cmd_build_data(cfg, ledger),
        "pilot": lambda: cmd_pilot(cfg, args, ledger),
        "train-planner": lambda: _train_component("planner", cfg, args, ledger),
        "train-verifier": lambda: _train_component("verifier", cfg, args, ledger),
        "oof-collect": lambda: cmd_oof_collect(cfg, args, ledger),
        "oof-eval-verifier": lambda: cmd_oof_eval_verifier(cfg, args, ledger),
        "oof-eval-2err": lambda: cmd_oof_eval_2err(cfg, args, ledger),
        "eval-dev": lambda: cmd_eval_split(cfg, args, ledger, mode="explore", split="dev"),
        "test-once": lambda: cmd_test_once(cfg, args, ledger),
    }
    handlers[args.cmd]()


if __name__ == "__main__":
    main()
