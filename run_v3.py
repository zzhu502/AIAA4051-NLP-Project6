#!/usr/bin/env python3
# 实验总入口。根据命令和配置调用各模块，完成数据准备、模型微调、评测或成绩查询。

"""Single declarative CLI for AIAA 4051 Project 6 V3 Clean-Slate Rebuild.

Subcommands: build-data, pilot, train-planner, train-verifier, eval-dev,
select-primary, oof-collect, oof-eval-verifier, oof-eval-2err, test-once, trace.
"""

from __future__ import annotations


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
# 这个脚本把命令行参数接到各个模块。想追一题的完整流程，从 cmd_eval_split 读起。想看怎样微调，找 _train_component。
SEALED_SPLITS = frozenset({"test_id", "test_ood", "test_dense", "test_7x7"})
REQUIRED_SEALED_SPLITS = frozenset({"test_id", "test_ood"})


# 优先把模型和输入放到可用的 GPU 上，其他情况使用 CPU。
def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 把设备类型转换为算力账本使用的名称，方便按设备统计运行费用。
def _dev_type(dev: torch.device) -> str:
    return "gpu_4060ti" if dev.type == "cuda" else "cpu"


# 从 Git 读取提交号，和结果一起保存。普通解压目录没有提交历史时只记录 unknown。
def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=CODE_ROOT, text=True).strip()
    except Exception:
        return "unknown"


# 只检查会影响实验的源码和配置。无法确认 Git 状态时按有改动处理，避免误用未经核对的版本开箱。
def _git_dirty() -> bool:
    try:
        cmd = ["git", "status", "--porcelain", "--", "v3", "run_v3.py", "configs/v3.json"]
        return bool(subprocess.check_output(cmd, cwd=CODE_ROOT, text=True).strip())
    except Exception:
        return True


# 按固定顺序把文件名和原始字节送进同一个摘要。这种校验会感知注释变化，reproduce.py 另有语法树比较。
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


# OOF 表示让模型在训练时留出一折地图，再对这一折做预测。这里限制这些诊断文件只能写进专用目录。
def _safe_oof_path(runs_dir: Path, name: str) -> Path:
    """Confine OOF files strictly under runs_dir/oof/ with no traversal or protected names."""
    if not name or Path(name).name != name or "/" in name or "\\" in name or ".." in name:
        raise ContractError(f"Unsafe OOF filename rejected (path traversal forbidden): {name!r}")
    if not name.endswith(".jsonl") or name in PROTECTED_V3_FILENAMES:
        raise ContractError(f"Invalid or protected OOF filename rejected: {name!r}")
    # 展开路径后再次确认父目录，避免通过特殊路径写到其他实验的文件里。
    oof_dir = assert_v3_output_path(runs_dir / "oof", project_root=ROOT)
    target = assert_v3_output_path(oof_dir / name, project_root=ROOT)
    if target.parent != oof_dir:
        raise ContractError(f"Resolved OOF path escaped oof directory: {target}")
    return target


# 把一份配置或汇总写成便于人阅读的 JSON。先检查位置，目录缺失时一并建立。
def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    p = assert_v3_output_path(path, project_root=ROOT)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# 本项目只分两折，0 或 1 表示留出哪一折。普通训练不留出时传 None。
def _validate_oof_fold(fold: Optional[int]) -> Optional[int]:
    if fold is not None and fold not in (0, 1):
        raise ContractError(f"oof_exclude_fold must be None, 0, or 1; got {fold}")
    return fold


# 把配置里的模型名称、版本和学习率解析出来，供训练和试跑共用。
def _resolve_model_and_lrs(cfg: Mapping[str, Any], exp: Mapping[str, Any]) -> Tuple[str, str, float, float]:
    model_id = str(exp["model_id"])
    # PRIMARY 是占位符。先读开发集选型结果，才能知道本次要加载哪个预训练模型。
    if model_id == "PRIMARY":
        sel_p = ROOT / cfg["paths"]["primary_selection"]
        if not sel_p.is_file():
            raise ContractError(f"Primary model not selected yet: missing {sel_p}")
        model_id = str(json.loads(sel_p.read_text(encoding="utf-8"))["primary_model_id"])
    # 使用固定版本，便于以后找回同一套初始参数。实验专门指定的学习率优先于模型默认值。
    rev = cfg["pinned_revisions"].get(model_id)
    if not rev:
        raise ContractError(f"Unpinned model_id {model_id!r} missing from pinned_revisions.")
    dfl = cfg["backbone_defaults"][model_id]
    b_lr = float(exp.get("backbone_lr") or dfl["backbone_lr"])
    h_lr = float(exp.get("head_lr") or dfl["head_lr"])
    return model_id, str(rev), b_lr, h_lr


# 一次运行对应一个目录。summary.json 记录总体成绩或训练信息，predictions.jsonl 可以追到每道题。
def _save_run(run_dir: Path, summary: Mapping[str, Any], preds: Optional[List[Dict[str, Any]]] = None) -> None:
    d = assert_v3_output_path(run_dir, project_root=ROOT)
    _write_json(d / "summary.json", summary)
    if preds is not None:
        write_jsonl(d / "predictions.jsonl", preds, project_root=ROOT)


# 训练和推理都记录峰值显存，分别报告实际分配量和框架预留量，单位按 1024 的三次方换算。
def _cuda_vram_gb(dev: torch.device) -> Tuple[float, float]:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0
    gb = float(1024**3)
    return (
        round(torch.cuda.max_memory_allocated(dev) / gb, 4),
        round(torch.cuda.max_memory_reserved(dev) / gb, 4),
    )


# 给需要计费的操作套上同一层计时和记录逻辑。fn 负责真正的工作，并返回结果和资源使用信息。
def _run_logged(
    ledger: ComputeLedger, run_id: str, phase: str, stage: str, dev: torch.device,
    fn: Callable[[], Tuple[Any, Dict[str, Any]]],
) -> Any:
    """Unified wrapper: pre-run cap guard, full wall timing, peak VRAM, & failure settlement."""
    ledger.assert_within_cap(require_headroom=(dev.type == "cuda"))
    # 重置本次统计的峰值，防止把上一次运行的显存峰值记到这一次。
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
        # 即使中途抛出异常，已经消耗的时间也要登记。优先使用任务返回的显存数据，缺少时读取现场值。
        wall = time.perf_counter() - t0
        va_live, vr_live = _cuda_vram_gb(dev)
        va = float(meta.get("vram_alloc_gb", 0.0)) or va_live
        vr = float(meta.get("vram_res_gb", 0.0)) or vr_live
        ledger.log(
            run_id=run_id, phase=phase, stage=stage, device_type=_dev_type(dev), wall_sec=wall,
            gpu_hours=(wall / 3600.0 if dev.type == "cuda" else 0.0),
            vram_alloc_gb=va, vram_res_gb=vr, status=status, meta=meta,
        )


# 恢复训练完成的模型。checkpoint.pt 里有训练后的参数、结构配置和来源信息，三者合起来才能重建当时的模型。
def _load_ckpt_model(kind: str, ckpt_dir: Path, dev: torch.device, *, temp_override: Optional[float] = None):
    ck = torch.load(ckpt_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    exp, prov = ck["exp"], ck["provenance"]
    mid, rev = exp["resolved_model_id"], prov["pinned_revision"]
    # 先加载对应版本的分词器，再按角色搭建规划器或验证器的网络结构。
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
    # 将微调后的参数放回同名网络层。验证器还可以使用开发集校准好的温度。
    m.load_state_dict(ck["state_dict"])
    if kind == "verifier" and temp_override is not None:
        with torch.no_grad():
            m.log_temperature.fill_(float(math.log(temp_override)))
    return m.to(dev).eval(), tok, ck


# Direct G 是后续两种修复方法共同的起点。这里只给规划器地图和目标，记录第一次生成的路线与时间。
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
    # 复用动作语法限制，此时还没有任何失败反馈。返回第一条生成结果供两条分支共用。
    cands = generate_cpat_candidates(planner, tok, ids, mask, cpos)
    return (cands[0][0] if cands else []), (time.perf_counter() - t0) * 1000.0


# 单独考验证器时，候选路线由数据集给出。记录预测的有效性、首错和置信度，真值留到评分时使用。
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


# 梯度累积核对：同一批样本一次算完，以及拆成几小批再累加，两种做法应该给出接近的参数梯度。
def _check_ga_parity(
    model: torch.nn.Module, full_b: Dict[str, Any], chunks: Sequence[Dict[str, Any]],
    loss_fn: Callable[[torch.nn.Module, Dict[str, Any], Optional[Dict[str, int]]], torch.Tensor],
    denoms: Dict[str, int],
) -> float:
    """Zero-deepcopy exact-FP32 GA parity check (MATH SDPA on CUDA; 3x lower VRAM)."""
    # 暂存训练模式和数值计算设置，检查期间减少随机性，结束后恢复原有状态。
    was_train = model.training
    dev_cuda = next(model.parameters()).device.type == "cuda"
    old_mm, old_cd = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    model.eval()
    try:
        if dev_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        ctx = torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        # 先对完整一批做反向传播，把每个参数的梯度复制下来当参照。
        with ctx:
            model.zero_grad(set_to_none=True)
            loss_fn(model, full_b, None).backward()
            full_grads: Dict[int, torch.Tensor] = {
                id(p): p.grad.detach().float().cpu().clone()
                for p in model.parameters()
                if p.grad is not None
            }
            model.zero_grad(set_to_none=True)
            # 再逐个累积小批次的梯度。下面把误差平方加起来，按参照梯度大小计算相对误差。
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


# build-data 只准备训练集和开发集，正式测试数据由独立的 test-once 流程构造。
def cmd_build_data(cfg: Mapping[str, Any], ledger: ComputeLedger) -> None:
    """Pre-lock builder: reads ONLY 1_train_set_6x6_samples.json & audits BEFORE publish."""
    # 从配置读取来源和输出位置，调用 data.py 构建数据并核对官方执行器。
    def _work():
        data_dir = ROOT / cfg["paths"]["data_dir"]
        manifest = build_explore_v3_dataset(
            ROOT / cfg["paths"]["ppnl_single_goal_dir"], data_dir, seed=int(cfg["seed"]),
            dev_groups=int(cfg["data"]["dev_groups"]),
            sealed_reserve_groups=int(cfg["data"]["sealed_reserve_groups"]),
            upstream_executor_path=ROOT / cfg["paths"]["upstream_executor"],
            project_root=ROOT,
        )
        # 把地图组数量、样本数量和核对结果一起返回，便于检查划分是否符合预期。
        parity = manifest["upstream_parity"]
        out = {"d4_groups": manifest["d4_group_counts"], "rows": manifest["row_counts"], "parity": parity}
        print(json.dumps(out, indent=2))
        return manifest, parity

    _run_logged(ledger, "build_data_v3", "phase1", "cat1_build_data", torch.device("cpu"), _work)


# pilot 是正式训练前的小规模试跑，检查实际分词长度、显存和梯度累积能否按预期工作。
def cmd_pilot(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    """Cat 2: Verify requested Planner & Verifier exact GA (<1e-4), len <=256, & VRAM <7.2GB."""
    dev = _device()

    # 规划器和验证器各自读取配置和分词器。同一段文字在不同基础模型上可能有不同长度。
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
        # 先编码训练和开发样本，检查最长输入能否完整放进模型。
        all_p = prepare_planner_examples(
            tr + dv, p_tok, repr_mode=p_rm, use_rem=bool(p_exp.get("use_rem", True))
        )
        all_v = prepare_verifier_examples(tr + dv, v_tok)
        max_p, max_v = max(len(x["input_ids"]) for x in all_p), max(len(x["input_ids"]) for x in all_v)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        # 用少量规划题构造整批和拆分后的输入，比较两种训练方式的梯度。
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

        # 验证器也做相同检查。配对样本要待在一起，因此小批次的大小可能不相等。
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
        # 两种提示词的长度上限不同。把检查结果和资源用量写进报告，任何必需条件失败时停止。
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


# train-planner 和 train-verifier 的公共入口。先按角色选训练题和网络，再交给同一个训练循环。
def _train_component(kind: str, cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()
    exp = dict(cfg["planner_exps" if kind == "planner" else "verifier_exps"][args.exp])
    run_id = args.run_id or f"{kind}_{args.exp}"

    # 固定随机种子要早于模型初始化，保证新增层能从可比较的起点开始训练。
    def _work():
        excl = _validate_oof_fold(args.oof_exclude_fold)
        seed_everything(int(cfg["seed"]))  # 必须在初始化网络前固定种子。
        mid, rev, b_lr, h_lr = _resolve_model_and_lrs(cfg, exp)
        exp["resolved_model_id"] = mid
        data_dir = ROOT / cfg["paths"]["data_dir"]
        # train 提供更新参数用的题，dev 留给中途试跑。若指定 OOF 留出折，两种模型都要排除那一折。
        tr = load_split(data_dir, "train", mode="explore", project_root=ROOT)
        dv = load_split(data_dir, "dev", mode="explore", project_root=ROOT)
        # 规划器学习从地图生成路线。配置开启 use_r 时，还会学习根据错误路线和反馈改写答案。
        if kind == "planner":
            subset = [
                r for r in tr
                if (r["task_type"] == "generate" or (exp.get("use_r", True) and r["task_type"] == "repair"))
                and (excl is None or r["oof_fold"] != excl)
            ]
        else:
            # 验证器只学验证题。正式配置过滤掉 80 条相邻交换造出的错例，从 1,000 条里留下 920 条。
            subset = [
                r for r in tr
                if r["task_type"] == "verify"
                and (exp.get("allow_swap_aug", False) or not r.get("is_swap_aug", False))
                and (excl is None or r["oof_fold"] != excl)
            ]
        # 将实际选出的训练题与母池核对，再登记跨实验的唯一样本并集。复用同一题不会重复占预算。
        budget = audit_and_register_training_run(
            run_id, subset, budget_manifest_path=data_dir / "train_budget_manifest.json",
            registry_path=ROOT / cfg["paths"]["runs_dir"] / "training_union_registry.jsonl",
            require_parity=True, project_root=ROOT,
        )
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True, revision=rev)
        pad_id = int(tok.pad_token_id)

        # 规划器分支：加载完整的预训练编码器和解码器，按实验选定的地图表示准备输入和动作标签。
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
            # 首词和后续词的编码可能不同。分别取四个方向的编号，供可选的多最优动作损失使用。
            fs, cs = get_action_token_tables(tok)
            ft = [fs[a][0] for a in ("up", "down", "left", "right")]
            ct = [cs[a][0] for a in ("up", "down", "left", "right")]
            bs, rm = int(exp.get("micro_bs", 4)), exp.get("repr_mode", "beta")

            # 每轮按该轮的种子打乱题目，再按一次能放进显存的数量组批。
            def _batches(ep: int) -> List[Dict[str, Any]]:
                sh = list(items)
                random.Random(int(cfg["seed"]) + ep).shuffle(sh)
                return [collate_planner_batch(sh[i : i + bs], pad_id, dev) for i in range(0, len(sh), bs)]

            # 把当前批次、辅助任务和整组的分母交给规划器计算损失，真正更新参数在 engine.py 中完成。
            def _loss(b, den):
                return model.compute_loss(
                    b["input_ids"], b["attention_mask"], b["labels"], canvas_pos=b["canvas_pos"],
                    opt_action_mask=b["opt_action_mask"], first_action_tids=ft, cont_action_tids=ct,
                    set_loss_lambda=float(exp.get("set_loss_lambda", 0.0)),
                    affordance_labels=b["affordance_labels"],
                    affordance_lambda=float(exp.get("affordance_lambda", 0.0)), chunk_denoms=den,
                )

            # 训练中途用少量开发题测一次生成耗时，不用这些题更新模型。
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
            # 验证器分支：保留预训练编码器，按配置添加逐步跟踪位置和判断首错的网络层。
            model = GroundedSurvivalVerifier(
                mid, arch=exp.get("arch", "grounded_survival"), gru_dim=int(exp.get("gru_dim", 192)),
                use_2d_pos=bool(exp.get("use_2d_pos", True)), revision=rev,
            )
            items = prepare_verifier_examples(subset, tok)
            bs = int(exp.get("micro_bs", 8))

            # 相似题组成的一对要进同一小批次，模型才能比较它们的判定分数。
            def _batches(ep: int) -> List[Dict[str, Any]]:
                rng = random.Random(int(cfg["seed"]) + ep)
                return [collate_verifier_batch(b, pad_id, dev) for b in build_twin_aware_batches(items, bs, rng)]

            # 训练时分别控制格点监督、终点分类和成对对比的权重。正式消融把 cell_lambda 从 1 变成 0。
            def _loss(b, den):
                return model.compute_loss(
                    b, cell_lambda=float(exp.get("cell_lambda", 0.5)),
                    end_lambda=float(exp.get("end_lambda", 0.2)),
                    twin_lambda=float(exp.get("twin_lambda", 0.5)),
                    twin_margin=float(exp.get("twin_margin", 1.0)), chunk_denoms=den,
                )

            # 这里给验证器现成的候选路线，测它独立检查一条路线的时间。
            def _pilot(ctx: Dict[str, Any]) -> Dict[str, Any]:
                probes = [r for r in dv if r["task_type"] == "verify"][:16]
                tp = time.perf_counter()
                for r in probes:
                    score_plan_with_verifier(model, tok, TaskView.from_dict(r["task"]), r["candidate_actions"], dev)
                ctx["eval_ms_per_ex"] = round((time.perf_counter() - tp) * 1000.0 / max(1, len(probes)), 3)
                ctx["max_input_len"] = max(len(x["input_ids"]) for x in items)
                return ctx

            den_fn, def_ga = compute_verifier_chunk_denominators, 2

        # 两个分支从这里汇合。先记录新增参数的初始指纹，再把组批和损失函数交给训练循环。
        init_sha = compute_head_init_sha256(model)
        stats = run_training_loop(
            model, _batches, _loss, chunk_denoms_fn=den_fn, epochs=float(exp.get("epochs", 3.0)),
            grad_accum=int(exp.get("grad_accum", def_ga)), backbone_lr=b_lr, head_lr=h_lr,
            seed=int(cfg["seed"]), pilot_at_update=args.pilot_at_update,
            pilot_hook=_pilot if args.pilot_at_update is not None else None, device=dev,
        )
        # 把代码版本、初始参数、训练地图组、留出折和数据清单指纹记下来，之后可追查模型见过哪些题。
        prov = {
            "git_commit": _git_head(), "git_dirty": _git_dirty(),
            "code_manifest_sha256": _code_manifest_sha256(),
            "pinned_revision": rev, "init_weight_sha256": init_sha,
            "oof_exclude_fold": excl, "train_d4_hashes": sorted({r["canonical_env_hash"] for r in subset}),
            "dataset_manifest_sha256": budget["dataset_manifest_sha256"], "n_train": len(subset),
        }
        run_dir = assert_v3_output_path(ROOT / cfg["paths"]["runs_dir"] / run_id, project_root=ROOT)
        run_dir.mkdir(parents=True, exist_ok=True)
        # state_dict 才是微调学到的参数。下一行创建的 summary 保存的是训练记录，不能代替权重做新题。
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


# 在训练来源内按难度和最短长度分组抽题，用于 OOF 诊断，避免样本被简单短路线占满。
def _stratified_sample_rows(rows: Sequence[Mapping[str, Any]], max_n: int, seed: int) -> List[Dict[str, Any]]:
    by_b: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        lb = "le5" if r["shortest_length"] <= 5 else ("6" if r["shortest_length"] == 6 else "ge7")
        by_b[(str(r["rf_stratum"]), lb)].append(dict(r))
    rng, keys = random.Random(seed), sorted(by_b.keys())
    for k in keys:
        rng.shuffle(by_b[k])
    # 从各组轮流取题。抽到上限或所有组都已取完就结束。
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


# 先检查权重记录里确实留出了要评估的折，再按地图组核对，防止拿训练过这些题的模型做诊断。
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


# 收集模型自己生成的真实路线。两折互换时，每道题都交给训练期间没见过它所在折的规划器。
def cmd_oof_collect(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()

    # 输出路径和每折数量先检查，再从训练文件中筛出生成题。
    def _work():
        if int(args.max_per_fold) <= 0:
            raise ContractError(f"max_per_fold must be > 0, got {args.max_per_fold}")
        out_p = _safe_oof_path(ROOT / cfg["paths"]["runs_dir"], args.out_name)
        tr_all = load_split(ROOT / cfg["paths"]["data_dir"], "train", mode="explore", project_root=ROOT)
        tr = [r for r in tr_all if r["task_type"] == "generate"]
        out_rows: List[Dict[str, Any]] = []
        # 分别加载两个折对应的权重。held 是这次留给模型作答的题目。
        for f_i, cdir in ((0, Path(args.fold0_planner_dir)), (1, Path(args.fold1_planner_dir))):
            held = _stratified_sample_rows(
                [x for x in tr if x["oof_fold"] == f_i], int(args.max_per_fold), int(cfg["seed"]) + f_i
            )
            pl, tok, exp = _load_oof_verified("planner", cdir, f_i, held, dev)
            rm = exp.get("repr_mode", "beta")
            for r in held:
                tv = TaskView.from_dict(r["task"])
                acts, _ = _decode_greedy(pl, tok, tv, rm, dev, (1, 1))
                # 将规划器的答案变成一道验证题。规则执行器在生成完成后给它打标签，并记录它来自哪道原题。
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


# 检查验证器能否识别规划器真实犯下的错误，同时单独统计配对题的表现。
def cmd_oof_eval_verifier(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()

    # 先确认输入确实来自 OOF 生成记录，避免把人工构造的候选混进真实路线统计。
    def _work():
        oof_p_in = _safe_oof_path(ROOT / cfg["paths"]["runs_dir"], args.oof_file)
        oof_rows = read_jsonl(oof_p_in)
        if not oof_rows or any(r.get("source") != "oof_real_rollout" for r in oof_rows):
            raise ContractError(f"OOF file {oof_p_in} must contain valid oof_real_rollout records.")
        tr_all = load_split(ROOT / cfg["paths"]["data_dir"], "train", mode="explore", project_root=ROOT)
        tr_v = [r for r in tr_all if r["task_type"] == "verify" and r.get("twin_pair_id")]
        oof_p, tw_p = [], []
        # 逐折取出真实路线和配对题，只交给训练时排除了这一折的验证器。
        for f_i, cdir in ((0, Path(args.fold0_verifier_dir)), (1, Path(args.fold1_verifier_dir))):
            s_oof = [r for r in oof_rows if r["oof_fold"] == f_i]
            s_tw = [r for r in tr_v if r["oof_fold"] == f_i]
            ver, tok, _ = _load_oof_verified("verifier", cdir, f_i, s_oof + s_tw, dev)
            for sub, dst, arm_tag in ((s_oof, oof_p, "verify_oof"), (s_tw, tw_p, "verify_twins")):
                for r in sub:
                    rec = _verify_record(ver, tok, r, dev, reciprocal=bool(args.reciprocal_verify))
                    rec["arm"] = arm_tag
                    dst.append(rec)
        # 分开报告真实预测路线和配对题，便于看出模型在哪一种题上容易犯错。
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


# 在训练来源内部模拟双错修复，让开发阶段也能研究两处错误，不用提前读取正式 OOD 测试集。
def cmd_oof_eval_2err(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    dev = _device()

    # 每种错误原因按相同目标数量采样，分别保存题目真值和修复输出。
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
            # 对每一类首错逐题尝试。构造不出满足条件的双错路线时跳到下一张图。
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
                    # 给 Arm E 一条人工改错的路线，由执行器提供反馈。这里测的是给定坏路线后的修复能力。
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


# 评测主流程。跟踪一道生成题时，沿 g_rows 往下看 g_acts 如何同时送进 Arm E 和 Arm S，最后如何打分。
def cmd_eval_split(
    cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger, *,
    mode: str, split: str, auth: Optional[SealedTestAuthorization] = None,
) -> Dict[str, Any]:
    dev = _device()

    # 每次评测重新固定随机种子。温度只能在开发集拟合，正式测试使用已确定的数值。
    def _work():
        seed_everything(int(cfg["seed"]))
        t_ov = getattr(args, "temperature", None)
        if args.calibrate_temp and split != "dev":
            raise ContractError(f"Temperature calibration forbidden on split {split!r} (dev only).")
        if args.calibrate_temp and t_ov is not None:
            raise ContractError("Specify either --calibrate-temp 1 or explicit --temperature, not both.")
        # 根据运行模式加载题目，按目录恢复两个模型和各自的分词器。
        data_dir = ROOT / cfg["paths"]["data_dir"]
        rows = load_split(data_dir, split, mode=mode, auth=auth, project_root=ROOT)
        planner, p_tok, p_ck = _load_ckpt_model("planner", Path(args.planner_dir), dev)
        verifier, v_tok, v_ck = _load_ckpt_model("verifier", Path(args.verifier_dir), dev, temp_override=t_ov)
        p_exp, v_exp = p_ck["exp"], v_ck["exp"]
        sh_ov = tuple(int(x) for x in args.shift.split(",")) if args.shift else None
        # 把同一份评测文件分成三类题。标准评测集有 60 道生成、80 道验证和 60 道修复。
        g_rows = [r for r in rows if r["task_type"] == "generate"]
        v_rows = [r for r in rows if r["task_type"] == "verify"]
        r_rows = [r for r in rows if r["task_type"] == "repair"]
        cal_temp = float(torch.exp(verifier.log_temperature).detach().item())
        # 开发阶段用验证题校准概率。温度改变模型对判断的把握程度，后续会用这个分数决定是否修复。
        if args.calibrate_temp and split == "dev":
            vi = prepare_verifier_examples(v_rows, v_tok, split_mode="eval", fixed_shift=sh_ov)
            v_bs = [
                collate_verifier_batch(vi[i : i + 16], int(v_tok.pad_token_id), dev)
                for i in range(0, len(vi), 16)
            ]
            cal_temp = calibrate_verifier_temperature(verifier, v_bs)

        # 为同一批生成题保存三份答案。rm 决定地图怎样写进提示词，use_r 决定改写时是否附上错误信息。
        dir_p, e_p, s_p = [], [], []
        rm, use_r = p_exp.get("repr_mode", "beta"), bool(p_exp.get("use_r", True))
        s_proto = str(getattr(args, "search_protocol", "v3_multiscale"))
        for r in g_rows:
            task = TaskView.from_dict(r["task"])
            sh = choose_shift(r["sample_id"], task.height, task.width, split_mode="eval", fixed_shift=sh_ov)
            # 每题只生成一次初稿，直接保存为 Direct G。下面两种修复方法拿到完全相同的初稿和初始耗时。
            g_acts, g_ms = _decode_greedy(planner, p_tok, task, rm, dev, sh)
            dir_p.append({"sample_id": r["sample_id"], "arm": "direct_g", "final_actions": g_acts, "latency_ms": g_ms})
            # Arm E 用规则执行器找出实际首错，再让规划器避开失败动作。
            e_out = run_arm_e_one(
                planner, p_tok, task, g_acts, dev, repr_mode=rm, max_rounds=int(args.k_rounds),
                use_r_prompt=use_r, use_rem=bool(args.use_rem), use_reciprocal=bool(args.reciprocal_plan),
                search_protocol=s_proto, direct_g_latency_ms=g_ms, fixed_shift=sh_ov,
            )
            e_p.append({"sample_id": r["sample_id"], "arm": "arm_e", **e_out})
            # Arm S 重新从 g_acts 出发，靠神经验证器预测首错。这里没有传入 Arm E 的结果或参考答案。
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

        # 验证题的候选来自数据文件，单独测试能否看出有效性、首错步号和错误类型。
        v_p = [
            _verify_record(verifier, v_tok, r, dev, reciprocal=bool(args.reciprocal_verify), fixed_shift=sh_ov)
            for r in v_rows
        ]
        # 受控修复直接从预造的坏路线开始，用 Arm E 检查和修复。这里的成绩与修复自己生成的路线分开计算。
        r_p = []
        for r in r_rows:
            r_out = run_arm_e_one(
                planner, p_tok, TaskView.from_dict(r["task"]), r["candidate_actions"], dev, repr_mode=rm,
                max_rounds=int(args.k_rounds), use_r_prompt=use_r, use_rem=bool(args.use_rem),
                use_reciprocal=bool(args.reciprocal_plan), search_protocol=s_proto, fixed_shift=sh_ov,
            )
            r_p.append({"sample_id": r["sample_id"], "arm": "ctrl_repair", **r_out})

        # 记录真正生效的设置。命令行参数、冻结清单和函数默认值可能不同，回看结果时优先查 effective_config。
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
        # 到这里两条分支已经交卷，评分器才用统一规则检查。三个生成指标共用 g_rows，验证和修复有各自的题目。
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
        # 逐题预测写入 predictions.jsonl，总分写入 summary.json。按 sample_id 和 arm 可以找回某题在某一分支的答案。
        run_dir = ROOT / cfg["paths"]["runs_dir"] / args.run_id
        _save_run(run_dir, summary, preds=dir_p + e_p + s_p + v_p + r_p)
        # 开发集另外保存校准结果，正式测试据此确认验证器使用了对应的温度。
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


# 从至少两种基础模型的开发集结果选主模型。只接收可比较的基线实验。
def cmd_select_primary(cfg: Mapping[str, Any], args: argparse.Namespace) -> None:
    if len(args.dev_run_dirs) < 2:
        raise ContractError("select-primary requires >=2 dev baseline run directories.")
    cands, seen = {}, set()
    for d in args.dev_run_dirs:
        s = json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
        eff = s.get("effective_config", {})
        p_st, v_st = eff.get("stage"), eff.get("verifier_stage", "e1_baselines")
        # 核对结果确实来自开发阶段，并检查规划器和验证器是否用了同一基础模型，避免重复计算同一个候选。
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
    # 按三项指标的平均值完成排序，记录选中模型和版本。后续配置中的 PRIMARY 会从这里读取结果。
    res = select_primary_model(cands)
    res["pinned_revision"] = cfg["pinned_revisions"][res["primary_model_id"]]
    res["selection_sha256"] = sha256_canon(res["ranking"])
    _write_json(ROOT / cfg["paths"]["primary_selection"], res)
    print(json.dumps(res, indent=2))


# Python 会把 True 当作整数 1。读取冻结清单时显式排除布尔值，避免误填轮数或开关。
def _strict_int(val: Any, name: str, *, lo: int, hi: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ContractError(f"Freeze parameter {name!r} must be int, got {val!r}")
    if val < lo or (hi is not None and val > hi):
        raise ContractError(f"Freeze parameter {name!r}={val} out of bounds [{lo}, {hi}]")
    return val


# 阈值和温度必须是有限的数，并符合各自的取值范围。gt 决定是否允许刚好等于下限。
def _strict_float(val: Any, name: str, *, lo: float, hi: Optional[float] = None, gt: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ContractError(f"Freeze parameter {name!r} must be numeric, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or (f <= lo if gt else f < lo) or (hi is not None and f > hi):
        raise ContractError(f"Freeze parameter {name!r}={f} invalid.")
    return f


# 正式开箱之前，把所有系统、权重和测试集组合检查一遍，生成实际执行计划。出错时还没有消耗开箱机会。
def _parse_and_validate_freeze_manifest(
    cfg: Mapping[str, Any], fm: Mapping[str, Any], *, require_clean_git: bool = False
) -> Tuple[List[Tuple[str, argparse.Namespace]], str, str]:
    """Eagerly validate & parse entire freeze manifest BEFORE acquiring sealed lock."""
    # 先对照生产代码和配置的字节指纹，确保运行版本与冻结记录对应。
    if require_clean_git and _git_dirty():
        raise ContractError("Production git tree is dirty; commit cleanly before sealed test-once.")
    cur_code_sha = _code_manifest_sha256()
    if fm.get("code_manifest_sha256") != cur_code_sha:
        raise ContractError(
            f"Freeze manifest code_manifest_sha256 mismatch: {fm.get('code_manifest_sha256')} != {cur_code_sha}"
        )
    # 再核对开发集选型记录，确认正式主模型确实是当时选出的基础模型。
    sel_p = ROOT / cfg["paths"]["primary_selection"]
    if not sel_p.is_file():
        raise ContractError(f"Missing primary_selection.json: {sel_p}")
    sel = json.loads(sel_p.read_text(encoding="utf-8"))
    if fm.get("primary_selection_sha256") != sel["selection_sha256"]:
        raise ContractError("Freeze manifest primary_selection_sha256 mismatch.")
    # 区分基线、完整主模型和去掉格点监督的消融组。缺少必要对照就无法完成比较。
    systems = fm.get("systems")
    if not isinstance(systems, list) or sum(1 for s in systems if s.get("role") == "baseline") < 2:
        raise ContractError("Freeze manifest requires >=2 matched baselines + primary_full + primary_ablation.")
    roles = {s.get("role") for s in systems}
    if not {"baseline", "primary_full", "primary_ablation"}.issubset(roles):
        raise ContractError("Freeze manifest missing baseline / primary_full / primary_ablation roles.")

    # 取出训练数据清单指纹，稍后对照各份模型权重里记录的数据来源。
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

    # 按系统读取必需字段，每个标签只能用一次，否则不同实验会写进同一结果目录。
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

        # 在创建锁之前把轮数、各个开关、置信度阈值和搜索方案全部解析好。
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

        # 检查本组要跑哪些测试集，拒绝未知、重复或缺少必要评测的组合。
        splits = s["splits"]
        if (
            not isinstance(splits, list) or not splits
            or len(set(splits)) != len(splits) or not set(splits).issubset(SEALED_SPLITS)
        ):
            raise ContractError(f"Invalid or duplicate splits {splits} for freeze system {tag}")
        if "test_id" not in splits or (role == "primary_full" and "test_ood" not in splits):
            raise ContractError(f"System {tag} ({role}) missing required test_id/test_ood split.")

        # 分别找到训练好的规划器和验证器。先比对文件的 SHA-256 指纹，再读取其中的参数。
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
        # 核对网络配置和参数名称，防止把两个模型的目录放反。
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
        # 从权重中核对基础模型身份和训练数据来源。各系统的数据来源还会在循环结束时统一比较。
        p_mid, v_mid = str(p_exp_ck["resolved_model_id"]), str(v_exp_ck["resolved_model_id"])
        p_ds = p_ck["provenance"].get("dataset_manifest_sha256")
        v_ds = v_ck["provenance"].get("dataset_manifest_sha256")
        all_dsets.update((p_ds, v_ds))
        if expected_ds_sha is not None and (p_ds != expected_ds_sha or v_ds != expected_ds_sha):
            raise ContractError(f"System {tag} dataset_manifest_sha256 does not match frozen dataset.")

        # 将清单里的温度与开发阶段的校准文件对照，避免把另一份验证器的校准结果套过来。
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

        # 基线要使用匹配的规划器和验证器。完整模型及消融组则需要与开发集选出的主模型对应。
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

        # 每个系统和测试集组合对应一个运行编号，并把已经校验过的值装成评测函数需要的参数。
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
    # 单因素消融要求同一规划器和解码设置，替换验证器来观察移除格点监督后的变化。
    pf_m, pa_m = role_meta["primary_full"], role_meta["primary_ablation"]
    if pf_m["p_dir"] != pa_m["p_dir"] or pf_m["v_dir"] == pa_m["v_dir"] or pf_m["dec_sig"] != pa_m["dec_sig"]:
        raise ContractError("Single-factor ablation contract violated: planner/decoding must match & verifier differ.")
    pf_ve, pa_ve = pf_m["v_exp"], pa_m["v_exp"]
    # 核对验证器结构、其他损失开关、训练题数和地图组。最后确认完整组的格点权重大于零，消融组等于零。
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


# 只需要预检时使用这个入口，调用者无需接收执行计划。
def _validate_freeze_manifest(cfg: Mapping[str, Any], fm: Mapping[str, Any]) -> None:
    _parse_and_validate_freeze_manifest(cfg, fm, require_clean_git=False)


# test-once 用于正式开箱。查已有结果用下面的 trace，重新统计已有预测用 reproduce.py。
def cmd_test_once(cfg: Mapping[str, Any], args: argparse.Namespace, ledger: ComputeLedger) -> None:
    if not (args.unlock_sealed_test and args.confirm_once):
        raise ContractError("test-once requires BOTH --unlock-sealed-test and --confirm-once.")
    ledger.assert_within_cap(require_headroom=(_device().type == "cuda"))
    fm = json.loads(Path(args.freeze_manifest).read_text(encoding="utf-8"))
    # 先做完所有预检，再创建排他锁。即使多个进程同时启动，也只有一个能获得本次开箱凭据。
    exec_plan, pf, pa = _parse_and_validate_freeze_manifest(cfg, fm, require_clean_git=True)
    auth = acquire_sealed_test_lock(args.freeze_manifest, fm, project_root=ROOT)
    data_dir = ROOT / cfg["paths"]["data_dir"]

    # 根据已获得的凭据构建正式测试集。普通与双错评测是必需项，高密度和跨尺寸评测分别记状态。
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

        # 将题目中的路线交给本地和官方执行器检查，先确认两边对必测数据的判断一致。
        up_path = ROOT / cfg["paths"]["upstream_executor"]
        req_rows = [
            r for sp in ("test_id", "test_ood")
            for r in load_split(data_dir, sp, mode="test_once", auth=auth, project_root=ROOT)
        ]
        parity_by_split: Dict[str, Any] = {
            "required_id_ood": audit_upstream_parity(collect_canonical_audit_cases(req_rows), up_path)
        }
        ok_splits = ["test_id", "test_ood"]
        # 可选数据集分别核对。某项失败时要记下原因，避免把无法评测写成模型成绩为零。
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
    # 按冻结清单逐项运行。每个组合记录自己的状态，必测集出错会直接暴露，便于定位失败阶段。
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

    # 正式流程在 ID 生成题上比较完整模型和消融组的 Arm S 成功率，保存配对重采样得到的区间。
    def _run_bootstrap():
        id_all = load_split(data_dir, "test_id", mode="test_once", auth=auth, project_root=ROOT)
        g_id = {r["sample_id"]: r for r in id_all if r["task_type"] == "generate"}
        runs_dir = ROOT / cfg["paths"]["runs_dir"]

        # 同一题会出现多个分支的记录，这里只收 Arm S，每题最多一条。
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
            # 按完整题目清单逐个检查结果。缺失答案也占一个位置，成功记 1，失败或缺失记 0。
            out = []
            for sid in sorted(g_id.keys()):
                g = g_id[sid]
                p = by_sid.get(sid)
                acts = [] if p is None else p["final_actions"]
                ok = 0.0 if p is None else float(execute(TaskView.from_dict(g["task"]), acts).valid)
                out.append({"sample_id": sid, "canonical_env_hash": g["canonical_env_hash"], "ok": ok})
            return out

        # 两组在相同的地图组上配对重采样，差值方向是完整模型减去消融组。
        boot = cluster_paired_bootstrap(
            _arm_s_rows(pf), _arm_s_rows(pa), lambda xs: sum(x["ok"] for x in xs) / len(xs), seed=int(cfg["seed"])
        )
        _save_run(
            runs_dir / "sealed_bootstrap_primary_vs_ablation",
            {"test_id_arm_s_bootstrap": boot, "eval_status": eval_status, "ledger": ledger.summarize()},
        )
        return boot, {"n_clusters": boot["n_clusters"]}

    _run_logged(ledger, "sealed_bootstrap", "phase2", "sealed_bootstrap", torch.device("cpu"), _run_bootstrap)


# trace 直接查已有文件，无需加载训练权重。可按运行编号、指标名或样本编号回溯。
def cmd_trace(cfg: Mapping[str, Any], args: argparse.Namespace) -> None:
    """Strictly read-only <10s Code Interview Q2 provenance lookup."""
    runs_dir = ROOT / cfg["paths"]["runs_dir"]
    # 例如指定 --run sealed_primary_full_test_7x7，就直接打印该次运行的汇总。
    if args.run:
        sp = runs_dir / args.run / "summary.json"
        print(sp.read_text(encoding="utf-8") if sp.is_file() else f"Run not found: {sp}")
    elif args.metric:
        # 指标名可写成 arm_s.success_rate，按点号逐层查找每份 summary 里的字段。
        hits = []
        for sp in sorted(runs_dir.glob("*/summary.json")):
            cur: Any = json.loads(sp.read_text(encoding="utf-8"))
            for part in args.metric.split("."):
                cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is not None:
                hits.append({"run_id": sp.parent.name, "metric": args.metric, "value": cur, "summary_path": str(sp)})
        print(json.dumps(hits, indent=2, ensure_ascii=False))
    elif args.sample:
        # 按题号在所有预测文件中找原始答案。需要只看神经验证分支时可以再加 --arm arm_s。
        hits = [
            {"run_id": pp.parent.name, "arm": rec.get("arm"), "record": rec}
            for pp in sorted(runs_dir.glob("*/predictions.jsonl"))
            for rec in read_jsonl(pp)
            if rec.get("sample_id") == args.sample and (args.arm is None or rec.get("arm") == args.arm)
        ]
        print(json.dumps(hits, indent=2, ensure_ascii=False))


# 在这里定义每条命令接受哪些参数。真正执行哪个函数由下方 main 决定。
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AIAA 4051 Project 6 V3 Clean-Slate Runner")
    ap.add_argument("--config", default=str(ROOT / "configs/v3.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-data")

    pp = sub.add_parser("pilot")
    pp.add_argument("--planner-exp", default="e1_t5_base")
    pp.add_argument("--verifier-exp", default="e1_t5_linear")

    # 两种微调命令共享实验名、运行名、留出折和中途试跑等设置。
    for name in ("train-planner", "train-verifier"):
        p = sub.add_parser(name)
        p.add_argument("--exp", required=True)
        p.add_argument("--run-id", default=None)
        p.add_argument("--phase", default="phase1")
        p.add_argument("--oof-exclude-fold", type=int, default=None)
        p.add_argument("--pilot-at-update", type=int, default=None)

    # 两折诊断的三个入口依次用于收集真实路线、测试验证器和测试双错修复。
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

    # 开发集可以指定模型目录、搜索轮数和校准方式。正式评测会从冻结清单恢复对应值。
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
    # 正式测试要求明确指定冻结清单和两个确认开关，避免查询历史成绩时意外触发开箱。
    pt = sub.add_parser("test-once")
    pt.add_argument("--freeze-manifest", required=True)
    pt.add_argument("--unlock-sealed-test", action="store_true")
    pt.add_argument("--confirm-once", action="store_true")
    ptr = sub.add_parser("trace")
    for flag in ("--metric", "--sample", "--arm", "--run"):
        ptr.add_argument(flag, default=None)
    return ap


# 程序从这里开始：解析命令并读取配置，按用户选中的子命令运行一项任务。
def main() -> None:
    args = _build_parser().parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    # 只查历史结果或从已保存的开发结果选型时，直接读取文件即可。
    if args.cmd == "trace":
        cmd_trace(cfg, args)
        return
    if args.cmd == "select-primary":
        cmd_select_primary(cfg, args)
        return
    # 需要记录资源消耗的操作共用一个账本。字典里的函数只在对应命令被选中时调用。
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
