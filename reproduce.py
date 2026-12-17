#!/usr/bin/env python3
"""Read-only weight downloader, full Gate 4 audit verifier, case tracer, and live demo entrypoint.

Modes (zero modifications to frozen v3/ or run_v3.py production AST):
  1. python reproduce.py --download-weights primary   # or "all" (SHA-256 verified from GitHub Release)
  2. python reproduce.py --audit-all [--strict]       # Pure-CPU (~2s) read-only full Gate 4 audit
  3. python reproduce.py --trace --run-id <run> --sample-id <sid> [--arm <arm>]
  4. python reproduce.py --demo-case test_7x7 [--sample-id <sid>]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from v3.data import _is_single_edit_reachable, read_jsonl
from v3.eval import cluster_paired_bootstrap, score_plan_predictions, score_verification, select_primary_model
from v3.grid import (
    MOVES,
    TaskView,
    compute_d4_canonical_env_hash,
    execute,
    file_sha256,
    sha256_canon,
)

ROOT = Path(__file__).resolve().parent
V3_DIR = ROOT / "artifacts" / "v3"
SEALED_SPLITS = ("test_id", "test_ood", "test_dense", "test_7x7")
RELEASE_BASE_URL = "https://github.com/zzhu502/AIAA4051-NLP-Project6/releases/download/v3.0-gate4-weights"
PRIMARY_RUNS = ("p_alpha_unary_400r", "e4_v2_ntm")
EXPECTED_STAGE1_GPU_HOURS = 7.15
PROJECT_GPU_CAP = 20.0


def _require(condition: bool, message: str) -> None:
    """Explicit runtime guard (never disabled under python -O)."""
    if not condition:
        raise RuntimeError(message)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _frozen_checkpoint_map() -> Dict[str, Tuple[Path, str]]:
    fm = _load_json(V3_DIR / "freeze_manifest.json")
    ckpts: Dict[str, Tuple[Path, str]] = {}
    for sys_cfg in fm["systems"]:
        for key_d, key_h in (("planner_dir", "planner_ckpt_sha256"), ("verifier_dir", "verifier_ckpt_sha256")):
            rel_dir = Path(sys_cfg[key_d])
            ckpts[rel_dir.name] = (ROOT / rel_dir / "checkpoint.pt", str(sys_cfg[key_h]))
    return ckpts


def cmd_download_weights(scope: str) -> None:
    """Download frozen checkpoints from GitHub Release v3.0-gate4-weights and verify SHA-256."""
    ckpts = _frozen_checkpoint_map()
    targets = list(PRIMARY_RUNS) if scope == "primary" else sorted(ckpts.keys())
    print(f"=== Downloading frozen checkpoints (scope={scope}, n={len(targets)}) ===")
    for run_name in targets:
        dest, exp_sha = ckpts[run_name]
        if dest.is_file() and file_sha256(dest) == exp_sha:
            print(f"  [OK cached SHA-256] {dest.relative_to(ROOT)}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RELEASE_BASE_URL}/{run_name}_checkpoint.pt"
        tmp = dest.with_suffix(".pt.part")
        print(f"  [Downloading] {url}")
        try:
            with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
                    done += len(buf)
                    if total > 0:
                        pct = 100.0 * done / total
                        print(f"\r    {done / (1024**2):6.1f} / {total / (1024**2):6.1f} MiB ({pct:5.1f}%)", end="")
                print()
            got = file_sha256(tmp)
            _require(got == exp_sha, f"SHA-256 mismatch for {run_name}: {got} != {exp_sha}")
            tmp.replace(dest)
            print(f"  [Verified] {dest.relative_to(ROOT)} ({got[:16]}...)")
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


def _check_provenance_and_ast(strict: bool = False) -> Dict[str, Any]:
    """Verify freeze lock, e73a533 code manifest SHA-256, 9-file AST identity, and checkpoint hashes."""
    fm = _load_json(V3_DIR / "freeze_manifest.json")
    lock = _load_json(V3_DIR / "sealed_test_opened.lock")
    frozen_commit = str(fm["frozen_git_commit"])
    _require(lock["freeze_manifest_sha256"] == sha256_canon(fm), "Sealed lock digest != freeze_manifest.json")

    prod_paths = sorted((ROOT / "v3").glob("*.py")) + [ROOT / "run_v3.py", ROOT / "configs/v3.json"]
    has_git_anchor = (
        subprocess.run(
            ["git", "cat-file", "-e", f"{frozen_commit}^{{commit}}"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    if has_git_anchor:
        h = hashlib.sha256()
        for p in prod_paths:
            rel = p.relative_to(ROOT).as_posix()
            raw = subprocess.check_output(["git", "show", f"{frozen_commit}:{rel}"], cwd=ROOT)
            h.update(rel.encode("utf-8") + b"\0" + raw + b"\0")
            if p.suffix == ".py":
                cur_ast = ast.dump(ast.parse(p.read_text(encoding="utf-8")))
                old_ast = ast.dump(ast.parse(raw.decode("utf-8")))
                _require(cur_ast == old_ast, f"Executable AST drift in {rel} vs {frozen_commit}")
            else:
                _require(p.read_bytes() == raw, f"Config byte drift in {rel} vs {frozen_commit}")
        _require(h.hexdigest() == fm["code_manifest_sha256"], "code_manifest_sha256 mismatch at frozen commit")
        ast_status = f"{sum(1 for p in prod_paths if p.suffix == '.py')} (AST === {frozen_commit})"
    else:
        _require(not strict, f"--strict requires git history containing frozen commit {frozen_commit}")
        for p in prod_paths:
            if p.suffix == ".py":
                ast.parse(p.read_text(encoding="utf-8"))
        ast_status = "ZIP partial check (syntax OK; git clone required for historical AST parity)"

    ckpts = _frozen_checkpoint_map()
    verified_ckpts = 0
    for run_name, (fp, exp_sha) in ckpts.items():
        if fp.is_file():
            _require(file_sha256(fp) == exp_sha, f"Checkpoint SHA-256 mismatch: {run_name}")
            verified_ckpts += 1
        elif strict:
            raise RuntimeError(f"--strict requires local frozen checkpoint: {fp.relative_to(ROOT)}")
    return {
        "frozen_commit": frozen_commit,
        "code_sha256_prefix": fm["code_manifest_sha256"][:12],
        "ast_status": ast_status,
        "verified_ckpts": verified_ckpts,
        "total_ckpts": len(ckpts),
    }


def _check_primary_selection_and_union() -> Dict[str, Any]:
    """Independently rescore dev selection (3 E1 baselines) and audit the 27-run Stage-2 training union."""
    sel = _load_json(V3_DIR / "primary_selection.json")
    dev_rows = read_jsonl(V3_DIR / "data" / "dev.jsonl")
    g_gold = [r for r in dev_rows if r["task_type"] == "generate"]
    v_gold = [r for r in dev_rows if r["task_type"] == "verify"]
    r_gold = [r for r in dev_rows if r["task_type"] == "repair"]

    dev_metrics: Dict[str, Dict[str, Any]] = {}
    for entry in sel["ranking"]:
        rid = str(entry["run_id"])
        preds = read_jsonl(V3_DIR / "runs" / rid / "predictions.jsonl")
        dg = score_plan_predictions(g_gold, [p for p in preds if p["arm"] == "direct_g"])
        vv = score_verification(v_gold, [p for p in preds if p["arm"] == "verify"])
        cr = score_plan_predictions(r_gold, [p for p in preds if p["arm"] == "ctrl_repair"])
        dev_metrics[rid] = {
            "model_id": entry["model_id"],
            "sr_g": dg["success_rate"],
            "f1_v": vv["macro_f1"],
            "sr_ctrl_e": cr["success_rate"],
        }
    recomp = select_primary_model(dev_metrics)
    _require(recomp["primary_run_id"] == sel["primary_run_id"], "Primary selection winner mismatch")
    _require(sha256_canon(recomp["ranking"]) == sel["selection_sha256"], "primary_selection.json SHA-256 mismatch")
    for got_e, exp_e in zip(recomp["ranking"], sel["ranking"]):
        _require(got_e["run_id"] == exp_e["run_id"], "Primary ranking order mismatch")
        _require(abs(float(got_e["composite"]) - float(exp_e["composite"])) < 1e-12, "Composite score mismatch")

    bm = _load_json(V3_DIR / "data" / "train_budget_manifest.json")
    pool_fps = set(bm["fingerprints"])
    _require(len(pool_fps) == 4000, f"Expected 4,000 pool fingerprints, got {len(pool_fps)}")
    _require(sha256_canon(sorted(pool_fps)) == bm["train_fingerprints_sha256"], "Budget manifest digest mismatch")
    reg_rows = read_jsonl(V3_DIR / "runs" / "training_union_registry.jsonl")
    union_fps: set[str] = set()
    fps_by_run: Dict[str, List[str]] = {}
    for row in reg_rows:
        run_fps = list(row["fingerprints"])
        _require(len(run_fps) == len(set(run_fps)), f"Duplicate fingerprint inside training run {row['run_id']}")
        _require(set(run_fps).issubset(pool_fps), f"Out-of-pool fingerprint in {row['run_id']}")
        union_fps.update(run_fps)
        _require(len(union_fps) == int(row["cumulative_union_count"]), f"Union count mismatch at {row['run_id']}")
        fps_by_run[str(row["run_id"])] = run_fps
    _require(len(union_fps) <= 4000, f"Stage-2 union exceeded 4,000: {len(union_fps)}")
    _require(
        fps_by_run["e4_v2_ntm"] == fps_by_run["abl_v_no_ground"] and len(fps_by_run["e4_v2_ntm"]) == 920,
        "Single-factor ablation verifier training fingerprints or order mismatch",
    )
    return {
        "primary_run_id": sel["primary_run_id"],
        "primary_composite": float(sel["ranking"][0]["composite"]),
        "stage2_registry_runs": len(reg_rows),
        "stage2_union_count": len(union_fps),
        "formal_train_count": len(fps_by_run["p_alpha_unary_400r"]) + len(fps_by_run["e4_v2_ntm"]),
    }


def _check_d4_and_ood() -> Dict[str, Any]:
    """Recompute D4 hashes from raw obstacle matrices (15/15 zero overlap) and OOD reference-relative 2-err."""
    splits = ("train", "dev") + SEALED_SPLITS
    d4_sets: Dict[str, set[str]] = {}
    ood_degen = ood_invalid = 0
    for sp in splits:
        rows = read_jsonl(V3_DIR / "data" / f"{sp}.jsonl")
        d4_sets[sp] = {compute_d4_canonical_env_hash(r["task"]["cells"]) for r in rows}
        if sp == "test_ood":
            for r in rows:
                if r["task_type"] in ("verify", "repair") and not r["exec_result"]["valid"]:
                    ood_invalid += 1
                    if _is_single_edit_reachable(r["reference_actions"], r["candidate_actions"]):
                        ood_degen += 1
    pair_checks = 0
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            ov = len(d4_sets[a] & d4_sets[b])
            _require(ov == 0, f"D4 layout overlap: {a} ∩ {b} = {ov}")
            pair_checks += 1
    _require(ood_invalid == 100 and ood_degen == 0, f"OOD double-error anomaly: {ood_degen}/{ood_invalid}")
    return {
        "sampled_d4": {k: len(v) for k, v in d4_sets.items()},
        "pairwise_zero_overlap": f"{pair_checks}/{pair_checks}",
        "ood_ref_single_edit_degen": f"{ood_degen}/{ood_invalid}",
    }


def _assert_metrics_equal(recomp: Any, saved: Any, path: str) -> None:
    """Recursively assert exact numeric/structural match (<1e-12 for floats)."""
    if isinstance(recomp, dict):
        _require(isinstance(saved, dict), f"Type mismatch at {path}")
        for k, v in recomp.items():
            _require(k in saved, f"Missing saved metric key {path}.{k}")
            _assert_metrics_equal(v, saved[k], f"{path}.{k}")
    elif isinstance(recomp, (int, float)) and not isinstance(recomp, bool):
        _require(isinstance(saved, (int, float)) and not isinstance(saved, bool), f"Numeric type mismatch at {path}")
        _require(abs(float(recomp) - float(saved)) < 1e-12, f"Metric mismatch at {path}: {recomp} != {saved}")
    else:
        _require(recomp == saved, f"Value mismatch at {path}: {recomp!r} != {saved!r}")


def _audit_16_runs() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Derive exact 16 jobs from freeze_manifest.json and recursively rescore all 5,120 predictions (<1e-12)."""
    fm = _load_json(V3_DIR / "freeze_manifest.json")
    expected_jobs: List[Tuple[str, str]] = [
        (f"sealed_{sys_cfg['tag']}_{sp}", sp) for sys_cfg in fm["systems"] for sp in sys_cfg["splits"]
    ]
    _require(len(expected_jobs) == 16, f"Expected 16 frozen jobs, found {len(expected_jobs)}")
    status = _load_json(V3_DIR / "runs" / "sealed_eval_status.json")
    _require(set(status.keys()) == {rid for rid, _ in expected_jobs}, "sealed_eval_status.json job set mismatch")

    gold_by_split: Dict[str, List[Dict[str, Any]]] = {
        sp: read_jsonl(V3_DIR / "data" / f"{sp}.jsonl") for sp in SEALED_SPLITS
    }
    print("\n=== 16 Frozen Sealed Jobs Independent Rescoring (<1e-12 recursive match) ===")
    hdr = (
        f"{'Run ID':<36} | {'G SR/Feas':>11} | {'Arm E SR/Opt':>12} | "
        f"{'Arm S SR/Opt/Reg':>16} | {'V F1/Jnt':>11} | {'CR SR/Feas':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    recomputed: Dict[str, Dict[str, Any]] = {}
    total_preds = 0
    for run_id, sp in expected_jobs:
        _require(status[run_id]["status"] == "ok" and status[run_id]["split"] == sp, f"Bad status for {run_id}")
        gold = gold_by_split[sp]
        preds = read_jsonl(V3_DIR / "runs" / run_id / "predictions.jsonl")
        _require(len(preds) == 320, f"Expected 320 predictions in {run_id}, got {len(preds)}")
        total_preds += len(preds)
        saved = _load_json(V3_DIR / "runs" / run_id / "summary.json")

        g_gold = [r for r in gold if r["task_type"] == "generate"]
        v_gold = [r for r in gold if r["task_type"] == "verify"]
        r_gold = [r for r in gold if r["task_type"] == "repair"]
        dg_p = [p for p in preds if p["arm"] == "direct_g"]
        ae_p = [p for p in preds if p["arm"] == "arm_e"]
        as_p = [p for p in preds if p["arm"] == "arm_s"]
        vv_p = [p for p in preds if p["arm"] == "verify"]
        cr_p = [p for p in preds if p["arm"] == "ctrl_repair"]
        _require(
            (len(dg_p), len(ae_p), len(as_p), len(vv_p), len(cr_p)) == (60, 60, 60, 80, 60),
            f"Unexpected per-arm counts in {run_id}",
        )
        # Verify identical shared Direct G initial actions across G, Arm E, and Arm S.
        dg_map = {p["sample_id"]: p["final_actions"] for p in dg_p}
        for arm_preds in (ae_p, as_p):
            for p in arm_preds:
                _require(p["initial_actions"] == dg_map[p["sample_id"]], f"Shared G mismatch in {run_id}")

        res = {
            "direct_g": score_plan_predictions(g_gold, dg_p),
            "arm_e": score_plan_predictions(g_gold, ae_p),
            "arm_s": score_plan_predictions(g_gold, as_p),
            "verify": score_verification(v_gold, vv_p),
            "ctrl_repair": score_plan_predictions(r_gold, cr_p),
        }
        for key, metrics in res.items():
            _assert_metrics_equal(metrics, saved[key], f"{run_id}.{key}")
        recomputed[run_id] = res
        dg, ae, as_, vv, cr = res["direct_g"], res["arm_e"], res["arm_s"], res["verify"], res["ctrl_repair"]
        print(
            f"{run_id:<36} | {dg['success_rate']*100:5.1f}/{dg['feasibility']*100:5.1f} | "
            f"{ae['success_rate']*100:5.1f}/{ae['optimality']*100:5.1f}  | "
            f"{as_['success_rate']*100:5.1f}/{as_['optimality']*100:5.1f}/{as_['regression_count']:2d}  | "
            f"{vv['macro_f1']*100:5.1f}/{vv['joint_step_reason_acc']*100:5.1f} | "
            f"{cr['success_rate']*100:5.1f}/{cr['feasibility']*100:5.1f}"
        )
    _require(total_preds == 5120, f"Expected 5,120 total sealed predictions, got {total_preds}")
    return recomputed, gold_by_split


def _audit_bootstraps_and_antishortcut(gold_by_split: Dict[str, List[Dict[str, Any]]]) -> None:
    """Recompute all 8 D4-clustered paired bootstraps, 104 same-disp collisions, and 12 residual failures."""
    print("\n=== 8 D4-Clustered Paired Bootstraps (Arm S, n=60 clusters, seed=42) ===")
    frozen_bs = _load_json(V3_DIR / "runs" / "sealed_bootstrap_primary_vs_ablation" / "summary.json")[
        "test_id_arm_s_bootstrap"
    ]

    def _pair_bs(sp: str, run_a: str, run_b: str) -> Dict[str, float]:
        g_rows = [r for r in gold_by_split[sp] if r["task_type"] == "generate"]
        pa_rows = read_jsonl(V3_DIR / "runs" / run_a / "predictions.jsonl")
        pb_rows = read_jsonl(V3_DIR / "runs" / run_b / "predictions.jsonl")
        pa = {p["sample_id"]: p for p in pa_rows if p["arm"] == "arm_s"}
        pb = {p["sample_id"]: p for p in pb_rows if p["arm"] == "arm_s"}
        sa = [
            {
                "sample_id": r["sample_id"],
                "canonical_env_hash": r["canonical_env_hash"],
                "ok": int(execute(TaskView.from_dict(r["task"]), pa[r["sample_id"]]["final_actions"]).valid),
            }
            for r in g_rows
        ]
        sb = [
            {
                "sample_id": r["sample_id"],
                "canonical_env_hash": r["canonical_env_hash"],
                "ok": int(execute(TaskView.from_dict(r["task"]), pb[r["sample_id"]]["final_actions"]).valid),
            }
            for r in g_rows
        ]
        return cluster_paired_bootstrap(sa, sb, lambda xs: sum(x["ok"] for x in xs) / len(xs), seed=42)

    for sp in SEALED_SPLITS:
        b_abl = _pair_bs(sp, f"sealed_primary_full_{sp}", f"sealed_primary_ablation_{sp}")
        b_e1 = _pair_bs(sp, f"sealed_primary_full_{sp}", f"sealed_e1_t5_base_{sp}")
        if sp == "test_id":
            _require(abs(b_abl["diff"] - frozen_bs["diff"]) < 1e-12, "Frozen test_id bootstrap diff mismatch")
            _require(abs(b_abl["ci95_low"] - frozen_bs["ci95_low"]) < 1e-12, "Frozen bootstrap CI low mismatch")
            _require(abs(b_abl["ci95_high"] - frozen_bs["ci95_high"]) < 1e-12, "Frozen bootstrap CI high mismatch")
        _require(b_abl["ci95_low"] > 0.0 and b_e1["ci95_low"] > 0.0, f"Non-positive CI low on {sp}")
        tag = "[frozen]" if sp == "test_id" else "[post-hoc]"
        print(
            f"  {sp:<10} {tag:<10} | Full-Abl: {b_abl['diff']*100:+6.2f}pp "
            f"[{b_abl['ci95_low']*100:+6.2f}, {b_abl['ci95_high']*100:+6.2f}] | "
            f"Full-E1: {b_e1['diff']*100:+6.2f}pp [{b_e1['ci95_low']*100:+6.2f}, {b_e1['ci95_high']*100:+6.2f}]"
        )

    valid_scores: List[float] = []
    invalid_scores: List[float] = []
    same_disp_coll = same_disp_oob = residual_fails = oracle_missed = 0
    for sp in SEALED_SPLITS:
        g_map = {r["sample_id"]: r for r in gold_by_split[sp] if r["task_type"] == "generate"}
        preds = [
            p
            for p in read_jsonl(V3_DIR / "runs" / f"sealed_primary_full_{sp}" / "predictions.jsonl")
            if p["arm"] == "arm_s"
        ]
        for p in preds:
            tv = TaskView.from_dict(g_map[p["sample_id"]]["task"])
            final_ok = execute(tv, p["final_actions"]).valid
            any_ok = any(execute(tv, c).valid for c in p["candidate_pool"])
            if not final_ok:
                residual_fails += 1
                if any_ok:
                    oracle_missed += 1
            for cand, sc in zip(p["candidate_pool"], p["candidate_scores"]):
                er = execute(tv, cand)
                if er.valid:
                    valid_scores.append(float(sc))
                else:
                    invalid_scores.append(float(sc))
                    if cand and all(a in MOVES for a in cand):
                        dr = sum(MOVES[a][0] for a in cand)
                        dc = sum(MOVES[a][1] for a in cand)
                        if dr == tv.goal[0] - tv.start[0] and dc == tv.goal[1] - tv.start[1]:
                            if er.reason == "collision":
                                same_disp_coll += 1
                            elif er.reason == "out_of_bounds":
                                same_disp_oob += 1

    _require(len(valid_scores) == 228 and len(invalid_scores) == 248, "Unexpected 476 Arm S candidate split")
    _require(min(valid_scores) >= 0.9995 and max(invalid_scores) <= 1e-4, "Arm S valid/invalid separation drifted")
    _require(same_disp_coll == 104 and same_disp_oob == 9, "Unexpected same-displacement collision/OOB counts")
    _require(residual_fails == 12 and oracle_missed == 0, "Unexpected residual failure or selection-loss counts")
    print("\n=== Anti-Shortcut & Residual Failure Audit (Primary Full, 240 tasks / 476 candidates) ===")
    print(
        f"  Valid {len(valid_scores)} min P={min(valid_scores):.6f} | "
        f"Invalid {len(invalid_scores)} max P={max(invalid_scores):.8f}"
    )
    print(f"  Same-displacement collisions={same_disp_coll}, OOB={same_disp_oob} (100% rejected)")
    print(f"  Residual failures={residual_fails}/240 (selection_loss={oracle_missed})")


def _audit_ledger_readonly() -> Dict[str, Any]:
    """Read-only audit of artifacts/v3/cost_ledger.jsonl without touching disk."""
    ledger_path = V3_DIR / "cost_ledger.jsonl"
    _require(ledger_path.is_file(), f"Missing compute ledger: {ledger_path}")
    rows = read_jsonl(ledger_path)
    _require(len(rows) == 84, f"Expected 84 ledger entries, got {len(rows)}")
    first = rows[0]
    _require(
        first.get("entry_type") == "historical_opening_balance"
        and math.isclose(float(first.get("gpu_hours", 0.0)), EXPECTED_STAGE1_GPU_HOURS, rel_tol=0.0, abs_tol=1e-9),
        "Invalid Stage-1 opening balance row",
    )
    gpu_entries = cpu_entries = 0
    gpu_wall = cpu_wall = v3_gpuh = 0.0
    for idx, r in enumerate(rows):
        w = float(r.get("wall_sec", 0.0))
        gh = float(r.get("gpu_hours", 0.0))
        if r.get("device_type") == "cpu":
            cpu_entries += 1
            cpu_wall += w
            _require(gh == 0.0, f"CPU row #{idx+1} has nonzero gpu_hours")
        else:
            gpu_entries += 1
            gpu_wall += w
            if idx > 0:
                v3_gpuh += gh
    total_gpuh = EXPECTED_STAGE1_GPU_HOURS + v3_gpuh
    _require(total_gpuh < PROJECT_GPU_CAP, f"GPU cap exceeded: {total_gpuh:.6f} >= {PROJECT_GPU_CAP}")
    return {
        "entries": len(rows),
        "gpu_entries": gpu_entries,
        "cpu_entries": cpu_entries,
        "gpu_wall_sec": gpu_wall,
        "cpu_wall_sec": cpu_wall,
        "v3_gpuh": v3_gpuh,
        "cumulative_gpuh": total_gpuh,
    }


def cmd_audit_all(strict: bool = False) -> None:
    """Execute complete pure-CPU read-only verification of all Gate 4 frozen evidence."""
    prov = _check_provenance_and_ast(strict=strict)
    sel = _check_primary_selection_and_union()
    d4 = _check_d4_and_ood()
    print("=== Provenance, AST Parity, Dev Selection, Budget Union & D4 Isolation PASS ===")
    print(
        f"  Frozen commit: {prov['frozen_commit']} | Code SHA: {prov['code_sha256_prefix']}... | "
        f"AST: {prov['ast_status']} | Checkpoints: {prov['verified_ckpts']}/{prov['total_ckpts']}"
    )
    if prov["verified_ckpts"] < prov["total_ckpts"]:
        miss = prov["total_ckpts"] - prov["verified_ckpts"]
        print(f"  [Hint] {miss} checkpoint(s) not downloaded locally; run: python reproduce.py --download-weights all")
    print(
        f"  Dev primary: {sel['primary_run_id']} ({sel['primary_composite']:.6f}) | "
        f"Stage-2 union: {sel['stage2_union_count']}/4000 across {sel['stage2_registry_runs']} runs "
        f"(formal P+V={sel['formal_train_count']})"
    )
    print(
        f"  D4 sampled groups: {d4['sampled_d4']} | Pairwise 0-overlap: {d4['pairwise_zero_overlap']} | "
        f"OOD ref-relative 1-edit degen: {d4['ood_ref_single_edit_degen']}"
    )
    _, gold_by_split = _audit_16_runs()
    _audit_bootstraps_and_antishortcut(gold_by_split)
    led = _audit_ledger_readonly()
    print("\n=== Read-Only Compute Ledger Audit ===")
    print(
        f"  Entries={led['entries']} ({led['gpu_entries']} GPU, {led['cpu_entries']} CPU) | "
        f"GPU wall={led['gpu_wall_sec']:.3f}s | CPU wall={led['cpu_wall_sec']:.3f}s | "
        f"V3={led['v3_gpuh']:.6f}h | Cumulative={led['cumulative_gpuh']:.6f}/{PROJECT_GPU_CAP:.1f} GPU-h"
    )


def _ascii_grid(tv: TaskView) -> str:
    rows = []
    for r in range(tv.height):
        line = []
        for c in range(tv.width):
            if (r, c) == tv.start:
                line.append("S")
            elif (r, c) == tv.goal:
                line.append("G")
            else:
                line.append("#" if tv.cells[r][c] == 1 else ".")
        rows.append("  " + " ".join(line))
    return "\n".join(rows)


def cmd_trace(run_id: str, sample_id: str, arm: str | None = None) -> None:
    """Read-only case inspector for rapid Code Interview Q2/Q3 result tracing."""
    run_dir = V3_DIR / "runs" / run_id
    summary = _load_json(run_dir / "summary.json")
    split = str(summary["split"])
    gold_rows = read_jsonl(V3_DIR / "data" / f"{split}.jsonl")
    gold = next((r for r in gold_rows if r["sample_id"] == sample_id), None)
    _require(gold is not None, f"Sample {sample_id} not found in split {split}")
    preds = [
        p
        for p in read_jsonl(run_dir / "predictions.jsonl")
        if p["sample_id"] == sample_id and (arm is None or p.get("arm") == arm)
    ]
    _require(bool(preds), f"No predictions found for run={run_id}, sample={sample_id}, arm={arm}")

    tv = TaskView.from_dict(gold["task"])
    print(f"=== Trace [{run_id} | split={split} | sample={sample_id} | type={gold['task_type']}] ===")
    print(f"Grid ({tv.height}x{tv.width}, start={tv.start}, goal={tv.goal}, L*={gold.get('shortest_length')}):")
    print(_ascii_grid(tv))
    if gold.get("reference_actions") is not None:
        print(f"Reference shortest path: {' '.join(gold['reference_actions'])}")
    if gold.get("candidate_actions") is not None:
        er_in = execute(tv, gold["candidate_actions"])
        print(
            f"Input candidate: {' '.join(gold['candidate_actions'])} | "
            f"gold_exec(valid={er_in.valid}, step={er_in.step}, reason={er_in.reason})"
        )
    for p in preds:
        print(f"\n--- arm={p['arm']} ---")
        if p["arm"] == "verify":
            print(f"  verdict_str={p.get('verdict_str')} | valid={p.get('valid')} | p_valid={p.get('p_valid'):.6f}")
        else:
            if "initial_actions" in p:
                print(f"  initial: {' '.join(p['initial_actions'])} (score={p.get('initial_score')})")
            final_acts = p.get("final_actions", [])
            er = execute(tv, final_acts)
            print(
                f"  final:   {' '.join(final_acts)} | exec(valid={er.valid}, feas={er.feasible}, "
                f"step={er.step}, reason={er.reason}, L={len(final_acts)})"
            )
            if "candidate_pool" in p:
                scores = p.get("candidate_scores") or [None] * len(p["candidate_pool"])
                print(f"  rounds_used={p.get('rounds_used')} | pool_size={len(p['candidate_pool'])}")
                for i, (cand, sc) in enumerate(zip(p["candidate_pool"], scores)):
                    cer = execute(tv, cand)
                    sc_s = f"{sc:.6f}" if isinstance(sc, (int, float)) else "N/A"
                    print(
                        f"    cand#{i}: P={sc_s} | valid={cer.valid} ({cer.reason}@{cer.step}) | {' '.join(cand)}"
                    )


def cmd_demo_case(split: str, sample_id: str | None) -> None:
    """Run live frozen Primary Full inference on one unseen task and assert action-for-action match."""
    import torch
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
    from v3.cpat import generate_cpat_candidates
    from v3.engine import _enc_planner_one, run_arm_s_one
    from v3.model import GroundedSurvivalVerifier, SpatialPlanner
    from v3.prompts import CANVAS_SIZE, choose_shift, encode_prompt_with_spans, render_prompt

    fm = _load_json(V3_DIR / "freeze_manifest.json")
    pf_cfg = next(s for s in fm["systems"] if s["tag"] == "primary_full")
    p_path = ROOT / pf_cfg["planner_dir"] / "checkpoint.pt"
    v_path = ROOT / pf_cfg["verifier_dir"] / "checkpoint.pt"
    if not p_path.is_file() or not v_path.is_file():
        print("[Missing checkpoints] Local Primary Full weights not found.")
        print("Download & verify with: python reproduce.py --download-weights primary")
        sys.exit(1)
    _require(file_sha256(p_path) == pf_cfg["planner_ckpt_sha256"], "Planner checkpoint SHA-256 mismatch")
    _require(file_sha256(v_path) == pf_cfg["verifier_ckpt_sha256"], "Verifier checkpoint SHA-256 mismatch")

    cfg = _load_json(ROOT / "configs" / "v3.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gold = [r for r in read_jsonl(V3_DIR / "data" / f"{split}.jsonl") if r["task_type"] == "generate"]
    preds = read_jsonl(V3_DIR / "runs" / f"sealed_primary_full_{split}" / "predictions.jsonl")
    dg_map = {p["sample_id"]: p for p in preds if p["arm"] == "direct_g"}
    as_map = {p["sample_id"]: p for p in preds if p["arm"] == "arm_s"}

    chosen = None
    if sample_id:
        chosen = next(r for r in gold if r["sample_id"] == sample_id)
    else:
        for r in gold:
            tv = TaskView.from_dict(r["task"])
            g_ok = execute(tv, dg_map[r["sample_id"]]["final_actions"]).valid
            s_ok = execute(tv, as_map[r["sample_id"]]["final_actions"]).valid
            is_d6 = abs(tv.goal[0] - tv.start[0]) == 6 or abs(tv.goal[1] - tv.start[1]) == 6
            if (not g_ok) and s_ok and (split != "test_7x7" or is_d6):
                chosen = r
                break
        if chosen is None:
            chosen = gold[0]

    sid = chosen["sample_id"]
    tv = TaskView.from_dict(chosen["task"])
    print(f"=== Live Inference Walkthrough [{split} | {sid}] (device={dev}) ===")
    print(f"Grid ({tv.height}x{tv.width}, start={tv.start}, goal={tv.goal}, L*={chosen['shortest_length']}):")
    print(_ascii_grid(tv))
    prompt_txt, _, _ = render_prompt(tv, "generate", repr_mode="alpha_unary")
    print(f"\n[1] alpha_unary digit-free prompt:\n  {prompt_txt}")

    p_ckpt = torch.load(p_path, map_location="cpu", weights_only=False)
    v_ckpt = torch.load(v_path, map_location="cpu", weights_only=False)
    rev = cfg["pinned_revisions"]["google-t5/t5-base"]
    try:
        tok = AutoTokenizer.from_pretrained("google-t5/t5-base", local_files_only=True, revision=rev)
        hf_cfg = AutoConfig.from_pretrained("google-t5/t5-base", local_files_only=True, revision=rev)
    except OSError:
        tok = AutoTokenizer.from_pretrained("google-t5/t5-base", local_files_only=False, revision=rev)
        hf_cfg = AutoConfig.from_pretrained("google-t5/t5-base", local_files_only=False, revision=rev)
    planner = SpatialPlanner(AutoModelForSeq2SeqLM.from_config(hf_cfg), use_2d_pos=False, use_affordance=False)
    planner.load_state_dict(p_ckpt["state_dict"])
    planner.to(dev).eval()
    verifier = GroundedSurvivalVerifier(AutoModelForSeq2SeqLM.from_config(hf_cfg), arch="grounded_survival")
    verifier.load_state_dict(v_ckpt["state_dict"])
    verifier.log_temperature.data.fill_(math.log(float(pf_cfg["temperature"])))
    verifier.to(dev).eval()

    ids, mask, cpos = _enc_planner_one(tok, tv, "generate", "alpha_unary", dev)
    init_acts = generate_cpat_candidates(planner, tok, ids, mask, cpos)[0][0]
    er_g = execute(tv, init_acts)
    print(
        f"\n[2] Direct G output: {' '.join(init_acts)} | "
        f"offline exec: valid={er_g.valid}, step={er_g.step}, reason={er_g.reason}"
    )

    sh = choose_shift("eval", tv.height, tv.width, split_mode="eval")
    enc = encode_prompt_with_spans(tok, tv, "verify", repr_mode="beta", shift=sh, candidate=init_acts)
    with torch.no_grad():
        out = verifier.forward(
            torch.tensor([enc.input_ids], device=dev),
            torch.tensor([enc.attention_mask], device=dev),
            torch.tensor([enc.canvas_positions], device=dev),
            torch.tensor([enc.action_positions], device=dev),
            torch.ones((1, len(init_acts)), dtype=torch.bool, device=dev),
            torch.tensor([enc.start_cell_idx], device=dev),
            torch.tensor([enc.goal_cell_idx], device=dev),
            apply_temperature=True,
        )
        vp = verifier.decode_predictions(out, [len(init_acts)])[0]
        attn = out["attn_logits"][0].argmax(dim=-1).tolist()
    coords = [f"({idx // CANVAS_SIZE - sh[0]},{idx % CANVAS_SIZE - sh[1]})" if idx < 81 else "OUT" for idx in attn]
    print(f"\n[3] 2D-NTM Verifier per-step tracked cells: {' -> '.join(coords)}")
    print(f"    Neural verdict: {vp.verdict_str} | P(valid)={vp.p_valid:.6f}")

    s_res = run_arm_s_one(
        planner,
        verifier,
        tok,
        tok,
        tv,
        init_acts,
        dev,
        repr_mode="alpha_unary",
        max_rounds=int(pf_cfg["k_rounds"]),
        use_r_prompt=True,
        use_reciprocal_plan=bool(pf_cfg["reciprocal_plan"]),
        use_reciprocal_verify=bool(pf_cfg["reciprocal_verify"]),
        skip_thresh=float(pf_cfg["skip_thresh"]),
        abs_thresh=float(pf_cfg["abs_thresh"]),
        delta_thresh=float(pf_cfg["delta_thresh"]),
        soft_lambda=float(pf_cfg["soft_lambda"]),
        search_protocol=str(pf_cfg["search_protocol"]),
    )
    er_s = execute(tv, s_res["final_actions"])
    print(
        f"\n[4] Arm S Zero-Executor Repair (pool={len(s_res['candidate_pool'])}, "
        f"latency={s_res['repair_latency_ms']:.1f}ms):"
    )
    for idx, (c, sc) in enumerate(zip(s_res["candidate_pool"], s_res["candidate_scores"])):
        print(f"    cand#{idx}: P(valid)={sc:.6f} | {' '.join(c)}")
    print(
        f"    Selected: {' '.join(s_res['final_actions'])} | "
        f"offline exec valid={er_s.valid} (L={len(s_res['final_actions'])}, L*={chosen['shortest_length']})"
    )
    _require(init_acts == dg_map[sid]["final_actions"], "Live Direct G != frozen predictions.jsonl")
    _require(s_res["final_actions"] == as_map[sid]["final_actions"], "Live Arm S != frozen predictions.jsonl")
    print("    [VERIFIED] Live output matches frozen Gate 4 predictions.jsonl action-for-action!")


def main() -> None:
    ap = argparse.ArgumentParser(description="AIAA 4051 Project 6 weight fetcher, read-only audit, tracer & live demo")
    ap.add_argument("--download-weights", choices=("primary", "all"), default=None)
    ap.add_argument("--audit-all", action="store_true", help="Pure-CPU read-only verification of all Gate 4 artifacts")
    ap.add_argument("--strict", action="store_true", help="Require git anchor and all 9 local checkpoints")
    ap.add_argument("--trace", action="store_true", help="Inspect one frozen prediction record in read-only mode")
    ap.add_argument("--run-id", type=str, default=None, help="Run directory name under artifacts/v3/runs/ for --trace")
    ap.add_argument(
        "--arm", type=str, default=None, help="Optional arm filter (direct_g/arm_e/arm_s/verify/ctrl_repair)"
    )
    ap.add_argument("--demo-case", choices=SEALED_SPLITS, default=None, help="Run live inference demo on one task")
    ap.add_argument("--sample-id", type=str, default=None, help="Sample ID for --trace or --demo-case")
    args = ap.parse_args()
    if not any((args.download_weights, args.audit_all, args.trace, args.demo_case)):
        args.audit_all = True
    if args.download_weights is not None:
        cmd_download_weights(args.download_weights)
    if args.audit_all:
        cmd_audit_all(strict=args.strict)
    if args.trace:
        _require(bool(args.run_id and args.sample_id), "--trace requires --run-id and --sample-id")
        cmd_trace(args.run_id, args.sample_id, arm=args.arm)
    if args.demo_case is not None:
        cmd_demo_case(args.demo_case, args.sample_id)


if __name__ == "__main__":
    main()
