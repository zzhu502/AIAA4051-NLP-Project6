"""Pure-stdlib PPNL importer, D4-isolated splitter, strict 4k mother-pool builder,
cross-run training union registry, replay verifier, and atomic sealed-test lock.

Zero third-party dependencies.
CRITICAL ANTI-LEAKAGE CONTRACT (P0-01/P0-02):
  - Pre-lock `build_explore_v3_dataset()` reads ONLY `1_train_set_6x6_samples.json`
    (0 reads / 0 hashes of dev/test_seen/test_unseen/dense/7x7 files!).
  - Post-lock `build_sealed_v3_test_splits()` requires an active `SealedTestAuthorization`
    returned exclusively by `acquire_sealed_test_lock()` in the same one-shot session.
"""

from __future__ import annotations

# =============================================================================
# 模块 7（v3/data.py）：PPNL 数据导入、D4 布局隔离、4,000 冻结母集与原子封存锁
# 核心防泄漏契约：
#   1. 锁前 build_explore_v3_dataset() 仅读取 1_train_set_6x6_samples.json（零接触其他官方文件）
#   2. 跨实验训练并集守卫 audit_and_register_training_run()：真实网格重算哈希，确保跨 run 并集 <= 4,000
#   3. propose_double_error()：严格排除相对指定参考路径可单步编辑到达的退化候选（0/100 退化）
#   4. acquire_sealed_test_lock()：O_CREAT|O_EXCL 原子建锁 + 进程内令牌校验，确保封存集仅开箱一次
# =============================================================================

import json
import os
import random
import secrets
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .grid import (
    CANONICAL_ACTIONS, ContractError, DEFAULT_PROJECT_ROOT, ExecutionResult, INVERSE_MOVE,
    MAX_CANDIDATE_OVERHEAD, MOVES, OFFICIAL_PPNL_COMMIT, SCHEMA_VERSION, TaskView,
    UNKNOWN_ACTION_TOKEN, VALID_EDIT_TYPES, VALID_REASONS, assert_v3_output_path,
    audit_upstream_parity, classify_rf_stratum, compute_d4_canonical_env_hash,
    compute_raw_env_hash, execute, file_sha256, min_turn_shortest_path,
    row_first_manhattan, sha256_canon, shortest_path,
)

EXPLORE_SOURCE_FILE = "1_train_set_6x6_samples.json"
SEALED_6X6_FILES: Tuple[Tuple[str, str], ...] = (
    ("1dev_set_6x6_samples.json", "dev_orig"),
    ("1_goals_test_seen_6x6_samples.json", "test_seen"),
    ("1goals_unseen_6x6_samples.json", "test_unseen"),
)
SEALED_DENSE_FILE = "1_goals_test_unseen_6x6more_obstacles_samples.json"
SEALED_7X7_FILE = "1_goals_test_unseen_7x7_samples.json"

ALLOWED_SPLITS_BY_MODE: Dict[str, AbstractSet[str]] = {
    "explore": frozenset({"train", "dev"}),
    "test_once": frozenset({"train", "dev", "test_id", "test_ood", "test_dense", "test_7x7"}),
}
REASON_EDITS: Dict[str, Tuple[str, ...]] = {
    "collision": ("substitute", "delete", "insert"),
    "out_of_bounds": ("substitute", "insert"),
    "illegal_action": ("substitute", "insert"),
    "goal_not_reached": ("substitute", "delete", "insert", "truncate"),
}


@dataclass(frozen=True)
class RawTask:
    task_id: str
    raw_env_hash: str
    canonical_env_hash: str
    task: TaskView
    anchor_actions: Tuple[str, ...]
    shortest_length: int
    obstacle_count: int
    rf_stratum: str


@dataclass(frozen=True)
class SealedTestAuthorization:
    """In-memory session token issued exclusively by atomic acquire_sealed_test_lock()."""

    lock_path: Path
    session_token: str
    freeze_manifest_sha256: str


PROTECTED_V3_FILENAMES = frozenset({
    "cost_ledger.jsonl",
    "training_union_registry.jsonl",
    "sealed_test_opened.lock",
    "train_budget_manifest.json",
    "dataset_manifest.json",
    "primary_selection.json",
})
_ISSUED_SESSION_TOKENS: Dict[str, Tuple[Path, str]] = {}


def canonical_lock_path(project_root: Optional[Path] = None) -> Path:
    root = (DEFAULT_PROJECT_ROOT if project_root is None else Path(project_root)).resolve()
    return (root / "artifacts" / "v3" / "sealed_test_opened.lock").resolve()


def write_jsonl(
    path: Path, rows: Sequence[Mapping[str, Any]], *, project_root: Optional[Path] = None
) -> None:
    p = assert_v3_output_path(path, project_root=project_root)
    if p.name in PROTECTED_V3_FILENAMES:
        raise ContractError(f"Refusing to overwrite protected V3 file via write_jsonl: {p.name}")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_sealed_authorization(
    auth: Optional[SealedTestAuthorization], *, project_root: Optional[Path] = None
) -> None:
    """Reject missing, forged, or mismatched lock files before any sealed test I/O."""
    if not isinstance(auth, SealedTestAuthorization):
        raise ContractError("Sealed test access requires a valid SealedTestAuthorization.")
    expected = canonical_lock_path(project_root)
    issued = _ISSUED_SESSION_TOKENS.get(auth.session_token)
    if issued != (expected, auth.freeze_manifest_sha256):
        raise ContractError("Forged or unissued SealedTestAuthorization token rejected.")
    if auth.lock_path.resolve() != expected or not expected.is_file():
        raise ContractError(f"Lock path mismatch or missing canonical lock: {expected}")
    payload = json.loads(expected.read_text(encoding="utf-8"))
    tok_sha = sha256_canon(auth.session_token)
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("session_token_sha256") != tok_sha
        or payload.get("freeze_manifest_sha256") != auth.freeze_manifest_sha256
    ):
        raise ContractError("Sealed test lock payload failed cryptographic session verification.")


# 原子创建一次性封存测试锁（O_CREAT|O_EXCL）：仅首次调用成功并签发进程内授权令牌，拒绝重复开箱
def acquire_sealed_test_lock(
    freeze_manifest_path: Path | str,
    freeze_payload: Mapping[str, Any],
    *,
    project_root: Optional[Path] = None,
) -> SealedTestAuthorization:
    """Atomically create canonical O_CREAT|O_EXCL sealed lock after validating payload."""
    systems = freeze_payload.get("systems") if isinstance(freeze_payload, Mapping) else None
    if not isinstance(systems, list) or len(systems) < 3 or not freeze_payload.get("primary_selection_sha256"):
        raise ContractError("acquire_sealed_test_lock requires a valid non-empty freeze manifest payload.")
    p = assert_v3_output_path(canonical_lock_path(project_root), project_root=project_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    fm_sha = sha256_canon(dict(freeze_payload))
    token = secrets.token_hex(16)
    body = {
        "schema_version": SCHEMA_VERSION,
        "freeze_manifest": str(freeze_manifest_path),
        "freeze_manifest_sha256": fm_sha,
        "session_token_sha256": sha256_canon(token),
    }
    try:
        fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise ContractError(f"Sealed test lock already exists (one-shot violation): {p}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(body, f, indent=2, ensure_ascii=False)
    _ISSUED_SESSION_TOKENS[token] = (p.resolve(), fm_sha)
    return SealedTestAuthorization(lock_path=p, session_token=token, freeze_manifest_sha256=fm_sha)


def load_split(
    data_dir: Path | str,
    split: str,
    *,
    mode: str,
    auth: Optional[SealedTestAuthorization] = None,
    project_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Enforce mode read whitelist and verified sealed authorization on test splits."""
    if mode not in ALLOWED_SPLITS_BY_MODE or split not in ALLOWED_SPLITS_BY_MODE[mode]:
        raise ContractError(f"Split {split!r} forbidden in mode {mode!r} (anti-leakage guard).")
    if split.startswith("test_"):
        verify_sealed_authorization(auth, project_root=project_root)
    return read_jsonl(Path(data_dir) / f"{split}.jsonl")


def import_ppnl_files(
    file_specs: Sequence[Tuple[Path | str, str]], *, grid_size: int = 6, min_len: int = 3
) -> Tuple[Dict[str, List[RawTask]], Dict[str, Any]]:
    """Import single-goal PPNL JSONs of size grid_size x grid_size grouped by D4 hash."""
    tasks_by_key: Dict[str, RawTask] = {}
    file_hashes: Dict[str, str] = {}
    raw_envs: Set[str] = set()
    counts: Dict[str, int] = defaultdict(int)
    for fpath_raw, _ in file_specs:
        fp = Path(fpath_raw)
        if not fp.is_file():
            raise ContractError(f"Missing PPNL file: {fp}")
        file_hashes[fp.name] = file_sha256(fp)
        for rec in json.loads(fp.read_text(encoding="utf-8")):
            counts["raw"] += 1
            world = rec.get("world")
            if not isinstance(world, list) or len(world) != grid_size:
                counts["bad_shape"] += 1
                continue
            if any(not isinstance(r, list) or len(r) != grid_size for r in world):
                counts["bad_shape"] += 1
                continue
            starts, goals, rows, obs, bad = [], [], [], 0, False
            for r, row in enumerate(world):
                clean = []
                for c, v in enumerate(row):
                    if v not in (0, 1, 2, 3):
                        bad = True
                        break
                    obs += int(v == 1)
                    if v == 2:
                        starts.append((r, c))
                    elif v == 3:
                        goals.append((r, c))
                    clean.append(1 if v == 1 else 0)
                rows.append(tuple(clean))
            if bad or len(starts) != 1 or len(goals) != 1 or starts[0] == goals[0]:
                counts["invalid_world"] += 1
                continue
            tv = TaskView(grid_size, grid_size, tuple(rows), starts[0], goals[0])
            sp = shortest_path(tv)
            if sp is None or len(sp) < min_len:
                counts["unreach_or_short"] += 1
                continue
            raw_h = compute_raw_env_hash(tv.cells)
            d4_h = compute_d4_canonical_env_hash(tv.cells)
            raw_envs.add(raw_h)
            tkey = sha256_canon({"env": raw_h, "s": tv.start, "g": tv.goal})
            if tkey in tasks_by_key:
                counts["dup_merged"] += 1
                continue
            rf = classify_rf_stratum(tv, len(sp))
            anchor = row_first_manhattan(tv) if rf == "rf_valid" else (min_turn_shortest_path(tv) or sp)
            tid = f"g{grid_size}_{d4_h[:8]}_{tkey[:8]}"
            tasks_by_key[tkey] = RawTask(tid, raw_h, d4_h, tv, tuple(anchor), len(sp), obs, rf)
            counts["accepted"] += 1
    by_d4: Dict[str, List[RawTask]] = defaultdict(list)
    for rt in sorted(tasks_by_key.values(), key=lambda x: (x.canonical_env_hash, x.task_id)):
        by_d4[rt.canonical_env_hash].append(rt)
    meta = {
        "commit": OFFICIAL_PPNL_COMMIT,
        "grid_size": grid_size,
        "raw_env_count": len(raw_envs),
        "d4_group_count": len(by_d4),
        "file_sha256": file_hashes,
        "counts": dict(counts),
    }
    return dict(by_d4), meta


def _validate_single_edit(base_len: int, edit: Mapping[str, Any]) -> None:
    et = edit.get("edit_type")
    anc = edit.get("anchor")
    if not isinstance(anc, int) or isinstance(anc, bool):
        raise ContractError(f"Edit anchor must be int, got {anc!r}")
    if et == "substitute":
        if not (1 <= anc <= base_len) or not edit.get("new_token"):
            raise ContractError(f"Invalid substitute edit: {edit}")
    elif et == "delete":
        if not (1 <= anc <= base_len):
            raise ContractError(f"Invalid delete anchor {anc} for L={base_len}")
    elif et == "insert":
        if not (1 <= anc <= base_len + 1) or not edit.get("new_token"):
            raise ContractError(f"Invalid insert edit: {edit}")
    elif et == "truncate":
        if not (2 <= anc <= base_len):
            raise ContractError(f"Invalid truncate anchor {anc} for L={base_len}")
    elif et == "adjacent_swap":
        if not (1 <= anc <= base_len - 1):
            raise ContractError(f"Invalid adjacent_swap anchor {anc} for L={base_len}")
    else:
        raise ContractError(f"Unknown edit_type {et!r}")


def replay_edits(base: Sequence[str], edits: Sequence[Mapping[str, Any]]) -> List[str]:
    """Deterministically replay 1 or 2 validated edits in descending 1-based anchor order."""
    if len(edits) not in (1, 2):
        raise ContractError(f"Expected 1 or 2 edits, got {len(edits)}")
    for e in edits:
        _validate_single_edit(len(base), e)
    if len(edits) == 2:
        if any(e["edit_type"] == "adjacent_swap" for e in edits):
            raise ContractError("Double edit does not allow adjacent_swap.")
        a1, a2 = int(edits[0]["anchor"]), int(edits[1]["anchor"])
        truncs = [e for e in edits if e["edit_type"] == "truncate"]
        if abs(a1 - a2) < 2 or len(truncs) > 1:
            raise ContractError("Double edit violates |a1-a2|>=2 or single-truncate rule.")
        if truncs:
            other = edits[1] if truncs[0] is edits[0] else edits[0]
            if int(other["anchor"]) >= int(truncs[0]["anchor"]):
                raise ContractError("Non-truncate edit must precede truncate anchor.")
    route = list(base)
    for e in sorted(edits, key=lambda x: int(x["anchor"]), reverse=True):
        idx, et, tok = int(e["anchor"]) - 1, e["edit_type"], e.get("new_token")
        if et == "substitute":
            route[idx] = str(tok)
        elif et == "delete":
            del route[idx]
        elif et == "insert":
            route.insert(idx, str(tok))
        elif et == "truncate":
            route = route[:idx]
        elif et == "adjacent_swap":
            route[idx], route[idx + 1] = route[idx + 1], route[idx]
    return route


def verify_perturbation_replay(
    task: TaskView, base: Sequence[str], cand: Sequence[str], edits: Sequence[Mapping[str, Any]]
) -> None:
    """Audit that replaying edits reproduces cand, each solo edit fails, and 1 <= len <= L*+2."""
    replayed = replay_edits(base, edits)
    if replayed != list(cand) or not (1 <= len(replayed) <= len(base) + MAX_CANDIDATE_OVERHEAD):
        raise ContractError(f"Replay or length mismatch: {replayed} vs {list(cand)}")
    for op in edits:
        if execute(task, replay_edits(base, [op])).valid:
            raise ContractError(f"Solo edit unexpectedly valid: {op}")
    if execute(task, replayed).valid:
        raise ContractError("Combined perturbed route unexpectedly valid.")


def build_round_trip(task: TaskView, base: Sequence[str], rng: random.Random) -> Optional[List[str]]:
    res = execute(task, base)
    if not res.valid:
        return None
    anchors = list(range(1, len(base) + 2))
    rng.shuffle(anchors)
    for anc in anchors:
        r, c = res.trace[anc - 1]
        mvs = list(CANONICAL_ACTIONS)
        rng.shuffle(mvs)
        for mv in mvs:
            nr, nc = r + MOVES[mv][0], c + MOVES[mv][1]
            if 0 <= nr < task.height and 0 <= nc < task.width and task.cells[nr][nc] == 0:
                cand = list(base[: anc - 1]) + [mv, INVERSE_MOVE[mv]] + list(base[anc - 1 :])
                if execute(task, cand).valid and len(cand) == len(base) + 2:
                    return cand
    return None


def _sample_edit(base: Sequence[str], etype: str, rng: random.Random, force_unk: bool) -> Dict[str, Any]:
    L = len(base)
    if etype == "substitute":
        anc = rng.randint(1, L)
        pool = [a for a in CANONICAL_ACTIONS if a != base[anc - 1]]
        tok = UNKNOWN_ACTION_TOKEN if force_unk else rng.choice(pool)
        return {"edit_type": "substitute", "anchor": anc, "new_token": tok}
    if etype == "delete":
        return {"edit_type": "delete", "anchor": rng.randint(1, L), "new_token": None}
    if etype == "insert":
        tok = UNKNOWN_ACTION_TOKEN if force_unk else rng.choice(CANONICAL_ACTIONS)
        return {"edit_type": "insert", "anchor": rng.randint(1, L + 1), "new_token": tok}
    if etype == "truncate":
        return {"edit_type": "truncate", "anchor": rng.randint(2, L), "new_token": None}
    raise ContractError(f"Unknown edit_type {etype!r}")


def propose_single_error(
    task: TaskView, base: Sequence[str], reason: str, rng: random.Random, slot_idx: int
) -> Optional[Tuple[List[str], ExecutionResult, List[Dict[str, Any]]]]:
    et = REASON_EDITS[reason][slot_idx % len(REASON_EDITS[reason])]
    for _ in range(150):
        op = _sample_edit(base, et, rng, force_unk=(reason == "illegal_action"))
        cand = replay_edits(base, [op])
        if not cand or cand == list(base) or len(cand) > len(base) + MAX_CANDIDATE_OVERHEAD:
            continue
        res = execute(task, cand)
        if not res.valid and res.reason == reason:
            return cand, res, [op]
    return None


def _is_single_edit_reachable(base: Sequence[str], cand: Sequence[str]) -> bool:
    """Return True iff `cand` can be produced from `base` via any 1 official edit."""
    n, m = len(base), len(cand)
    if m == 0 or list(base) == list(cand):
        return False
    if m < n and list(cand) == list(base[:m]):  # truncate
        return True
    if m == n:  # substitute
        return sum(a != b for a, b in zip(base, cand)) == 1
    if m == n - 1:  # delete
        p = 0
        while p < m and base[p] == cand[p]:
            p += 1
        s = 0
        while s < m - p and base[n - 1 - s] == cand[m - 1 - s]:
            s += 1
        return (p + s) >= m
    if m == n + 1:  # insert
        p = 0
        while p < n and base[p] == cand[p]:
            p += 1
        s = 0
        while s < n - p and base[n - 1 - s] == cand[m - 1 - s]:
            s += 1
        return (p + s) >= n
    return False


# 真双错构造器：两处编辑间距 >= 2、各自单独致错，且穷举校验相对指定参考路径不可由单次编辑到达
def propose_double_error(
    task: TaskView, base: Sequence[str], reason: str, rng: random.Random, slot_idx: int
) -> Optional[Tuple[List[str], ExecutionResult, List[Dict[str, Any]]]]:
    et_a = REASON_EDITS[reason][slot_idx % len(REASON_EDITS[reason])]
    et_b = VALID_EDIT_TYPES[(slot_idx // len(REASON_EDITS[reason])) % 4]
    if et_a == "truncate" and et_b == "truncate":
        et_b = "substitute"
    for _ in range(300):
        op_a = _sample_edit(base, et_a, rng, force_unk=(reason == "illegal_action"))
        op_b = _sample_edit(base, et_b, rng, force_unk=False)
        if abs(op_a["anchor"] - op_b["anchor"]) < 2:
            continue
        if op_a["edit_type"] == "truncate" and op_b["anchor"] >= op_a["anchor"]:
            continue
        if op_b["edit_type"] == "truncate" and op_a["anchor"] >= op_b["anchor"]:
            continue
        ra, rb = replay_edits(base, [op_a]), replay_edits(base, [op_b])
        if not ra or not rb or execute(task, ra).valid or execute(task, rb).valid:
            continue
        cand = replay_edits(base, [op_a, op_b])
        if not cand or len(cand) > len(base) + MAX_CANDIDATE_OVERHEAD or cand in (list(base), ra, rb):
            continue
        if _is_single_edit_reachable(base, cand):
            continue
        res = execute(task, cand)
        if not res.valid and res.reason == reason:
            return cand, res, [op_a, op_b]
    return None


def compute_record_fingerprint(rec: Mapping[str, Any]) -> str:
    """Recomputable uniqueness fingerprint derived directly from real grid cells."""
    t = rec["task"]
    real_raw_env = compute_raw_env_hash(t["cells"])
    return sha256_canon(
        {
            "task_type": rec["task_type"],
            "raw_env": real_raw_env,
            "s": list(t["start"]),
            "g": list(t["goal"]),
            "cand": None if rec.get("candidate_actions") is None else list(rec["candidate_actions"]),
        }
    )


def compute_record_integrity_digest(rec: Mapping[str, Any]) -> str:
    """Full record digest binding real grid, labels, edits, OOF fold, & swap provenance."""
    t = rec["task"]
    return sha256_canon(
        {
            "task_type": rec["task_type"],
            "raw_env": compute_raw_env_hash(t["cells"]),
            "d4_env": compute_d4_canonical_env_hash(t["cells"]),
            "task": t,
            "reference_actions": rec.get("reference_actions"),
            "candidate_actions": rec.get("candidate_actions"),
            "exec_result": rec.get("exec_result"),
            "edits": rec.get("edits"),
            "valid_kind": rec.get("valid_kind"),
            "is_swap_aug": bool(rec.get("is_swap_aug", False)),
            "twin_pair_id": rec.get("twin_pair_id"),
            "twin_kind": rec.get("twin_kind"),
            "oof_fold": rec.get("oof_fold"),
        }
    )


def _make_record(
    sample_id: str,
    split: str,
    task_type: str,
    rt: RawTask,
    *,
    candidate: Optional[Sequence[str]] = None,
    exec_res: Optional[ExecutionResult] = None,
    edits: Sequence[Dict[str, Any]] = (),
    valid_kind: Optional[str] = None,
    is_swap_aug: bool = False,
    twin_pair_id: Optional[str] = None,
    twin_kind: Optional[str] = None,
    oof_fold: Optional[int] = None,
) -> Dict[str, Any]:
    cand_list = None if candidate is None else list(candidate)
    rec = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "split": split,
        "task_type": task_type,
        "task_id": rt.task_id,
        "raw_env_hash": rt.raw_env_hash,
        "canonical_env_hash": rt.canonical_env_hash,
        "obstacle_count": rt.obstacle_count,
        "shortest_length": rt.shortest_length,
        "rf_stratum": rt.rf_stratum,
        "task": rt.task.to_dict(),
        "reference_actions": list(rt.anchor_actions),
        "candidate_actions": cand_list,
        "exec_result": None if exec_res is None else exec_res.to_dict(),
        "edits": list(edits),
        "valid_kind": valid_kind,
        "is_swap_aug": is_swap_aug,
        "twin_pair_id": twin_pair_id,
        "twin_kind": twin_kind,
        "oof_fold": oof_fold,
    }
    rec["record_fingerprint"] = compute_record_fingerprint(rec)
    return rec


def _stratified_order_d4(by_d4: Mapping[str, List[RawTask]], seed: int) -> List[str]:
    rng, buckets = random.Random(seed), defaultdict(list)
    for d4_h, rts in sorted(by_d4.items()):
        modal_obs = max({r.obstacle_count for r in rts}, key=lambda k: sum(1 for r in rts if r.obstacle_count == k))
        buckets[modal_obs].append(d4_h)
    ordered: List[str] = []
    for k in sorted(buckets):
        rng.shuffle(buckets[k])
        ordered.extend(buckets[k])
    return ordered


def _split_explore_d4_groups(
    by_d4: Mapping[str, List[RawTask]], dev_groups: int, sealed_reserve_groups: int, seed: int
) -> Dict[str, List[str]]:
    """Split train-source D4 groups into disjoint train, dev, and sealed_reserve."""
    ordered = _stratified_order_d4(by_d4, seed)
    need_holdout = dev_groups + sealed_reserve_groups
    if len(ordered) <= need_holdout:
        raise ContractError(f"Not enough D4 groups ({len(ordered)}) for holdout {need_holdout}.")
    step = len(ordered) / need_holdout
    idxs = {min(len(ordered) - 1, int(round(i * step))) for i in range(need_holdout)}
    for i in range(len(ordered)):
        if len(idxs) == need_holdout:
            break
        idxs.add(i)
    hold = [ordered[i] for i in sorted(idxs)]
    if dev_groups == 0:
        dev_keys = []
    elif sealed_reserve_groups == 0:
        dev_keys = list(hold)
    else:
        d_step = len(hold) / dev_groups
        d_idxs = {min(len(hold) - 1, int(round(i * d_step))) for i in range(dev_groups)}
        for i in range(len(hold)):
            if len(d_idxs) == dev_groups:
                break
            d_idxs.add(i)
        dev_keys = [hold[i] for i in sorted(d_idxs)]
    dev_set = set(dev_keys)
    res_keys = [k for k in hold if k not in dev_set]
    if len(dev_keys) != dev_groups or len(res_keys) != sealed_reserve_groups:
        raise ContractError(
            f"Explore D4 split size mismatch: got dev={len(dev_keys)}/{dev_groups}, "
            f"reserve={len(res_keys)}/{sealed_reserve_groups}."
        )
    return {
        "train": [ordered[i] for i in range(len(ordered)) if i not in idxs],
        "dev": dev_keys,
        "sealed_reserve": res_keys,
    }


def _mine_swap_twins(
    tasks: Sequence[RawTask], max_pairs: int, rng: random.Random, fold_of: Mapping[str, int]
) -> List[Tuple[RawTask, RawTask, List[str], ExecutionResult, Dict[str, Any]]]:
    by_sg: Dict[Tuple[Any, ...], List[RawTask]] = defaultdict(list)
    for rt in tasks:
        k = (rt.task.start, rt.task.goal, rt.shortest_length, rt.obstacle_count, fold_of[rt.canonical_env_hash])
        by_sg[k].append(rt)
    order, pairs, used = list(tasks), [], set()
    rng.shuffle(order)
    for rt_i in order:
        if len(pairs) >= max_pairs or rt_i.task_id in used:
            continue
        acts, fi = rt_i.anchor_actions, fold_of[rt_i.canonical_env_hash]
        key = (rt_i.task.start, rt_i.task.goal, rt_i.shortest_length, rt_i.obstacle_count, fi)
        peers = [
            v for v in by_sg.get(key, ())
            if v.canonical_env_hash != rt_i.canonical_env_hash and v.task_id not in used
        ]
        if not peers:
            continue
        for i in range(len(acts) - 1):
            if acts[i] == acts[i + 1]:
                continue
            cand = list(acts)
            cand[i], cand[i + 1] = cand[i + 1], cand[i]
            res = execute(rt_i.task, cand)
            if res.valid or res.reason != "collision":
                continue
            rt_v = next((v for v in peers if execute(v.task, cand).valid), None)
            if rt_v is not None:
                used.update({rt_i.task_id, rt_v.task_id})
                pairs.append((rt_v, rt_i, cand, res, {"edit_type": "adjacent_swap", "anchor": i + 1}))
                break
    return pairs


def _mine_sub_twins(
    tasks: Sequence[RawTask], max_pairs: int, used: Set[str], rng: random.Random, fold_of: Mapping[str, int]
) -> List[Tuple[RawTask, RawTask, List[str], ExecutionResult, ExecutionResult, Dict[str, Any]]]:
    by_key: Dict[Tuple[Any, ...], List[RawTask]] = defaultdict(list)
    for rt in tasks:
        if rt.task_id not in used:
            k = (rt.task.start, rt.task.goal, rt.anchor_actions, rt.obstacle_count, fold_of[rt.canonical_env_hash])
            by_key[k].append(rt)
    keys = [k for k, v in by_key.items() if len({x.canonical_env_hash for x in v}) >= 2]
    rng.shuffle(keys)
    pairs, loc_used = [], set(used)
    for k in keys:
        if len(pairs) >= max_pairs:
            break
        grp = [x for x in by_key[k] if x.task_id not in loc_used]
        if len(grp) < 2:
            continue
        base, found = list(grp[0].anchor_actions), False
        for pos in range(len(base)):
            for alt in CANONICAL_ACTIONS:
                if alt == base[pos] or found:
                    continue
                cand = list(base)
                cand[pos] = alt
                outs = [(g, execute(g.task, cand)) for g in grp if g.task_id not in loc_used]
                outs = [(g, r) for g, r in outs if not r.valid and r.reason in ("collision", "goal_not_reached")]
                for i in range(len(outs)):
                    for j in range(i + 1, len(outs)):
                        (g1, r1), (g2, r2) = outs[i], outs[j]
                        diff_env = g1.canonical_env_hash != g2.canonical_env_hash
                        has_coll = r1.reason == "collision" or r2.reason == "collision"
                        if diff_env and has_coll and (r1.reason, r1.step) != (r2.reason, r2.step):
                            op = {"edit_type": "substitute", "anchor": pos + 1, "new_token": alt}
                            pairs.append((g1, g2, cand, r1, r2, op))
                            loc_used.update({g1.task_id, g2.task_id})
                            found = True
                            break
                    if found:
                        break
    return pairs


def _fill_error_slots(
    rows: List[Dict[str, Any]],
    seen_fp: Set[str],
    pool: List[RawTask],
    quotas: Mapping[str, int],
    *,
    split: str,
    task_type: str,
    prefix: str,
    start_idx: int,
    proposer: Callable[..., Any],
    rng: random.Random,
    fold_of: Optional[Mapping[str, int]] = None,
    counts: Optional[Dict[str, int]] = None,
) -> int:
    idx, cur = start_idx, defaultdict(int, counts or {})
    for reason in VALID_REASONS:
        slot, p_i = 0, 0
        rng.shuffle(pool)
        while cur[reason] < quotas[reason] and p_i < len(pool) * 8:
            rt = pool[p_i % len(pool)]
            p_i += 1
            prop = proposer(rt.task, rt.anchor_actions, reason, rng, slot)
            if prop is None:
                continue
            cand, res, ops = prop
            verify_perturbation_replay(rt.task, rt.anchor_actions, cand, ops)
            fold = None if fold_of is None else fold_of[rt.canonical_env_hash]
            sid = f"{prefix}_{idx+1:04d}" if split == "train" else f"{prefix}_{idx+1:03d}"
            rec = _make_record(
                sid, split, task_type, rt, candidate=cand, exec_res=res, edits=ops, oof_fold=fold
            )
            if rec["record_fingerprint"] not in seen_fp:
                seen_fp.add(rec["record_fingerprint"])
                rows.append(rec)
                idx += 1
                cur[reason] += 1
                slot += 1
        if cur[reason] < quotas[reason]:
            raise ContractError(
                f"Shortfall filling {quotas[reason]} {reason} {task_type} slots in {split} (got {cur[reason]})."
            )
    return idx


def _fill_valid_verify(
    rows: List[Dict[str, Any]],
    seen_fp: Set[str],
    pool: List[RawTask],
    *,
    split: str,
    prefix: str,
    start_idx: int,
    n_opt: int,
    n_nonopt: int,
    opt_so_far: int,
    rng: random.Random,
    fold_of: Optional[Mapping[str, int]] = None,
) -> int:
    idx, counts = start_idx, {"optimal": opt_so_far, "feasible_nonoptimal": 0}
    for kind, target in (("optimal", n_opt), ("feasible_nonoptimal", n_nonopt)):
        rng.shuffle(pool)
        for rt in pool:
            if counts[kind] >= target:
                break
            cand = list(rt.anchor_actions) if kind == "optimal" else build_round_trip(rt.task, rt.anchor_actions, rng)
            if cand is None:
                continue
            fold = None if fold_of is None else fold_of[rt.canonical_env_hash]
            sid = f"{prefix}_{idx+1:04d}" if split == "train" else f"{prefix}_{idx+1:03d}"
            rec = _make_record(
                sid, split, "verify", rt, candidate=cand, exec_res=execute(rt.task, cand),
                valid_kind=kind, oof_fold=fold,
            )
            if rec["record_fingerprint"] not in seen_fp:
                seen_fp.add(rec["record_fingerprint"])
                rows.append(rec)
                idx += 1
                counts[kind] += 1
        if counts[kind] < target:
            raise ContractError(f"Shortfall filling {target} {kind} verify slots in {split} (got {counts[kind]}).")
    return idx


# 构建严格 4,000 条冻结训练母集（2,600 G + 400 R + 1,000 V），逐层配额强断言，禁止静默降级
def build_train_mother_pool(
    train_tasks: Sequence[RawTask],
    *,
    seed: int = 42,
    n_g: int = 2600,
    n_r: int = 400,
    n_v_opt: int = 250,
    n_v_nonopt: int = 250,
    n_swap_twins: int = 80,
    n_sub_twins: int = 60,
    v_inv_quotas: Optional[Mapping[str, int]] = None,
    r_quotas: Optional[Mapping[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Build strictly audited <=4,000 frozen mother pool (zero silent quota shortfall)."""
    if not train_tasks:
        raise ContractError("Cannot build train mother pool from empty train_tasks.")
    rng = random.Random(seed)
    v_inv_q = dict(
        v_inv_quotas
        or {"collision": 140, "goal_not_reached": 150, "out_of_bounds": 80, "illegal_action": 50}
    )
    r_q = dict(r_quotas or {"collision": 180, "goal_not_reached": 160, "out_of_bounds": 35, "illegal_action": 25})
    if sum(r_q.values()) != n_r:
        raise ContractError(f"r_quotas sum {sum(r_q.values())} != n_r {n_r}")
    expected_total = n_g + n_r + n_v_opt + n_v_nonopt + sum(v_inv_q.values()) + n_swap_twins
    if expected_total > 4000:
        raise ContractError(f"Requested mother pool {expected_total} exceeds 4,000 cap.")

    fold_of = {h: i % 2 for i, h in enumerate(sorted({rt.canonical_env_hash for rt in train_tasks}))}
    rows: List[Dict[str, Any]] = []

    # 1. Generate (RF-stratified 60/28/12 with L>=9 and L=7..8 priority).
    by_rf: Dict[str, List[RawTask]] = defaultdict(list)
    for rt in train_tasks:
        by_rf[rt.rf_stratum].append(rt)
    rf_want = {"rf_valid": int(round(n_g * 0.60)), "rf_fail_reorder": int(round(n_g * 0.28))}
    rf_want["rf_fail_detour"] = n_g - rf_want["rf_valid"] - rf_want["rf_fail_reorder"]
    g_chosen, g_ids = [], set()
    for st in ("rf_fail_detour", "rf_fail_reorder", "rf_valid"):
        p = list(by_rf[st])
        rng.shuffle(p)
        l9 = [x for x in p if x.shortest_length >= 9]
        l78 = [x for x in p if 7 <= x.shortest_length <= 8]
        rest = [x for x in p if x.shortest_length < 7]
        w = rf_want[st]
        pick = l9[:w]
        c78 = min(len(l78), max(0, int(w * 0.30) - len(pick)))
        pick.extend(l78[:c78])
        rem = l78[c78:] + rest
        rng.shuffle(rem)
        pick.extend(rem[: max(0, w - len(pick))])
        if len(pick) < w:
            raise ContractError(f"RF stratum {st!r} shortfall: got {len(pick)}, required {w}.")
        g_chosen.extend(pick)
        g_ids.update(x.task_id for x in pick)
    if len(g_chosen) != n_g:
        raise ContractError(f"Generate pool size mismatch: got {len(g_chosen)}, required {n_g}.")
    for i, rt in enumerate(g_chosen[:n_g], start=1):
        rows.append(_make_record(f"tr_g_{i:04d}", "train", "generate", rt, oof_fold=fold_of[rt.canonical_env_hash]))

    # 2. Verify (exact swap twins + sub twins + optimal/non-optimal + pure 4-edit invalid).
    v_idx, seen_v, used_twins = 0, set(), set()

    def _add_pair(r1: Dict[str, Any], r2: Dict[str, Any]) -> bool:
        nonlocal v_idx
        if r1["record_fingerprint"] in seen_v or r2["record_fingerprint"] in seen_v:
            return False
        seen_v.update({r1["record_fingerprint"], r2["record_fingerprint"]})
        rows.extend([r1, r2])
        v_idx += 2
        return True

    opt_c = swap_c = 0
    swap_pairs = _mine_swap_twins(train_tasks, n_swap_twins, rng, fold_of)
    for pid, (rt_v, rt_i, cand, res_i, op) in enumerate(swap_pairs, start=1):
        verify_perturbation_replay(rt_i.task, rt_i.anchor_actions, cand, [op])
        rv = _make_record(
            f"tr_v_{v_idx+1:04d}", "train", "verify", rt_v, candidate=cand,
            exec_res=execute(rt_v.task, cand), valid_kind="optimal",
            twin_pair_id=f"vi_{pid:03d}", twin_kind="valid_invalid",
            oof_fold=fold_of[rt_v.canonical_env_hash],
        )
        ri = _make_record(
            f"tr_v_{v_idx+2:04d}", "train", "verify", rt_i, candidate=cand,
            exec_res=res_i, edits=[op], is_swap_aug=True,
            twin_pair_id=f"vi_{pid:03d}", twin_kind="valid_invalid",
            oof_fold=fold_of[rt_i.canonical_env_hash],
        )
        if _add_pair(rv, ri):
            opt_c += 1
            swap_c += 1
            used_twins.update({rt_v.task_id, rt_i.task_id})
    if swap_c != n_swap_twins:
        raise ContractError(f"Swap twins quota shortfall: got {swap_c}, required {n_swap_twins}.")

    inv_c: Dict[str, int] = defaultdict(int)
    sub_c = 0
    sub_pairs = _mine_sub_twins(train_tasks, n_sub_twins, used_twins, rng, fold_of)
    for pid, (rt1, rt2, cand, res1, res2, op) in enumerate(sub_pairs, start=1):
        assert res1.reason and res2.reason
        need1 = inv_c[res1.reason] + 1
        need2 = inv_c[res2.reason] + (2 if res1.reason == res2.reason else 1)
        if need1 > v_inv_q[res1.reason] or need2 > v_inv_q[res2.reason]:
            continue
        verify_perturbation_replay(rt1.task, rt1.anchor_actions, cand, [op])
        verify_perturbation_replay(rt2.task, rt2.anchor_actions, cand, [op])
        r1 = _make_record(
            f"tr_v_{v_idx+1:04d}", "train", "verify", rt1, candidate=cand, exec_res=res1,
            edits=[op], twin_pair_id=f"ii_{pid:03d}", twin_kind="invalid_invalid",
            oof_fold=fold_of[rt1.canonical_env_hash],
        )
        r2 = _make_record(
            f"tr_v_{v_idx+2:04d}", "train", "verify", rt2, candidate=cand, exec_res=res2,
            edits=[op], twin_pair_id=f"ii_{pid:03d}", twin_kind="invalid_invalid",
            oof_fold=fold_of[rt2.canonical_env_hash],
        )
        if _add_pair(r1, r2):
            inv_c[res1.reason] += 1
            inv_c[res2.reason] += 1
            sub_c += 1
    if sub_c != n_sub_twins:
        raise ContractError(f"Sub twins quota shortfall: got {sub_c}, required {n_sub_twins}.")

    pool = list(train_tasks)
    v_idx = _fill_valid_verify(
        rows, seen_v, pool, split="train", prefix="tr_v", start_idx=v_idx,
        n_opt=n_v_opt, n_nonopt=n_v_nonopt, opt_so_far=opt_c, rng=rng, fold_of=fold_of,
    )
    _fill_error_slots(
        rows, seen_v, pool, v_inv_q, split="train", task_type="verify", prefix="tr_v",
        start_idx=v_idx, proposer=propose_single_error, rng=rng, fold_of=fold_of, counts=inv_c,
    )
    _fill_error_slots(
        rows, set(), pool, r_q, split="train", task_type="repair", prefix="tr_r",
        start_idx=0, proposer=propose_single_error, rng=rng, fold_of=fold_of,
    )
    if len(rows) != expected_total:
        raise ContractError(f"Mother pool size mismatch: {len(rows)} != {expected_total}")
    return rows


def build_eval_split(
    split: str, tasks: Sequence[RawTask], *, double_error: bool, seed: int
) -> List[Dict[str, Any]]:
    """Build exact 200-row eval split: 60 G + 80 V (20/20 + 10x4) + 60 R (15x4), pure 4-edit."""
    rng, pool = random.Random(seed), list(tasks)
    by_d4: Dict[str, List[RawTask]] = defaultdict(list)
    for rt in pool:
        by_d4[rt.canonical_env_hash].append(rt)
    d4_keys = list(by_d4.keys())
    rng.shuffle(d4_keys)
    g_tasks, rnd = [], 0
    while len(g_tasks) < 60:
        added = False
        for k in d4_keys:
            if rnd < len(by_d4[k]) and len(g_tasks) < 60:
                g_tasks.append(by_d4[k][rnd])
                added = True
        if not added:
            raise ContractError(f"Insufficient tasks in {split} for 60 Generate examples.")
        rnd += 1
    rows = [_make_record(f"{split}_g_{i:03d}", split, "generate", rt) for i, rt in enumerate(g_tasks, start=1)]
    proposer = propose_double_error if double_error else propose_single_error
    seen_v: Set[str] = set()
    v_idx = _fill_valid_verify(
        rows, seen_v, pool, split=split, prefix=f"{split}_v", start_idx=0,
        n_opt=20, n_nonopt=20, opt_so_far=0, rng=rng,
    )
    _fill_error_slots(
        rows, seen_v, pool, {r: 10 for r in VALID_REASONS}, split=split, task_type="verify",
        prefix=f"{split}_v", start_idx=v_idx, proposer=proposer, rng=rng,
    )
    _fill_error_slots(
        rows, set(), pool, {r: 15 for r in VALID_REASONS}, split=split, task_type="repair",
        prefix=f"{split}_r", start_idx=0, proposer=proposer, rng=rng,
    )
    if len(rows) != 200:
        raise ContractError(f"Eval split {split} must have 200 rows, got {len(rows)}")
    return rows


# 跨实验训练并集审计与登记：从真实网格重算哈希与完整摘要，强制跨所有训练 run 唯一样本并集 <= 4,000
def audit_and_register_training_run(
    run_id: str,
    subset_rows: Sequence[Mapping[str, Any]],
    *,
    budget_manifest_path: Path | str,
    registry_path: Path | str,
    max_total: int = 4000,
    require_parity: bool = False,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Enforce true cross-run <=4,000 union, real-grid integrity, & upstream parity."""
    bm_path = Path(budget_manifest_path)
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    if require_parity:
        dm_p = bm_path.parent / "dataset_manifest.json"
        if not dm_p.is_file():
            raise ContractError(f"Missing dataset_manifest.json next to {bm_path}")
        dm = json.loads(dm_p.read_text(encoding="utf-8"))
        if dm.get("upstream_parity", {}).get("parity") != "100%":
            raise ContractError("Refusing to train: dataset_manifest lacks verified 100% upstream parity.")
    allowed_fps = set(bm["fingerprints"])
    if len(allowed_fps) > max_total:
        raise ContractError(f"Frozen budget manifest exceeds cap: {len(allowed_fps)} > {max_total}")
    if sha256_canon(sorted(allowed_fps)) != bm["train_fingerprints_sha256"]:
        raise ContractError("Frozen train_budget_manifest.json failed integrity SHA-256 check.")
    imap = bm.get("integrity_map")
    if not isinstance(imap, dict) or sha256_canon(imap) != bm.get("integrity_map_sha256"):
        raise ContractError("Frozen train_budget_manifest.json missing or tampered integrity_map.")

    cur_fps: List[str] = []
    seen_cur: Set[str] = set()
    for r in subset_rows:
        t = r["task"]
        if compute_raw_env_hash(t["cells"]) != r.get("raw_env_hash"):
            raise ContractError(f"Grid cells mismatch raw_env_hash in {r.get('sample_id')}")
        if r.get("canonical_env_hash") is not None and (
            compute_d4_canonical_env_hash(t["cells"]) != r.get("canonical_env_hash")
        ):
            raise ContractError(f"Grid cells mismatch canonical_env_hash in {r.get('sample_id')}")
        recomputed = compute_record_fingerprint(r)
        if recomputed != r.get("record_fingerprint"):
            raise ContractError(f"Tampered record_fingerprint in {r.get('sample_id')}")
        if recomputed in seen_cur:
            raise ContractError(f"Duplicate training fingerprint in single run: {recomputed}")
        if recomputed not in allowed_fps:
            raise ContractError(f"Training record outside frozen 4k mother pool: {r.get('sample_id')}")
        if compute_record_integrity_digest(r) != imap.get(recomputed):
            raise ContractError(f"Tampered record payload/labels/fold/swap in {r.get('sample_id')}")
        seen_cur.add(recomputed)
        cur_fps.append(recomputed)

    reg_p = assert_v3_output_path(registry_path, project_root=project_root)
    existing_ckpts = list(reg_p.parent.glob("*/checkpoint.pt")) if reg_p.parent.is_dir() else []
    union: Set[str] = set(cur_fps)
    prior_runs = 0
    if reg_p.is_file():
        entries = read_jsonl(reg_p)
        if not entries:
            raise ContractError(f"Corrupted/empty training_union_registry.jsonl: {reg_p}")
        for entry in entries:
            if entry.get("dataset_manifest_sha256") != bm["train_fingerprints_sha256"]:
                raise ContractError("Cross-run dataset version mismatch in training_union_registry.jsonl.")
            union.update(entry["fingerprints"])
            prior_runs += 1
    elif existing_ckpts:
        raise ContractError(f"Missing training_union_registry.jsonl despite {len(existing_ckpts)} saved checkpoints.")
    if len(union) > max_total:
        raise ContractError(f"Cross-run training union exceeded cap: {len(union)} > {max_total}")
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "dataset_manifest_sha256": bm["train_fingerprints_sha256"],
        "n_run_examples": len(cur_fps),
        "cumulative_union_count": len(union),
        "fingerprints": cur_fps,
    }
    with reg_p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {
        "n_run_examples": len(cur_fps),
        "prior_runs": prior_runs,
        "cumulative_union_count": len(union),
        "dataset_manifest_sha256": bm["train_fingerprints_sha256"],
        "compliant": True,
    }


def collect_canonical_audit_cases(rows: Sequence[Mapping[str, Any]]) -> List[Tuple[TaskView, Sequence[str]]]:
    """Collect ALL reference & candidate action sequences for full Layer-2 upstream parity check."""
    cases: List[Tuple[TaskView, Sequence[str]]] = []
    for r in rows:
        tv = TaskView.from_dict(r["task"])
        if r.get("reference_actions"):
            cases.append((tv, r["reference_actions"]))
        if r.get("candidate_actions"):
            cases.append((tv, r["candidate_actions"]))
    return cases


# 锁前探索集构建：严格只读 1_train_set_6x6_samples.json，拆分为 440 train / 50 dev / 50 reserve D4 组
def build_explore_v3_dataset(
    single_goal_dir: Path | str,
    out_dir: Path | str,
    *,
    seed: int = 42,
    dev_groups: int = 50,
    sealed_reserve_groups: int = 50,
    upstream_executor_path: Optional[Path | str] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Pre-lock builder: reads ONLY `1_train_set_6x6_samples.json` & audits BEFORE publish."""
    base = Path(single_goal_dir)
    out = assert_v3_output_path(out_dir, project_root=project_root)
    by_d4, meta = import_ppnl_files([(base / EXPLORE_SOURCE_FILE, "train")], grid_size=6, min_len=3)
    d4_splits = _split_explore_d4_groups(by_d4, dev_groups, sealed_reserve_groups, seed)
    seen: Set[str] = set()
    for name, ks in d4_splits.items():
        if seen & set(ks):
            raise ContractError(f"D4 overlap in {name}")
        seen |= set(ks)
    train_rows = build_train_mother_pool([t for k in d4_splits["train"] for t in by_d4[k]], seed=seed)
    dev_tasks = [t for k in d4_splits["dev"] for t in by_d4[k]]
    dev_rows = build_eval_split("dev", dev_tasks, double_error=False, seed=seed + 1)

    # P1-R02: Audit upstream parity strictly BEFORE publishing any files to disk!
    parity = (
        audit_upstream_parity(collect_canonical_audit_cases(train_rows + dev_rows), upstream_executor_path)
        if upstream_executor_path is not None
        else None
    )
    write_jsonl(out / "train.jsonl", train_rows, project_root=project_root)
    write_jsonl(out / "dev.jsonl", dev_rows, project_root=project_root)

    fps = sorted(r["record_fingerprint"] for r in train_rows)
    fp_sha = sha256_canon(fps)
    imap = {r["record_fingerprint"]: compute_record_integrity_digest(r) for r in train_rows}
    budget_manifest = {
        "schema_version": SCHEMA_VERSION,
        "train_count": len(train_rows),
        "train_fingerprints_sha256": fp_sha,
        "fingerprints": fps,
        "integrity_map_sha256": sha256_canon(imap),
        "integrity_map": imap,
    }
    (out / "train_budget_manifest.json").write_text(json.dumps(budget_manifest, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "explore_source_file": EXPLORE_SOURCE_FILE,
        "sealed_sources_touched": False,
        "import_meta": meta,
        "d4_group_counts": {k: len(v) for k, v in d4_splits.items()},
        "row_counts": {"train": len(train_rows), "dev": len(dev_rows)},
        "train_fingerprints_sha256": fp_sha,
        "upstream_parity": parity,
        "d4_splits": d4_splits,
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


# 锁后封存测试集构建：按任务容量贪心平衡切分 ID/OOD D4 组，过滤 Dense 重叠并做可选集故障隔离
def build_sealed_v3_test_splits(
    single_goal_dir: Path | str,
    out_dir: Path | str,
    auth: SealedTestAuthorization,
    *,
    seed: int = 42,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Post-lock builder: strict 0-D4-overlap required ID/OOD + fault-isolated optional Dense/7x7."""
    verify_sealed_authorization(auth, project_root=project_root)
    out, base = assert_v3_output_path(out_dir, project_root=project_root), Path(single_goal_dir)
    std = json.loads((out / "dataset_manifest.json").read_text(encoding="utf-8"))
    used_d4 = set(std["d4_splits"]["train"]) | set(std["d4_splits"]["dev"])

    # Required 6x6 splits: capacity-based deterministic D4 partition (0 overlap with train/dev).
    specs = [(base / fn, sn) for fn, sn in SEALED_6X6_FILES] + [(base / EXPLORE_SOURCE_FILE, "reserve")]
    all_d4, meta_6 = import_ppnl_files(specs, grid_size=6, min_len=3)
    unseen_6 = {k: v for k, v in all_d4.items() if k not in used_d4}
    ordered = _stratified_order_d4(unseen_6, seed + 20)
    if len(ordered) < 2:
        raise ContractError(f"Need >=2 unseen 6x6 D4 groups for test_id+test_ood, got {len(ordered)}")
    order_pos = {k: idx for idx, k in enumerate(ordered)}
    by_cap = sorted(ordered, key=lambda k: (-len(unseen_6[k]), order_pos[k]))
    id_keys: List[str] = []
    ood_keys: List[str] = []
    id_cap = ood_cap = 0
    for k in by_cap:
        sz = len(unseen_6[k])
        if id_cap <= ood_cap:
            id_keys.append(k)
            id_cap += sz
        else:
            ood_keys.append(k)
            ood_cap += sz
    id_tasks = [t for k in id_keys for t in unseen_6[k]]
    ood_tasks = [t for k in ood_keys for t in unseen_6[k]]
    id_rows = build_eval_split("test_id", id_tasks, double_error=False, seed=seed + 2)
    ood_rows = build_eval_split("test_ood", ood_tasks, double_error=True, seed=seed + 3)
    write_jsonl(out / "test_id.jsonl", id_rows, project_root=project_root)
    write_jsonl(out / "test_ood.jsonl", ood_rows, project_root=project_root)

    split_status: Dict[str, Dict[str, Any]] = {
        "test_id": {"status": "ok", "rows": len(id_rows), "d4_groups": len(id_keys)},
        "test_ood": {"status": "ok", "rows": len(ood_rows), "d4_groups": len(ood_keys)},
    }

    # Optional Dense 6x6: deterministically filter overlapping D4 groups & isolate shortfall.
    forbidden_d4 = used_d4 | set(id_keys) | set(ood_keys)
    meta_d: Dict[str, Any] = {}
    try:
        dense_d4, meta_d = import_ppnl_files([(base / SEALED_DENSE_FILE, "dense")], grid_size=6, min_len=3)
        overlap_d4 = sorted(set(dense_d4.keys()) & forbidden_d4)
        clean_dense = {k: v for k, v in dense_d4.items() if k not in forbidden_d4}
        dense_tasks = [t for ts in clean_dense.values() for t in ts]
        dense_rows = build_eval_split("test_dense", dense_tasks, double_error=False, seed=seed + 10)
        write_jsonl(out / "test_dense.jsonl", dense_rows, project_root=project_root)
        split_status["test_dense"] = {
            "status": "ok", "rows": len(dense_rows), "d4_groups": len(clean_dense),
            "excluded_overlap_d4_count": len(overlap_d4),
        }
    except Exception as exc:
        split_status["test_dense"] = {"status": "unavailable", "reason": str(exc)}

    # Optional 7x7 zero-shot: isolated so shortfall never aborts required ID/OOD splits.
    meta_7: Dict[str, Any] = {}
    try:
        g7_d4, meta_7 = import_ppnl_files([(base / SEALED_7X7_FILE, "7x7")], grid_size=7, min_len=3)
        g7_rows = build_eval_split(
            "test_7x7", [t for ts in g7_d4.values() for t in ts], double_error=False, seed=seed + 11
        )
        write_jsonl(out / "test_7x7.jsonl", g7_rows, project_root=project_root)
        split_status["test_7x7"] = {"status": "ok", "rows": len(g7_rows), "d4_groups": len(g7_d4)}
    except Exception as exc:
        split_status["test_7x7"] = {"status": "unavailable", "reason": str(exc)}

    return {
        "test_id_d4": len(id_keys),
        "test_ood_d4": len(ood_keys),
        "split_status": split_status,
        "test_dense": meta_d,
        "test_7x7": meta_7,
        "meta_6x6": meta_6,
    }
