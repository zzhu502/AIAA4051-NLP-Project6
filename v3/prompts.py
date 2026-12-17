"""Spatial prompt renderers (9x9 W O B S G | wall-framed canvas & Rep-Alpha),
exact subword span alignment assertions, and canonical plan/verdict parsers.
"""

from __future__ import annotations

# =============================================================================
# 模块 2（v3/prompts.py）：空间表征渲染、子词跨度对齐断言与官方格式解析
# 核心职责：
#   1. Rep-Beta（9x9 围墙画布 W O B S G |，行步长 +10）：供 2D-NTM 验证器与 E1 基线使用
#   2. alpha_unary（无数字一元空间位移，如 "up up left"）：彻底消除 7x7 未见数字 "6" 的词表外推崩塌
#   3. encode_prompt_with_spans()：强制断言 0 UNK、不截断、81 格画布与候选动作精确单 token 对齐
# =============================================================================

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .grid import CANONICAL_ACTIONS, ContractError, Coord, TaskView, UNKNOWN_ACTION_TOKEN, VALID_REASONS, manhattan

CANVAS_SIZE = 9
CANVAS_CELLS = CANVAS_SIZE * CANVAS_SIZE  # 81
OUT_CELL_IDX = CANVAS_CELLS               # 81 (82nd slot for OOB)
DEFAULT_MAX_LEN = 256
ALPHA_UNARY_MAX_LEN = 512
SHIFTS_6X6: Tuple[Coord, ...] = ((1, 1), (1, 2), (2, 1), (2, 2))
SHIFT_7X7: Coord = (1, 1)
CANVAS_SYMBOLS: Tuple[str, ...] = ("W", "O", "B", "S", "G", "|")

_REASON_ALIASES = {
    "collision": "collision",
    "obstacle_collision": "collision",
    "obstacle collision": "collision",
    "out_of_bounds": "out_of_bounds",
    "out of bounds": "out_of_bounds",
    "illegal_action": "illegal_action",
    "invalid_action_token": "illegal_action",
    "invalid action token": "illegal_action",
    "goal_not_reached": "goal_not_reached",
    "goal not reached": "goal_not_reached",
}


@dataclass(frozen=True)
class EncodedPrompt:
    input_ids: List[int]
    attention_mask: List[int]
    canvas_positions: Optional[List[int]]  # length 81 if repr_mode == "beta"
    action_positions: List[int]            # length L if candidate provided
    start_cell_idx: int
    goal_cell_idx: int
    shift: Coord


def choose_shift(
    sample_id: str, height: int, width: int, *, split_mode: str = "eval", fixed_shift: Optional[Coord] = None
) -> Coord:
    """Deterministic balanced 4-shift for 6x6 train, centered (1,1) for eval & 7x7."""
    if fixed_shift is not None:
        return fixed_shift
    if height == 7 and width == 7:
        return SHIFT_7X7
    if height == 6 and width == 6:
        if split_mode == "train":
            idx = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16) % len(SHIFTS_6X6)
            return SHIFTS_6X6[idx]
        return (1, 1)
    # Generic fallback centering inside 9x9 wall-framed canvas.
    return ((CANVAS_SIZE - height) // 2, (CANVAS_SIZE - width) // 2)


def format_action_delta(src: Coord, dst: Coord) -> str:
    """Express displacement dst - src in action-basis vocabulary (zero minus signs)."""
    dr, dc = dst[0] - src[0], dst[1] - src[1]
    parts: List[str] = []
    if dr < 0:
        parts.append(f"up {-dr}")
    elif dr > 0:
        parts.append(f"down {dr}")
    if dc < 0:
        parts.append(f"left {-dc}")
    elif dc > 0:
        parts.append(f"right {dc}")
    return " ".join(parts) if parts else "at_goal"


# 无数字一元位移表示：用重复方向词替代阿拉伯数字，使 6x6 训练的模型可直接组合外推至 7x7（|d|=6）
def format_unary_delta(src: Coord, dst: Coord) -> str:
    """Compositional unary action-basis displacement (zero OOD digits on 7x7+)."""
    dr, dc = dst[0] - src[0], dst[1] - src[1]
    toks: List[str] = []
    if dr < 0:
        toks.extend(["up"] * (-dr))
    elif dr > 0:
        toks.extend(["down"] * dr)
    if dc < 0:
        toks.extend(["left"] * (-dc))
    elif dc > 0:
        toks.extend(["right"] * dc)
    return " ".join(toks) if toks else "at_goal"


def cell_to_canvas_idx(coord: Coord, shift: Coord) -> int:
    r, c = coord[0] + shift[0], coord[1] + shift[1]
    if not (0 <= r < CANVAS_SIZE and 0 <= c < CANVAS_SIZE):
        return OUT_CELL_IDX
    return r * CANVAS_SIZE + c


# 9x9 围墙画布渲染：外圈固定为 W 墙，内部嵌入 6x6（4 种平移）或 7x7（居中 (1,1)），使越界等价于踏入 W
def render_beta_canvas(task: TaskView, shift: Coord) -> Tuple[str, int, int]:
    """Render 9x9 wall-framed W O B S G | canvas (exact 81 cells + 8 '|', stride +10)."""
    off_r, off_c = shift
    if off_r < 1 or off_c < 1 or off_r + task.height >= CANVAS_SIZE or off_c + task.width >= CANVAS_SIZE:
        raise ContractError(f"Shift {shift} breaks outer W frame for {task.height}x{task.width} grid.")
    grid = [["W"] * CANVAS_SIZE for _ in range(CANVAS_SIZE)]
    for r in range(task.height):
        for c in range(task.width):
            grid[r + off_r][c + off_c] = "B" if task.cells[r][c] == 1 else "O"
    sr, sc = task.start[0] + off_r, task.start[1] + off_c
    gr, gc = task.goal[0] + off_r, task.goal[1] + off_c
    grid[sr][sc] = "S"
    grid[gr][gc] = "G"
    canvas_str = " | ".join(" ".join(row) for row in grid)
    return canvas_str, sr * CANVAS_SIZE + sc, gr * CANVAS_SIZE + gc


def render_alpha(task: TaskView) -> str:
    """Action-basis relative frame (100% size- and shift-invariant Planner PK candidate)."""
    sr, sc = task.start
    walls = f"Walls: up {sr}, down {task.height - 1 - sr}, left {sc}, right {task.width - 1 - sc}"
    obs = sorted(task.obstacles(), key=lambda p: (manhattan(task.start, p), p[0], p[1]))
    obs_str = "; ".join(format_action_delta(task.start, p) for p in obs) if obs else "none"
    return f"{walls}. Obs: {obs_str}."


# 主规划器采用的无数字相对空间帧：以起点为原点，用一元方向词描述四面墙距与按曼哈顿距离排序的障碍
def render_alpha_unary(task: TaskView) -> str:
    """Digit-free unary action-basis relative frame (eliminates OOD '6' collapse on 7x7)."""
    sr, sc = task.start
    w_up = " ".join(["up"] * sr) if sr else "none"
    w_dn = " ".join(["down"] * (task.height - 1 - sr)) if (task.height - 1 - sr) else "none"
    w_lt = " ".join(["left"] * sc) if sc else "none"
    w_rt = " ".join(["right"] * (task.width - 1 - sc)) if (task.width - 1 - sc) else "none"
    walls = f"Walls: up={w_up}; down={w_dn}; left={w_lt}; right={w_rt}"
    obs = sorted(task.obstacles(), key=lambda p: (manhattan(task.start, p), p[0], p[1]))
    obs_str = "; ".join(format_unary_delta(task.start, p) for p in obs) if obs else "none"
    return f"{walls}. Obs: {obs_str}."


def format_official_verdict(valid: bool, step: Optional[int], reason: Optional[str]) -> str:
    """Canonical official verdict format required by Project 6 spec."""
    if valid:
        return "valid"
    if step is None or reason not in VALID_REASONS:
        raise ContractError(f"Invalid verdict fields: valid={valid}, step={step}, reason={reason}")
    return f"invalid | step={int(step)} | reason={reason}"


def render_prompt(
    task: TaskView,
    task_type: str,
    *,
    repr_mode: str = "beta",
    shift: Coord = (1, 1),
    candidate: Optional[Sequence[str]] = None,
    feedback: Optional[str] = None,
    rem_text: Optional[str] = None,
) -> Tuple[str, int, int]:
    """Render standardized prompt text plus (start_cell_idx, goal_cell_idx) on 9x9 canvas."""
    if repr_mode == "beta":
        canvas, s_idx, g_idx = render_beta_canvas(task, shift)
        grid_part = f"Grid: {canvas}"
    elif repr_mode in ("alpha", "alpha_unary"):
        if task_type == "verify":
            raise ContractError("Verifier requires repr_mode='beta' (9x9 canvas).")
        grid_part = render_alpha_unary(task) if repr_mode == "alpha_unary" else render_alpha(task)
        s_idx, g_idx = cell_to_canvas_idx(task.start, shift), cell_to_canvas_idx(task.goal, shift)
    else:
        raise ContractError(f"Unknown repr_mode {repr_mode!r}")

    goal_delta = (
        format_unary_delta(task.start, task.goal)
        if repr_mode == "alpha_unary"
        else format_action_delta(task.start, task.goal)
    )
    if task_type == "generate":
        return f"Task: generate. {grid_part} Goal: {goal_delta}", s_idx, g_idx
    cand_str = " ".join(candidate or ())
    if task_type == "verify":
        return f"Task: verify. {grid_part} Goal: {goal_delta} Candidate: {cand_str}", s_idx, g_idx
    if task_type == "repair":
        fb = feedback or ""
        rem_seg = f" Rem: {rem_text}" if rem_text else ""
        txt = f"Task: repair. {grid_part} Goal: {goal_delta} Candidate: {cand_str} Feedback: {fb}{rem_seg}"
        return txt, s_idx, g_idx
    raise ContractError(f"Unknown task_type {task_type!r}")


def get_symbol_token_ids(tokenizer: Any) -> Dict[str, int]:
    """Return verified single-token IDs for W, O, B, S, G, | in 'Grid: <sym>' context."""
    prefix = tokenizer.encode("Grid:", add_special_tokens=False)
    out: Dict[str, int] = {}
    for sym in CANVAS_SYMBOLS:
        ids = tokenizer.encode(f"Grid: {sym}", add_special_tokens=False)
        if ids[: len(prefix)] != prefix or len(ids) - len(prefix) != 1:
            raise ContractError(f"Symbol {sym!r} failed single-token check: {ids}")
        out[sym] = int(ids[-1])
    return out


def get_action_token_tables(tokenizer: Any) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]:
    """Return (first_token_seqs, cont_token_seqs) for canonical actions (handles T5 SP & BART BPE)."""
    first_seqs: Dict[str, Tuple[int, ...]] = {}
    cont_seqs: Dict[str, Tuple[int, ...]] = {}
    probe = tokenizer.encode("up", add_special_tokens=False)
    for act in CANONICAL_ACTIONS:
        f_ids = tuple(int(x) for x in tokenizer.encode(act, add_special_tokens=False))
        c_full = tokenizer.encode(f"up {act}", add_special_tokens=False)
        if c_full[: len(probe)] != probe or len(c_full) <= len(probe):
            raise ContractError(f"Continuation tokenization mismatch for {act!r}: {c_full}")
        first_seqs[act] = f_ids
        cont_seqs[act] = tuple(int(x) for x in c_full[len(probe) :])
    return first_seqs, cont_seqs


def encode_action_target_ids(tokenizer: Any, actions: Sequence[str]) -> List[int]:
    """Encode plain action sequence into exact decoder label IDs + EOS (1 token/action on T5/BART)."""
    first_seqs, cont_seqs = get_action_token_tables(tokenizer)
    ids: List[int] = []
    for i, act in enumerate(actions):
        seq = first_seqs[act] if i == 0 else cont_seqs[act]
        if len(seq) != 1:
            raise ContractError(f"Expected single-token action {act!r}, got {seq}")
        ids.append(seq[0])
    ids.append(int(tokenizer.eos_token_id))
    return ids


def _find_subseq(haystack: Sequence[int], needle: Sequence[int]) -> int:
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if list(haystack[i : i + n]) == list(needle):
            return i
    raise ContractError(f"Prefix token sequence {needle} not found in encoded prompt.")


# 统一编码入口：alpha_unary 上限 512、其余 256，严格禁止静默截断，并定位 81 格画布与 L 个动作的 token 索引
def encode_prompt_with_spans(
    tokenizer: Any,
    task: TaskView,
    task_type: str,
    *,
    repr_mode: str = "beta",
    shift: Coord = (1, 1),
    candidate: Optional[Sequence[str]] = None,
    feedback: Optional[str] = None,
    rem_text: Optional[str] = None,
    max_length: Optional[int] = None,
) -> EncodedPrompt:
    """Encode prompt and assert 0 UNK, <= eff_max (512 for alpha_unary, 256 else), exact spans."""
    eff_max = (
        int(max_length)
        if max_length is not None
        else (ALPHA_UNARY_MAX_LEN if repr_mode == "alpha_unary" else DEFAULT_MAX_LEN)
    )
    text, s_idx, g_idx = render_prompt(
        task, task_type, repr_mode=repr_mode, shift=shift, candidate=candidate, feedback=feedback, rem_text=rem_text
    )
    ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=True, truncation=False)]
    if len(ids) > eff_max:
        raise ContractError(f"Prompt length {len(ids)} exceeds max_length {eff_max}.")
    if tokenizer.unk_token_id is not None and int(tokenizer.unk_token_id) in ids:
        raise ContractError(f"UNK token found in encoded prompt: {text}")

    canvas_pos: Optional[List[int]] = None
    if repr_mode == "beta":
        sym_ids = get_symbol_token_ids(tokenizer)
        valid_cell_ids = {sym_ids[k] for k in ("W", "O", "B", "S", "G")}
        bar_id = sym_ids["|"]
        grid_pref = tokenizer.encode(f"Task: {task_type}. Grid:", add_special_tokens=False)
        start_c = _find_subseq(ids, grid_pref) + len(grid_pref)
        canvas_pos = []
        cursor = start_c
        for r in range(CANVAS_SIZE):
            for _ in range(CANVAS_SIZE):
                if ids[cursor] not in valid_cell_ids:
                    raise ContractError(f"Canvas alignment error at pos {cursor}: id={ids[cursor]}")
                canvas_pos.append(cursor)
                cursor += 1
            if r < CANVAS_SIZE - 1:
                if ids[cursor] != bar_id:
                    raise ContractError(f"Expected '|' separator at pos {cursor}: id={ids[cursor]}")
                cursor += 1
        assert len(canvas_pos) == CANVAS_CELLS

    action_pos: List[int] = []
    if candidate:
        # Leading space matches in-prompt BPE tokenization (" Candidate:" -> ['ĠCandidate', ':']).
        cand_pref = tokenizer.encode(" Candidate:", add_special_tokens=False)
        cur = _find_subseq(ids, cand_pref) + len(cand_pref)
        cand_known = set(CANONICAL_ACTIONS) | {UNKNOWN_ACTION_TOKEN}
        for act in candidate:
            probe_ids = tokenizer.encode(f" Candidate: {act}", add_special_tokens=False)
            tok_len = len(probe_ids) - len(cand_pref)
            if act in cand_known and tok_len != 1:
                raise ContractError(f"Action {act!r} must be single token, got len={tok_len}")
            action_pos.append(cur)
            cur += max(1, tok_len)
        assert len(action_pos) == len(candidate)

    return EncodedPrompt(ids, [1] * len(ids), canvas_pos, action_pos, s_idx, g_idx, shift)


def parse_actions(text: str) -> List[str]:
    return [tok for tok in text.strip().lower().split() if tok]


def parse_verdict(text: str) -> Tuple[Optional[bool], Optional[int], Optional[str]]:
    s = text.strip().lower()
    if s == "valid":
        return True, None, None
    m = re.search(r"step\s*=\s*(\d+).*?reason\s*=\s*([a-z_ ]+)", s)
    if s.startswith("invalid") and m:
        reason = _REASON_ALIASES.get(m.group(2).strip())
        return False, int(m.group(1)), reason
    return None, None, None
