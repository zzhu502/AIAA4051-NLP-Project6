# 把地图、候选路线和错误反馈写成模型能读的题目，再转成数字编号，标出每个格子和动作在输入中的位置。

"""Spatial prompt renderers (9x9 W O B S G | wall-framed canvas & Rep-Alpha),
exact subword span alignment assertions, and canonical plan/verdict parsers.
"""

from __future__ import annotations


import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .grid import CANONICAL_ACTIONS, ContractError, Coord, TaskView, UNKNOWN_ACTION_TOKEN, VALID_REASONS, manhattan

# 提示词把一道地图题变成模型能读的文字。规划器主要读相对方向，验证器还需要知道每个格子在输入里的位置。
CANVAS_SIZE = 9
CANVAS_CELLS = CANVAS_SIZE * CANVAS_SIZE  # 81
OUT_CELL_IDX = CANVAS_CELLS               # 第 82 个位置表示画布之外
DEFAULT_MAX_LEN = 256
ALPHA_UNARY_MAX_LEN = 512
# 地图外面至少留一圈墙。6×6 可以在内部平移，7×7 刚好填满内圈，只能放在 (1, 1)。
SHIFTS_6X6: Tuple[Coord, ...] = ((1, 1), (1, 2), (2, 1), (2, 2))
SHIFT_7X7: Coord = (1, 1)
CANVAS_SYMBOLS: Tuple[str, ...] = ("W", "O", "B", "S", "G", "|")

# 把不同写法归到同一错误类型，例如 obstacle collision 和 collision 最终都记为 collision。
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


# 除了 token 编号，还要保存两套索引：地图每格和路线每步分别对应输入中的哪个 token。
@dataclass(frozen=True)
class EncodedPrompt:
    input_ids: List[int]
    attention_mask: List[int]
    canvas_positions: Optional[List[int]]  # beta 格式有 81 个格子下标
    action_positions: List[int]            # 候选有 L 步，这里就有 L 个下标
    start_cell_idx: int
    goal_cell_idx: int
    shift: Coord


# shift 表示原地图左上角落在画布的哪一格。平移整张地图时，起点、终点和障碍一起移动。
def choose_shift(
    sample_id: str, height: int, width: int, *, split_mode: str = "eval", fixed_shift: Optional[Coord] = None
) -> Coord:
    """Deterministic balanced 4-shift for 6x6 train, centered (1,1) for eval & 7x7."""
    if fixed_shift is not None:
        return fixed_shift
    if height == 7 and width == 7:
        return SHIFT_7X7
    if height == 6 and width == 6:
        # 根据样本编号固定训练时的平移量，重复读取同一题会得到相同位置。评测默认放在 (1, 1)。
        if split_mode == "train":
            idx = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16) % len(SHIFTS_6X6)
            return SHIFTS_6X6[idx]
        return (1, 1)
    return ((CANVAS_SIZE - height) // 2, (CANVAS_SIZE - width) // 2)


# 数字版相对位置，例如从 (1, 1) 到 (3, 4) 写成 down 2 right 3。它只描述位置，不保证沿途无障碍。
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


# 最终规划器把同一个位移写成 down down right right right。更远的距离也可以用已见过的方向词表达。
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


# 先把原图坐标平移到画布，再按行编号。例如画布 (1, 2) 对应 1×9+2=11，画布之外另有编号。
def cell_to_canvas_idx(coord: Coord, shift: Coord) -> int:
    r, c = coord[0] + shift[0], coord[1] + shift[1]
    if not (0 <= r < CANVAS_SIZE and 0 <= c < CANVAS_SIZE):
        return OUT_CELL_IDX
    return r * CANVAS_SIZE + c


# 验证器看到的 beta 表示。W 代表地图外，O 是空地，B 是障碍，S 和 G 标出起终点。
def render_beta_canvas(task: TaskView, shift: Coord) -> Tuple[str, int, int]:
    """Render 9x9 wall-framed W O B S G | canvas (exact 81 cells + 8 '|', stride +10)."""
    off_r, off_c = shift
    if off_r < 1 or off_c < 1 or off_r + task.height >= CANVAS_SIZE or off_c + task.width >= CANVAS_SIZE:
        raise ContractError(f"Shift {shift} breaks outer W frame for {task.height}x{task.width} grid.")
    # 先铺满墙，再把真实地图覆盖进去，这样从原图边缘多走一步就会落到墙格。
    grid = [["W"] * CANVAS_SIZE for _ in range(CANVAS_SIZE)]
    for r in range(task.height):
        for c in range(task.width):
            grid[r + off_r][c + off_c] = "B" if task.cells[r][c] == 1 else "O"
    sr, sc = task.start[0] + off_r, task.start[1] + off_c
    gr, gc = task.goal[0] + off_r, task.goal[1] + off_c
    grid[sr][sc] = "S"
    grid[gr][gc] = "G"
    # 文本中用竖线隔开各行。返回的起终点编号只数 81 个格子，跳过分隔符。
    canvas_str = " | ".join(" ".join(row) for row in grid)
    return canvas_str, sr * CANVAS_SIZE + sc, gr * CANVAS_SIZE + gc


# alpha 用起点作参照，写出四边还有多远、每个障碍在哪。这里的距离使用数字。
def render_alpha(task: TaskView) -> str:
    """Action-basis relative frame (100% size- and shift-invariant Planner PK candidate)."""
    sr, sc = task.start
    walls = f"Walls: up {sr}, down {task.height - 1 - sr}, left {sc}, right {task.width - 1 - sc}"
    obs = sorted(task.obstacles(), key=lambda p: (manhattan(task.start, p), p[0], p[1]))
    obs_str = "; ".join(format_action_delta(task.start, p) for p in obs) if obs else "none"
    return f"{walls}. Obs: {obs_str}."


# alpha_unary 把距离换成重复的方向词。如果起点贴着上边界，往上能走的距离就是 none。
def render_alpha_unary(task: TaskView) -> str:
    """Digit-free unary action-basis relative frame (eliminates OOD '6' collapse on 7x7)."""
    sr, sc = task.start
    w_up = " ".join(["up"] * sr) if sr else "none"
    w_dn = " ".join(["down"] * (task.height - 1 - sr)) if (task.height - 1 - sr) else "none"
    w_lt = " ".join(["left"] * sc) if sc else "none"
    w_rt = " ".join(["right"] * (task.width - 1 - sc)) if (task.width - 1 - sc) else "none"
    walls = f"Walls: up={w_up}; down={w_dn}; left={w_lt}; right={w_rt}"
    # 障碍按离起点的距离从近到远排列，同距离再按行列排序，确保重复渲染输出一致。
    obs = sorted(task.obstacles(), key=lambda p: (manhattan(task.start, p), p[0], p[1]))
    obs_str = "; ".join(format_unary_delta(task.start, p) for p in obs) if obs else "none"
    return f"{walls}. Obs: {obs_str}."


# 把判定转成统一的反馈文本，例如 invalid | step=2 | reason=collision，修复时会拼进提示词。
def format_official_verdict(valid: bool, step: Optional[int], reason: Optional[str]) -> str:
    """Canonical official verdict format required by Project 6 spec."""
    if valid:
        return "valid"
    if step is None or reason not in VALID_REASONS:
        raise ContractError(f"Invalid verdict fields: valid={valid}, step={step}, reason={reason}")
    return f"invalid | step={int(step)} | reason={reason}"


# 三种任务共用这个入口。先选地图表示，再按任务补充目标、候选路线和错误反馈。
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
        # 验证器要逐格读取地图特征，需要 beta 画布提供固定的格子位置。
        if task_type == "verify":
            raise ContractError("Verifier requires repr_mode='beta' (9x9 canvas).")
        grid_part = render_alpha_unary(task) if repr_mode == "alpha_unary" else render_alpha(task)
        s_idx, g_idx = cell_to_canvas_idx(task.start, shift), cell_to_canvas_idx(task.goal, shift)
    else:
        raise ContractError(f"Unknown repr_mode {repr_mode!r}")

    # Goal 描述起终点的相对位移。模型仍然需要自己决定如何避开障碍。
    goal_delta = (
        format_unary_delta(task.start, task.goal)
        if repr_mode == "alpha_unary"
        else format_action_delta(task.start, task.goal)
    )
    # 生成题到这里就能交给模型。验证题还要给一条待检查的候选路线。
    if task_type == "generate":
        return f"Task: generate. {grid_part} Goal: {goal_delta}", s_idx, g_idx
    cand_str = " ".join(candidate or ())
    if task_type == "verify":
        return f"Task: verify. {grid_part} Goal: {goal_delta} Candidate: {cand_str}", s_idx, g_idx
    # 修复题再加上检查结果。若知道停下时离目标还差多少，可以通过 Rem 一并告诉规划器。
    if task_type == "repair":
        fb = feedback or ""
        rem_seg = f" Rem: {rem_text}" if rem_text else ""
        txt = f"Task: repair. {grid_part} Goal: {goal_delta} Candidate: {cand_str} Feedback: {fb}{rem_seg}"
        return txt, s_idx, g_idx
    raise ContractError(f"Unknown task_type {task_type!r}")


# 分词器把文字转成整数。逐个试编码，确认每个地图符号在这个上下文里恰好占一个编号。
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


# 同一个方向词在句首和空格后可能有不同的编码。CPAT 生成第一步和后续步骤时分别查这两张表。
def get_action_token_tables(tokenizer: Any) -> Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]:
    """Return (first_token_seqs, cont_token_seqs) for canonical actions (handles T5 SP & BART BPE)."""
    first_seqs: Dict[str, Tuple[int, ...]] = {}
    cont_seqs: Dict[str, Tuple[int, ...]] = {}
    probe = tokenizer.encode("up", add_special_tokens=False)
    for act in CANONICAL_ACTIONS:
        f_ids = tuple(int(x) for x in tokenizer.encode(act, add_special_tokens=False))
        # 先编码 up 加当前动作，再去掉 up 的部分，得到带前导空格的后续动作编码。
        c_full = tokenizer.encode(f"up {act}", add_special_tokens=False)
        if c_full[: len(probe)] != probe or len(c_full) <= len(probe):
            raise ContractError(f"Continuation tokenization mismatch for {act!r}: {c_full}")
        first_seqs[act] = f_ids
        cont_seqs[act] = tuple(int(x) for x in c_full[len(probe) :])
    return first_seqs, cont_seqs


# 构造规划器训练时的标准输出。要求一个动作对应一个 token，以便逐步对齐监督标签。
def encode_action_target_ids(tokenizer: Any, actions: Sequence[str]) -> List[int]:
    """Encode plain action sequence into exact decoder label IDs + EOS (1 token/action on T5/BART)."""
    first_seqs, cont_seqs = get_action_token_tables(tokenizer)
    ids: List[int] = []
    for i, act in enumerate(actions):
        seq = first_seqs[act] if i == 0 else cont_seqs[act]
        if len(seq) != 1:
            raise ContractError(f"Expected single-token action {act!r}, got {seq}")
        ids.append(seq[0])
    # 在路线末尾加结束符 EOS，模型也要学习什么时候停止。
    ids.append(int(tokenizer.eos_token_id))
    return ids


# 在长输入中找到一段固定文字的 token 序列，返回它的起始下标，供后面定位地图和候选动作。
def _find_subseq(haystack: Sequence[int], needle: Sequence[int]) -> int:
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if list(haystack[i : i + n]) == list(needle):
            return i
    raise ContractError(f"Prefix token sequence {needle} not found in encoded prompt.")


# 把整段提示词变成 token 编号，同时记下格子和动作的位置。engine 会把这些信息打包交给模型。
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
    # 重复方向词会占更多位置，所以 alpha_unary 默认允许 512 个 token，其他格式默认 256 个。
    eff_max = (
        int(max_length)
        if max_length is not None
        else (ALPHA_UNARY_MAX_LEN if repr_mode == "alpha_unary" else DEFAULT_MAX_LEN)
    )
    text, s_idx, g_idx = render_prompt(
        task, task_type, repr_mode=repr_mode, shift=shift, candidate=candidate, feedback=feedback, rem_text=rem_text
    )
    # 完整编码后检查长度和未知词。直接截断可能把终点、后半段路线或修复反馈删掉。
    ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=True, truncation=False)]
    if len(ids) > eff_max:
        raise ContractError(f"Prompt length {len(ids)} exceeds max_length {eff_max}.")
    if tokenizer.unk_token_id is not None and int(tokenizer.unk_token_id) in ids:
        raise ContractError(f"UNK token found in encoded prompt: {text}")

    # 只有 beta 输入里有逐格地图。其他表示把 canvas_pos 留空。
    canvas_pos: Optional[List[int]] = None
    if repr_mode == "beta":
        sym_ids = get_symbol_token_ids(tokenizer)
        valid_cell_ids = {sym_ids[k] for k in ("W", "O", "B", "S", "G")}
        bar_id = sym_ids["|"]
        grid_pref = tokenizer.encode(f"Task: {task_type}. Grid:", add_special_tokens=False)
        start_c = _find_subseq(ids, grid_pref) + len(grid_pref)
        canvas_pos = []
        cursor = start_c
        # 按行扫过 81 个格子。每行之间还要跳过一个竖线，否则第二行开始的所有下标都会错位。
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

    # 在 Candidate 字段后定位动作，避免误把目标位移里的 right 当成候选路线的一步。
    action_pos: List[int] = []
    if candidate:
        # 保留字段名前的空格，让分词结果与它在完整句子里的编码相同。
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

    # 此时一条样本还没有补齐长度，所有输入位置都有效。组批时才会给补齐的位置填 0。
    return EncodedPrompt(ids, [1] * len(ids), canvas_pos, action_pos, s_idx, g_idx, shift)


# 先统一大小写和空格，保留不认识的动作，让执行器明确报告非法动作。
def parse_actions(text: str) -> List[str]:
    return [tok for tok in text.strip().lower().split() if tok]


# 把文字判定拆回“是否合法、首错步数、原因”。解析失败时返回空值，避免误判成有效路线。
def parse_verdict(text: str) -> Tuple[Optional[bool], Optional[int], Optional[str]]:
    s = text.strip().lower()
    if s == "valid":
        return True, None, None
    m = re.search(r"step\s*=\s*(\d+).*?reason\s*=\s*([a-z_ ]+)", s)
    if s.startswith("invalid") and m:
        reason = _REASON_ALIASES.get(m.group(2).strip())
        return False, int(m.group(1)), reason
    return None, None, None
