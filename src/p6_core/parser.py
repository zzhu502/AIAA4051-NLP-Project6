"""Strict parsers, Indexed ST-CoT formatter/parser, 5-gate zero-leakage self-consistency,
15% stratified coord-null masking, and synced-null `delta_to_goal` feedback builders.

Zero third-party dependencies.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .executor import (
    ContractError,
    Coord,
    CotTraceEntry,
    DatasetError,
    ExecutionResult,
    Feedback,
    MOVES,
    ParsedCotTrace,
    ParsedCotVerdict,
    ParsedVerdict,
    VALID_FEEDBACK_FORMATS,
    VALID_REASONS,
    VALID_STCOT_STYLES,
    derive_seed,
    is_strict_int,
)

_STEP_RE = re.compile(r"^\s*step\s*=\s*([1-9][0-9]*)\s*$", re.ASCII)
_REASON_RE = re.compile(r"^\s*reason\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", re.ASCII)
_INDEXED_COORD_RE = re.compile(r"^([0-9]+):(-?[0-9]+),(-?[0-9]+)(=G|!)?$", re.ASCII)
_INDEXED_SPECIAL_RE = re.compile(r"^([0-9]+):(\?|END!)$", re.ASCII)

_FORBIDDEN_FEEDBACK_KEYS = frozenset(
    {
        "reference_actions",
        "shortest_length",
        "gold_execution",
        "perturbations",
        "edit_log",
        "next_action",
        "shortest_suffix",
        "second_error",
        "candidate_kind",
        "split",
    }
)


def parse_plan(raw_text: str) -> List[str]:
    """Strictly parse action text: strip, lowercase, split whitespace; never clean or split words."""
    if not isinstance(raw_text, str):
        raise DatasetError(f"parse_plan requires str, got {type(raw_text).__name__}")
    stripped = raw_text.strip()
    return [] if not stripped else stripped.lower().split()


def parse_interleaved_plan(raw_text: str) -> Tuple[List[str], bool]:
    """Parse optional `<interleaved_trace> || <actions>` output for ST-CoT generate/repair probes."""
    if not isinstance(raw_text, str):
        raise DatasetError(f"parse_interleaved_plan requires str, got {type(raw_text).__name__}")
    if raw_text.count("||") == 1:
        _, right = raw_text.split("||")
        return parse_plan(right), True
    return parse_plan(raw_text), False


def format_interleaved_plan_target(
    start: Coord,
    actions: Sequence[str],
    *,
    goal: Optional[Coord] = None,
) -> str:
    """Format deterministic interleaved state-action target: `0:r,c act 1:r,c ... || act ...`."""
    r, c = start
    parts: List[str] = [f"0:{r},{c}"]
    for step_idx, act in enumerate(actions, start=1):
        dr, dc = MOVES[act]
        r, c = r + dr, c + dc
        suffix = "=G" if (goal is not None and step_idx == len(actions) and (r, c) == goal) else ""
        parts.append(act)
        parts.append(f"{step_idx}:{r},{c}{suffix}")
    return f"{' '.join(parts)} || {' '.join(actions)}"


def format_candidate_actions(actions: Sequence[str], *, numbered: bool = False) -> str:
    """Format an action list as space-separated tokens, optionally 1-indexed (`1:up 2:right`) for ST-CoT."""
    if not actions:
        return "[empty]"
    if numbered:
        return " ".join(f"{i}:{tok}" for i, tok in enumerate(actions, start=1))
    return " ".join(actions)


def format_verdict(valid: bool, step: Optional[int] = None, reason: Optional[str] = None) -> str:
    """Format canonical verification verdict (`valid` or `invalid | step=t | reason=r`)."""
    if valid:
        if step is not None or reason is not None:
            raise ContractError("valid verdict must have step=None and reason=None.")
        return "valid"
    if not is_strict_int(step) or step < 1:
        raise ContractError(f"invalid verdict requires positive int step, got {step!r}")
    if reason not in VALID_REASONS:
        raise ContractError(f"Invalid reason {reason!r}; must be in {VALID_REASONS}")
    return f"invalid | step={step} | reason={reason}"


def parse_verdict(raw_text: str, candidate_length: int) -> ParsedVerdict:
    """Strictly parse verification verdict with error priority: syntax > unknown_reason > step_range."""
    if not isinstance(raw_text, str):
        raise DatasetError(f"parse_verdict requires str, got {type(raw_text).__name__}")
    if not is_strict_int(candidate_length) or candidate_length < 0:
        raise DatasetError(f"candidate_length must be int >= 0, got {candidate_length!r}")

    text = raw_text.strip()
    if text == "valid":
        return ParsedVerdict(True, True, None, None, None, raw_text)

    parts = text.split("|")
    if len(parts) != 3 or parts[0].strip() != "invalid":
        return ParsedVerdict(False, None, None, None, "syntax", raw_text)

    step_match = _STEP_RE.match(parts[1])
    reason_match = _REASON_RE.match(parts[2])
    if step_match is None or reason_match is None:
        return ParsedVerdict(False, None, None, None, "syntax", raw_text)

    step_val = int(step_match.group(1))
    reason_val = reason_match.group(1)
    if reason_val not in VALID_REASONS:
        return ParsedVerdict(False, None, None, None, "unknown_reason", raw_text)

    in_range = (
        step_val == candidate_length + 1
        if reason_val == "goal_not_reached"
        else 1 <= step_val <= candidate_length
    )
    if not in_range:
        return ParsedVerdict(False, None, None, None, "step_range", raw_text)

    return ParsedVerdict(True, False, step_val, reason_val, None, raw_text)


def format_stcot_target(exec_result: ExecutionResult, style: str = "indexed") -> str:
    """Build deterministic Indexed ST-CoT target: `0:r,c 1:r,c! || invalid | step=...`."""
    if style not in VALID_STCOT_STYLES:
        raise ContractError(f"Unsupported ST-CoT style {style!r}; expected {VALID_STCOT_STYLES}")

    tokens: List[str] = []
    if exec_result.valid:
        last_idx = len(exec_result.trace) - 1
        for idx, (r, c) in enumerate(exec_result.trace):
            tokens.append(f"{idx}:{r},{c}{'=G' if idx == last_idx else ''}")
        verdict_str = format_verdict(True)
    else:
        for idx, (r, c) in enumerate(exec_result.trace):
            tokens.append(f"{idx}:{r},{c}")
        step, reason = exec_result.step, exec_result.reason
        if step is None or reason is None:
            raise ContractError("Invalid ExecutionResult missing step or reason.")
        if reason in ("collision", "out_of_bounds"):
            if exec_result.attempted_position is None:
                raise ContractError(f"{reason} requires attempted_position.")
            ar, ac = exec_result.attempted_position
            tokens.append(f"{step}:{ar},{ac}!")
        elif reason == "illegal_action":
            tokens.append(f"{step}:?")
        elif reason == "goal_not_reached":
            tokens.append(f"{step}:END!")
        else:
            raise ContractError(f"Unknown execution reason: {reason!r}")
        verdict_str = format_verdict(False, step=step, reason=reason)
    return f"{' '.join(tokens)} || {verdict_str}"


def _parse_trace_str(trace_raw: str, style: str = "indexed") -> ParsedCotTrace:
    if style not in VALID_STCOT_STYLES:
        raise ContractError(f"Unsupported ST-CoT style {style!r}")
    stripped = trace_raw.strip()
    if not stripped:
        return ParsedCotTrace(style, (), None, False, "empty_trace", trace_raw)

    raw_tokens = stripped.split()
    entries: List[CotTraceEntry] = []
    for pos_idx, tok in enumerate(raw_tokens):
        is_last = pos_idx == len(raw_tokens) - 1
        m_coord = _INDEXED_COORD_RE.match(tok)
        if m_coord is not None:
            step_str, r_str, c_str, marker = m_coord.groups()
            if len(step_str) > 1 and step_str.startswith("0"):
                return ParsedCotTrace(style, (), None, False, "leading_zero_step", trace_raw)
            if marker is not None and not is_last:
                return ParsedCotTrace(style, (), None, False, "non_terminal_marker", trace_raw)
            entries.append(CotTraceEntry(int(step_str), (int(r_str), int(c_str)), marker))
            continue

        m_spec = _INDEXED_SPECIAL_RE.match(tok)
        if m_spec is not None:
            step_str, marker = m_spec.groups()
            if len(step_str) > 1 and step_str.startswith("0"):
                return ParsedCotTrace(style, (), None, False, "leading_zero_step", trace_raw)
            if not is_last:
                return ParsedCotTrace(style, (), None, False, "non_terminal_marker", trace_raw)
            entries.append(CotTraceEntry(int(step_str), None, marker))
            continue

        return ParsedCotTrace(style, (), None, False, "malformed_trace_token", trace_raw)

    if entries[0].coord is None:
        return ParsedCotTrace(style, (), None, False, "missing_start_coord", trace_raw)
    terminal_marker = entries[-1].marker
    if terminal_marker is None:
        return ParsedCotTrace(style, tuple(entries), None, False, "missing_terminal_marker", trace_raw)
    return ParsedCotTrace(style, tuple(entries), terminal_marker, True, None, trace_raw)


def _check_online_consistency(
    trace: ParsedCotTrace,
    verdict: ParsedVerdict,
    candidate_length: int,
    public_start: Optional[Sequence[int]],
    candidate_actions: Optional[Sequence[str]],
) -> Tuple[bool, Optional[str]]:
    """5 zero-leakage online self-consistency checks using ONLY model output + public inputs."""
    # Gate 1: both verdict and trace parse cleanly
    if not verdict.parse_ok:
        return False, "verdict_parse_error"
    if not trace.trace_parse_ok:
        return False, trace.trace_error_code or "trace_parse_error"

    # Gate 2: length & consecutive 0-based indices align with L / step
    expected_last_step = candidate_length if verdict.valid else verdict.step
    assert expected_last_step is not None
    if len(trace.entries) - 1 != expected_last_step:
        return False, "trace_length_mismatch"
    for idx, entry in enumerate(trace.entries):
        if entry.step_index != idx:
            return False, "step_index_sequence_mismatch"

    # Gate 3: terminal marker matches predicted verdict/reason
    expected_marker = (
        "=G"
        if verdict.valid
        else (
            "!"
            if verdict.reason in ("collision", "out_of_bounds")
            else ("?" if verdict.reason == "illegal_action" else "END!")
        )
    )
    if trace.terminal_marker != expected_marker:
        return False, "terminal_marker_mismatch"

    # Gate 4: t=0 matches public start
    start_coord = trace.entries[0].coord
    if start_coord is None:
        return False, "missing_start_coord"
    if public_start is not None and start_coord != (public_start[0], public_start[1]):
        return False, "start_coord_mismatch"

    # Gate 5: every coordinate step is 4-adjacent and matches the corresponding public action
    for t in range(1, len(trace.entries)):
        curr = trace.entries[t].coord
        if curr is None:
            break
        prev = trace.entries[t - 1].coord
        if prev is None:
            return False, "broken_coord_chain"
        dr, dc = curr[0] - prev[0], curr[1] - prev[1]
        if abs(dr) + abs(dc) != 1:
            return False, "non_adjacent_transition"
        if candidate_actions is not None:
            if t - 1 >= len(candidate_actions):
                return False, "action_index_out_of_range"
            act = candidate_actions[t - 1]
            if act not in MOVES:
                return False, "coord_step_on_illegal_action"
            if (dr, dc) != MOVES[act]:
                return False, "action_direction_mismatch"

    return True, None


def parse_cot_verdict(
    raw_text: str,
    candidate_length: int,
    *,
    style: str = "indexed",
    public_start: Optional[Sequence[int]] = None,
    candidate_actions: Optional[Sequence[str]] = None,
) -> ParsedCotVerdict:
    """Parse an Indexed ST-CoT output (`<trace> || <verdict>`) and run all 5 zero-leakage consistency gates."""
    if not isinstance(raw_text, str):
        raise DatasetError(f"parse_cot_verdict requires str, got {type(raw_text).__name__}")
    if candidate_actions is not None and len(candidate_actions) != candidate_length:
        raise DatasetError(
            f"candidate_actions length {len(candidate_actions)} != candidate_length {candidate_length}"
        )
    if raw_text.count("||") != 1:
        bad_v = ParsedVerdict(False, None, None, None, "syntax", raw_text)
        bad_t = ParsedCotTrace(style, (), None, False, "missing_or_duplicate_delimiter", "")
        return ParsedCotVerdict(bad_v, bad_t, False, False, "missing_or_duplicate_delimiter", False, raw_text)

    trace_raw, verdict_raw = raw_text.split("||")
    verdict = parse_verdict(verdict_raw, candidate_length)
    trace = _parse_trace_str(trace_raw, style=style)
    consistent, err = _check_online_consistency(trace, verdict, candidate_length, public_start, candidate_actions)
    strict_ok = verdict.parse_ok and trace.trace_parse_ok and consistent
    return ParsedCotVerdict(verdict, trace, True, consistent, err, strict_ok, raw_text)


def check_trace_exact_match(cot_verdict: ParsedCotVerdict, gold_exec: ExecutionResult) -> bool:
    """Offline diagnostic check testing whether predicted ST-CoT coordinates and terminal marker exactly match gold."""
    if not cot_verdict.trace.trace_parse_ok or not cot_verdict.verdict.parse_ok:
        return False
    expected_coords: List[Coord] = list(gold_exec.trace)
    if (
        not gold_exec.valid
        and gold_exec.reason in ("collision", "out_of_bounds")
        and gold_exec.attempted_position is not None
    ):
        expected_coords.append(gold_exec.attempted_position)
    expected_marker = (
        "=G"
        if gold_exec.valid
        else (
            "!"
            if gold_exec.reason in ("collision", "out_of_bounds")
            else ("?" if gold_exec.reason == "illegal_action" else "END!")
        )
    )
    return (
        list(cot_verdict.trace.coords_prefix()) == expected_coords
        and cot_verdict.trace.terminal_marker == expected_marker
    )


def _fmt_coord(coord: Optional[Coord]) -> str:
    return "null" if coord is None else f"[{coord[0]},{coord[1]}]"


def assert_feedback_whitelist(payload: Mapping[str, Any]) -> None:
    """Reject any feedback dictionary containing forbidden oracle fields (e.g., `reference_actions`, `next_action`)."""
    leaked = _FORBIDDEN_FEEDBACK_KEYS.intersection(payload.keys())
    if leaked:
        raise ContractError(f"Forbidden oracle/metadata keys leaked into feedback: {sorted(leaked)}")


def format_feedback_text(
    *,
    format_name: str,
    step: int,
    reason: str,
    failed_action: Optional[str] = None,
    last_safe_position: Optional[Coord] = None,
    attempted_position: Optional[Coord] = None,
    delta_to_goal: Optional[Coord] = None,
    include_delta_to_goal: bool = False,
) -> str:
    """Render canonical single-line repair feedback with strict synced-null protection."""
    if format_name not in VALID_FEEDBACK_FORMATS:
        raise ContractError(f"Unsupported feedback format {format_name!r}")
    base = format_verdict(False, step=step, reason=reason)
    if format_name == "basic":
        return base
    if failed_action is None:
        raise ContractError(f"format={format_name!r} requires failed_action.")
    if format_name == "minus":
        return f"{base} | failed_action={failed_action}"

    # Sync-null invariant: whenever format is state_null OR last_safe_position is None,
    # last_safe_position, attempted_position, AND delta_to_goal MUST all be null.
    if format_name == "state_null" or last_safe_position is None:
        lsp_str = "null"
        ap_str = "null"
        dtg_str = "null"
    else:
        lsp_str = _fmt_coord(last_safe_position)
        ap_str = _fmt_coord(attempted_position)
        dtg_str = _fmt_coord(delta_to_goal)

    out = (
        f"{base} | failed_action={failed_action}"
        f" | last_safe_position={lsp_str}"
        f" | attempted_position={ap_str}"
    )
    if include_delta_to_goal:
        out += f" | delta_to_goal={dtg_str}"
    return out


def build_executor_feedback(
    exec_result: ExecutionResult,
    format_name: str = "state",
    *,
    public_goal: Optional[Coord] = None,
    include_delta_to_goal: bool = False,
) -> Feedback:
    """Build whitelisted executor feedback with strict 3-field synced-null invariant."""
    if exec_result.valid:
        raise ContractError("Cannot build repair feedback for a valid ExecutionResult.")
    assert exec_result.step is not None and exec_result.reason is not None
    if include_delta_to_goal and format_name == "state" and public_goal is None:
        raise ContractError("include_delta_to_goal=True in state mode requires public_goal.")

    if format_name in ("basic", "minus", "state_null"):
        lsp: Optional[Coord] = None
        ap: Optional[Coord] = None
        dtg: Optional[Coord] = None
    else:
        lsp = exec_result.last_safe_position
        ap = exec_result.attempted_position
        dtg = (
            (public_goal[0] - lsp[0], public_goal[1] - lsp[1])
            if (include_delta_to_goal and lsp is not None and public_goal is not None)
            else None
        )
    fa = None if format_name == "basic" else exec_result.failed_action
    text = format_feedback_text(
        format_name=format_name,
        step=exec_result.step,
        reason=exec_result.reason,
        failed_action=fa,
        last_safe_position=lsp,
        attempted_position=ap,
        delta_to_goal=dtg,
        include_delta_to_goal=include_delta_to_goal,
    )
    return Feedback(
        origin="executor",
        format=format_name,
        text=text,
        verdict={"valid": False, "step": exec_result.step, "reason": exec_result.reason},
        failed_action=fa,
        last_safe_position=lsp,
        attempted_position=ap,
        delta_to_goal=dtg,
        coords_usable=(format_name == "state" and lsp is not None),
    )


def extract_self_feedback(
    verdict_obj: ParsedVerdict | ParsedCotVerdict,
    candidate_actions: Sequence[str],
    format_name: str = "state",
    *,
    public_goal: Optional[Coord] = None,
    include_delta_to_goal: bool = False,
) -> Feedback:
    """Build self-origin feedback strictly from model output + public inputs (zero executor access).

    When any of the 5 consistency gates fails, degrades to `state_null` with ALL THREE of
    `last_safe_position`, `attempted_position`, and `delta_to_goal` synchronously set to `None`.
    """
    if not verdict_obj.parse_ok or verdict_obj.valid is not False:
        raise ContractError("extract_self_feedback requires a parse_ok invalid verdict.")
    step = verdict_obj.step
    reason = verdict_obj.reason
    assert step is not None and reason is not None
    fa = "END" if reason == "goal_not_reached" else candidate_actions[step - 1]

    lsp: Optional[Coord] = None
    ap: Optional[Coord] = None
    dtg: Optional[Coord] = None
    usable = False

    if isinstance(verdict_obj, ParsedCotVerdict):
        if format_name == "basic":
            eff_fmt, fa_out = "basic", None
        elif format_name == "minus":
            eff_fmt, fa_out = "minus", fa
        elif format_name == "state_null":
            eff_fmt, fa_out = "state_null", fa
        elif format_name == "state":
            fa_out = fa
            if verdict_obj.trace_verdict_consistent:
                lsp = verdict_obj.trace.entries[step - 1].coord
                ap = (
                    verdict_obj.trace.entries[step].coord
                    if reason in ("collision", "out_of_bounds")
                    else None
                )
                usable = lsp is not None
                if usable and include_delta_to_goal and public_goal is not None and lsp is not None:
                    dtg = (public_goal[0] - lsp[0], public_goal[1] - lsp[1])
                eff_fmt = "state" if usable else "state_null"
                if not usable:
                    lsp = ap = dtg = None
            else:
                eff_fmt = "state_null"
        else:
            raise ContractError(f"Unsupported feedback format {format_name!r}")
    else:
        eff_fmt = "basic" if format_name == "basic" else ("minus" if format_name == "minus" else "state_null")
        fa_out = None if eff_fmt == "basic" else fa

    text = format_feedback_text(
        format_name=eff_fmt,
        step=step,
        reason=reason,
        failed_action=fa_out,
        last_safe_position=lsp,
        attempted_position=ap,
        delta_to_goal=dtg,
        include_delta_to_goal=include_delta_to_goal,
    )
    return Feedback(
        origin="self",
        format=eff_fmt,
        text=text,
        verdict={"valid": False, "step": step, "reason": reason},
        failed_action=fa_out,
        last_safe_position=lsp,
        attempted_position=ap,
        delta_to_goal=dtg,
        coords_usable=usable,
    )


def select_coord_null_sample_ids(
    repair_reason_by_id: Mapping[str, str],
    *,
    ratio: float = 0.15,
    base_seed: int = 405106,
) -> Set[str]:
    """Deterministic stratified `ratio` (default 15%) coord-null mask across the 4 reasons."""
    if not (0.0 <= ratio <= 1.0):
        raise ContractError(f"ratio must be in [0, 1], got {ratio!r}")
    total_n = len(repair_reason_by_id)
    target_total = round(total_n * ratio)
    if target_total == 0:
        return set()

    by_reason: Dict[str, List[str]] = {r: [] for r in VALID_REASONS}
    for sid, reason in repair_reason_by_id.items():
        if reason not in by_reason:
            raise DatasetError(f"Invalid repair gold reason {reason!r} for {sid!r}")
        by_reason[reason].append(sid)
    for r in VALID_REASONS:
        by_reason[r].sort()

    present = [r for r in VALID_REASONS if by_reason[r]]
    if not present:
        return set()

    raw_shares = [(r, (len(by_reason[r]) / total_n) * target_total) for r in present]
    quotas = {r: min(len(by_reason[r]), int(s)) for r, s in raw_shares}
    rem = target_total - sum(quotas.values())
    ranked = sorted(raw_shares, key=lambda x: (-(x[1] - int(x[1])), VALID_REASONS.index(x[0])))
    for r, _ in ranked:
        if rem <= 0:
            break
        if quotas[r] < len(by_reason[r]):
            quotas[r] += 1
            rem -= 1

    selected: Set[str] = set()
    for r in present:
        ids = list(by_reason[r])
        rng = random.Random(derive_seed(base_seed, "coord_null_mask", r))
        rng.shuffle(ids)
        selected.update(ids[: quotas[r]])
    return selected
