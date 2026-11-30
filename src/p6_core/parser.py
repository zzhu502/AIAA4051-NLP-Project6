"""Strict parsers, ST-CoT formatters, 5-gate S+ self-consistency, and feedback builders.

Implements v2.2 contract §3.1, §3.3, and §5.2:
- `parse_plan`: strip, lowercase, split on whitespace; never strips punctuation or splits merged words.
- `parse_verdict`: full-string exact match, B6 error priority (syntax > unknown_reason > step_range).
- `format_stcot_target` & `parse_cot_verdict`: unified `ParsedCotTrace` supporting both
  `indexed` (`0:0,0 1:1,0!`) and `compact` (`0,0 1,0!`) styles, with 5 zero-leakage online
  self-consistency gates (syntax, length/step alignment, terminal marker, public start, and
  step-by-step action-direction delta match).
- `extract_self_feedback`: derives S+ state feedback strictly from public candidate actions and
  model ST-CoT output (falling back to dual null coordinates on any left-side mismatch; never
  queries executor or gold_execution).
- `select_coord_null_sample_ids`: deterministic stratified 15% (210/1,400) coord-null mask.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .errors import ContractError, DatasetError
from .executor import MOVES
from .hashing import derive_seed, is_strict_int
from .types import (
    Coord,
    CotTraceEntry,
    ExecutionResult,
    Feedback,
    ParsedCotTrace,
    ParsedCotVerdict,
    ParsedVerdict,
    VALID_FEEDBACK_FORMATS,
    VALID_REASONS,
    VALID_STCOT_STYLES,
)

# Strict ASCII patterns (never match Unicode digits or extra text).
_STEP_RE = re.compile(r"^\s*step\s*=\s*([1-9][0-9]*)\s*$", re.ASCII)
_REASON_RE = re.compile(r"^\s*reason\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", re.ASCII)

_INDEXED_COORD_RE = re.compile(
    r"^([0-9]+):(-?[0-9]+),(-?[0-9]+)(=G|!)?$", re.ASCII
)
_INDEXED_SPECIAL_RE = re.compile(r"^([0-9]+):(\?|END!)$", re.ASCII)

_COMPACT_COORD_RE = re.compile(r"^(-?[0-9]+),(-?[0-9]+)(=G|!)?$", re.ASCII)
_COMPACT_SPECIAL_RE = re.compile(r"^(\?|END!)$", re.ASCII)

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
    """Strictly parse a model-generated action text into normalized lowercase tokens.

    Rules:
    - Non-string input raises DatasetError (distinguishes missing return from "").
    - Trim outer whitespace, lowercase, split on arbitrary whitespace.
    - Empty/whitespace-only string yields [].
    - Never removes punctuation, extracts code blocks, splits merged tokens
      (e.g. 'rightright'), or drops unknown words.
    """
    if not isinstance(raw_text, str):
        raise DatasetError(
            f"parse_plan requires str (use inference_error for missing output), got {type(raw_text).__name__}"
        )
    stripped = raw_text.strip()
    if not stripped:
        return []
    return stripped.lower().split()


def format_candidate_actions(
    actions: Sequence[str], *, numbered: bool = False
) -> str:
    """Format candidate actions for prompts (plain or 1-based step-indexed)."""
    if not actions:
        return "[empty]"
    if numbered:
        return " ".join(f"{i}:{tok}" for i, tok in enumerate(actions, start=1))
    return " ".join(actions)


def format_verdict(
    valid: bool, step: Optional[int] = None, reason: Optional[str] = None
) -> str:
    """Format canonical verification verdict text."""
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
    """Strictly parse a verification verdict string with B6 error-code priority.

    Priority: syntax > unknown_reason > step_range.
    - Only outer whitespace is stripped; spaces around `|` and `=` are permitted.
    - Case-sensitive: 'VALID' or 'Invalid' fails with syntax.
    - `step` must match ASCII `[1-9][0-9]*` (0, negative, leading zeros, END -> syntax).
    - `reason` must be one of the 4 canonical names (old aliases -> unknown_reason).
    - Action errors require `1 <= step <= L`; `goal_not_reached` requires `step == L + 1`.
    """
    if not isinstance(raw_text, str):
        raise DatasetError(f"parse_verdict requires str, got {type(raw_text).__name__}")
    if not is_strict_int(candidate_length) or candidate_length < 0:
        raise DatasetError(f"candidate_length must be int >= 0, got {candidate_length!r}")

    text = raw_text.strip()
    if text == "valid":
        return ParsedVerdict(
            parse_ok=True,
            valid=True,
            step=None,
            reason=None,
            parse_error_code=None,
            raw_text=raw_text,
        )

    parts = text.split("|")
    if len(parts) != 3 or parts[0].strip() != "invalid":
        return ParsedVerdict(
            parse_ok=False,
            valid=None,
            step=None,
            reason=None,
            parse_error_code="syntax",
            raw_text=raw_text,
        )

    step_match = _STEP_RE.match(parts[1])
    reason_match = _REASON_RE.match(parts[2])
    if step_match is None or reason_match is None:
        return ParsedVerdict(
            parse_ok=False,
            valid=None,
            step=None,
            reason=None,
            parse_error_code="syntax",
            raw_text=raw_text,
        )

    step_val = int(step_match.group(1))
    reason_val = reason_match.group(1)

    if reason_val not in VALID_REASONS:
        return ParsedVerdict(
            parse_ok=False,
            valid=None,
            step=None,
            reason=None,
            parse_error_code="unknown_reason",
            raw_text=raw_text,
        )

    if reason_val == "goal_not_reached":
        in_range = step_val == candidate_length + 1
    else:
        in_range = 1 <= step_val <= candidate_length

    if not in_range:
        return ParsedVerdict(
            parse_ok=False,
            valid=None,
            step=None,
            reason=None,
            parse_error_code="step_range",
            raw_text=raw_text,
        )

    return ParsedVerdict(
        parse_ok=True,
        valid=False,
        step=step_val,
        reason=reason_val,
        parse_error_code=None,
        raw_text=raw_text,
    )


def format_stcot_target(
    exec_result: ExecutionResult, style: str = "indexed"
) -> str:
    """Build deterministic ST-CoT verification target from an ExecutionResult.

    Supported styles:
    - 'indexed' (default): `0:0,0 1:1,0! || invalid | step=1 | reason=collision`
    - 'compact':           `0,0 1,0! || invalid | step=1 | reason=collision`
    """
    if style not in VALID_STCOT_STYLES:
        raise ContractError(f"Unsupported ST-CoT style {style!r}; expected {VALID_STCOT_STYLES}")

    tokens: List[str] = []
    prefix = lambda idx: f"{idx}:" if style == "indexed" else ""

    if exec_result.valid:
        last_idx = len(exec_result.trace) - 1
        for idx, (r, c) in enumerate(exec_result.trace):
            suffix = "=G" if idx == last_idx else ""
            tokens.append(f"{prefix(idx)}{r},{c}{suffix}")
        verdict_str = format_verdict(True)
    else:
        for idx, (r, c) in enumerate(exec_result.trace):
            tokens.append(f"{prefix(idx)}{r},{c}")
        step = exec_result.step
        reason = exec_result.reason
        if step is None or reason is None:
            raise ContractError("Invalid ExecutionResult missing step or reason.")
        if reason in ("collision", "out_of_bounds"):
            if exec_result.attempted_position is None:
                raise ContractError(f"{reason} requires attempted_position.")
            ar, ac = exec_result.attempted_position
            tokens.append(f"{prefix(step)}{ar},{ac}!")
        elif reason == "illegal_action":
            tokens.append(f"{prefix(step)}?")
        elif reason == "goal_not_reached":
            tokens.append(f"{prefix(step)}END!")
        else:
            raise ContractError(f"Unknown execution reason: {reason!r}")
        verdict_str = format_verdict(False, step=step, reason=reason)

    return f"{' '.join(tokens)} || {verdict_str}"


def _parse_trace_str(trace_raw: str, style: str) -> ParsedCotTrace:
    """Strictly parse the left-hand `<state_trace>` into a unified ParsedCotTrace."""
    if style not in VALID_STCOT_STYLES:
        raise ContractError(f"Unsupported ST-CoT style {style!r}")

    stripped = trace_raw.strip()
    if not stripped:
        return ParsedCotTrace(
            style=style,
            entries=(),
            terminal_marker=None,
            trace_parse_ok=False,
            trace_error_code="empty_trace",
            raw_trace=trace_raw,
        )

    raw_tokens = stripped.split()
    entries: List[CotTraceEntry] = []

    for pos_idx, tok in enumerate(raw_tokens):
        is_last = pos_idx == len(raw_tokens) - 1
        if style == "indexed":
            m_coord = _INDEXED_COORD_RE.match(tok)
            if m_coord is not None:
                step_num_str, r_str, c_str, marker = m_coord.groups()
                # Reject leading zeros like "01" (except "0" itself).
                if len(step_num_str) > 1 and step_num_str.startswith("0"):
                    return ParsedCotTrace(
                        style, (), None, False, "leading_zero_step", trace_raw
                    )
                if marker is not None and not is_last:
                    return ParsedCotTrace(
                        style, (), None, False, "non_terminal_marker", trace_raw
                    )
                entries.append(
                    CotTraceEntry(
                        step_index=int(step_num_str),
                        coord=(int(r_str), int(c_str)),
                        marker=marker,
                    )
                )
                continue

            m_spec = _INDEXED_SPECIAL_RE.match(tok)
            if m_spec is not None:
                step_num_str, marker = m_spec.groups()
                if len(step_num_str) > 1 and step_num_str.startswith("0"):
                    return ParsedCotTrace(
                        style, (), None, False, "leading_zero_step", trace_raw
                    )
                if not is_last:
                    return ParsedCotTrace(
                        style, (), None, False, "non_terminal_marker", trace_raw
                    )
                entries.append(
                    CotTraceEntry(step_index=int(step_num_str), coord=None, marker=marker)
                )
                continue

            return ParsedCotTrace(
                style, (), None, False, "malformed_trace_token", trace_raw
            )

        # style == "compact"
        m_coord = _COMPACT_COORD_RE.match(tok)
        if m_coord is not None:
            r_str, c_str, marker = m_coord.groups()
            if marker is not None and not is_last:
                return ParsedCotTrace(
                    style, (), None, False, "non_terminal_marker", trace_raw
                )
            entries.append(
                CotTraceEntry(
                    step_index=pos_idx,
                    coord=(int(r_str), int(c_str)),
                    marker=marker,
                )
            )
            continue

        m_spec = _COMPACT_SPECIAL_RE.match(tok)
        if m_spec is not None:
            (marker,) = m_spec.groups()
            if not is_last:
                return ParsedCotTrace(
                    style, (), None, False, "non_terminal_marker", trace_raw
                )
            entries.append(CotTraceEntry(step_index=pos_idx, coord=None, marker=marker))
            continue

        return ParsedCotTrace(
            style, (), None, False, "malformed_trace_token", trace_raw
        )

    # First entry (step 0) must carry a coordinate (cannot be ? or END!).
    if entries[0].coord is None:
        return ParsedCotTrace(style, (), None, False, "missing_start_coord", trace_raw)

    terminal_marker = entries[-1].marker
    if terminal_marker is None:
        return ParsedCotTrace(
            style, tuple(entries), None, False, "missing_terminal_marker", trace_raw
        )

    return ParsedCotTrace(
        style=style,
        entries=tuple(entries),
        terminal_marker=terminal_marker,
        trace_parse_ok=True,
        trace_error_code=None,
        raw_trace=trace_raw,
    )


def _check_online_consistency(
    trace: ParsedCotTrace,
    verdict: ParsedVerdict,
    candidate_length: int,
    public_start: Optional[Sequence[int]],
    candidate_actions: Optional[Sequence[str]],
) -> Tuple[bool, Optional[str]]:
    """Run all 5 zero-leakage online self-consistency checks for ST-CoT / S+.

    Uses ONLY the model output plus public inputs `(public_start, candidate_actions)`.
    Never reads grid obstacles, goal, or executor truth.
    """
    # Gate 1: both right-hand verdict and left-hand trace parsed cleanly.
    if not verdict.parse_ok:
        return False, "verdict_parse_error"
    if not trace.trace_parse_ok:
        return False, trace.trace_error_code or "trace_parse_error"

    # Gate 2: trace length and consecutive step indices align with L / step.
    expected_last_step = candidate_length if verdict.valid else verdict.step
    assert expected_last_step is not None
    if len(trace.entries) - 1 != expected_last_step:
        return False, "trace_length_mismatch"
    for idx, entry in enumerate(trace.entries):
        if entry.step_index != idx:
            return False, "step_index_sequence_mismatch"

    # Gate 3: terminal marker matches predicted verdict/reason.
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

    # Gate 4: trace start matches public start coordinate (when provided).
    start_coord = trace.entries[0].coord
    if start_coord is None:
        return False, "missing_start_coord"
    if public_start is not None:
        if start_coord != (public_start[0], public_start[1]):
            return False, "start_coord_mismatch"

    # Gate 5: every coordinate transition is 4-adjacent AND matches public candidate action.
    for t in range(1, len(trace.entries)):
        curr = trace.entries[t].coord
        if curr is None:
            # Terminal ? or END! ends the coordinate chain cleanly at step-1.
            break
        prev = trace.entries[t - 1].coord
        if prev is None:
            return False, "broken_coord_chain"
        dr = curr[0] - prev[0]
        dc = curr[1] - prev[1]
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
    """Strictly parse `<state_trace> || <standard_verdict>` under dual-mode rules.

    - Requires `||` to appear exactly once (otherwise parse_ok=False, error='syntax').
    - Right-hand side is passed verbatim to strict `parse_verdict`.
    - Left-hand side is parsed into unified `ParsedCotTrace` and audited against
      all 5 zero-leakage online self-consistency gates.
    """
    if not isinstance(raw_text, str):
        raise DatasetError(f"parse_cot_verdict requires str, got {type(raw_text).__name__}")
    if candidate_actions is not None and len(candidate_actions) != candidate_length:
        raise DatasetError(
            f"candidate_actions length {len(candidate_actions)} != candidate_length {candidate_length}"
        )

    if raw_text.count("||") != 1:
        bad_verdict = ParsedVerdict(
            parse_ok=False,
            valid=None,
            step=None,
            reason=None,
            parse_error_code="syntax",
            raw_text=raw_text,
        )
        bad_trace = ParsedCotTrace(
            style=style,
            entries=(),
            terminal_marker=None,
            trace_parse_ok=False,
            trace_error_code="missing_or_duplicate_delimiter",
            raw_trace="",
        )
        return ParsedCotVerdict(
            verdict=bad_verdict,
            trace=bad_trace,
            has_single_delimiter=False,
            trace_verdict_consistent=False,
            consistency_error="missing_or_duplicate_delimiter",
            strict_parse_ok=False,
            raw_text=raw_text,
        )

    trace_raw, verdict_raw = raw_text.split("||")
    verdict = parse_verdict(verdict_raw, candidate_length)
    trace = _parse_trace_str(trace_raw, style=style)
    consistent, consistency_err = _check_online_consistency(
        trace=trace,
        verdict=verdict,
        candidate_length=candidate_length,
        public_start=public_start,
        candidate_actions=candidate_actions,
    )
    strict_ok = verdict.parse_ok and trace.trace_parse_ok and consistent

    return ParsedCotVerdict(
        verdict=verdict,
        trace=trace,
        has_single_delimiter=True,
        trace_verdict_consistent=consistent,
        consistency_error=consistency_err,
        strict_parse_ok=strict_ok,
        raw_text=raw_text,
    )


def check_trace_exact_match(
    cot_verdict: ParsedCotVerdict, gold_exec: ExecutionResult
) -> bool:
    """Offline diagnostic: check whether parsed ST-CoT coordinates exactly match gold_exec."""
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


def _format_coord_or_null(coord: Optional[Coord]) -> str:
    if coord is None:
        return "null"
    return f"[{coord[0]},{coord[1]}]"


def format_feedback_text(
    *,
    format_name: str,
    step: int,
    reason: str,
    failed_action: Optional[str] = None,
    last_safe_position: Optional[Coord] = None,
    attempted_position: Optional[Coord] = None,
) -> str:
    """Render canonical single-line feedback text for repair prompts."""
    if format_name not in VALID_FEEDBACK_FORMATS:
        raise ContractError(
            f"Unsupported feedback format {format_name!r}; expected {VALID_FEEDBACK_FORMATS}"
        )
    base = format_verdict(False, step=step, reason=reason)
    if format_name == "basic":
        return base
    if failed_action is None:
        raise ContractError(f"format={format_name!r} requires failed_action.")
    if format_name == "minus":
        return f"{base} | failed_action={failed_action}"
    if format_name == "state_null":
        lsp_str = "null"
        ap_str = "null"
    else:
        lsp_str = _format_coord_or_null(last_safe_position)
        ap_str = _format_coord_or_null(attempted_position)
    return (
        f"{base} | failed_action={failed_action}"
        f" | last_safe_position={lsp_str}"
        f" | attempted_position={ap_str}"
    )


def assert_feedback_whitelist(payload: Mapping[str, Any]) -> None:
    """Reject any feedback payload containing forbidden oracle or metadata keys."""
    leaked = _FORBIDDEN_FEEDBACK_KEYS.intersection(payload.keys())
    if leaked:
        raise ContractError(
            f"Forbidden oracle/metadata keys leaked into feedback payload: {sorted(leaked)}"
        )


def build_executor_feedback(
    exec_result: ExecutionResult,
    format_name: str = "state",
) -> Feedback:
    """Build whitelisted executor-origin feedback from an invalid ExecutionResult."""
    if exec_result.valid:
        raise ContractError("Cannot build repair feedback for a valid ExecutionResult.")
    assert exec_result.step is not None and exec_result.reason is not None
    lsp = None if format_name in ("basic", "minus", "state_null") else exec_result.last_safe_position
    ap = None if format_name in ("basic", "minus", "state_null") else exec_result.attempted_position
    fa = None if format_name == "basic" else exec_result.failed_action
    text = format_feedback_text(
        format_name=format_name,
        step=exec_result.step,
        reason=exec_result.reason,
        failed_action=fa,
        last_safe_position=lsp,
        attempted_position=ap,
    )
    return Feedback(
        origin="executor",
        format=format_name,
        text=text,
        verdict={
            "valid": False,
            "step": exec_result.step,
            "reason": exec_result.reason,
        },
        failed_action=fa,
        last_safe_position=lsp,
        attempted_position=ap,
        coords_usable=(format_name == "state" and lsp is not None),
    )


def extract_self_feedback(
    verdict_obj: ParsedVerdict | ParsedCotVerdict,
    candidate_actions: Sequence[str],
    format_name: str = "state",
) -> Feedback:
    """Build self-origin repair feedback strictly from model verification output.

    Zero-leakage rules:
    - Only callable when the right-hand verdict is `parse_ok=True` and `valid=False`.
    - Never touches TaskView.cells, TaskView.goal, executor, or gold_execution.
    - For `ParsedCotVerdict` in `state` mode: if all 5 online self-consistency checks
      pass, extracts `last_safe_position` (and `attempted_position` for `!`) directly
      from the model's own trace; otherwise safely degrades to dual `null` coordinates
      (`coords_usable=False`) while keeping `step`, `reason`, and `failed_action`.
    """
    if isinstance(verdict_obj, ParsedCotVerdict):
        if not verdict_obj.parse_ok or verdict_obj.valid is not False:
            raise ContractError(
                "extract_self_feedback requires a parse_ok invalid verdict."
            )
        step = verdict_obj.step
        reason = verdict_obj.reason
        assert step is not None and reason is not None
        fa = "END" if reason == "goal_not_reached" else candidate_actions[step - 1]
        if format_name == "basic":
            lsp = None
            ap = None
            usable = False
            eff_fmt = "basic"
            fa_out: Optional[str] = None
        elif format_name == "minus":
            lsp = None
            ap = None
            usable = False
            eff_fmt = "minus"
            fa_out = fa
        elif format_name == "state_null":
            lsp = None
            ap = None
            usable = False
            eff_fmt = "state_null"
            fa_out = fa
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
                eff_fmt = "state"
            else:
                lsp = None
                ap = None
                usable = False
                eff_fmt = "state_null"
        else:
            raise ContractError(f"Unsupported feedback format {format_name!r}")
    else:
        if not verdict_obj.parse_ok or verdict_obj.valid is not False:
            raise ContractError(
                "extract_self_feedback requires a parse_ok invalid verdict."
            )
        step = verdict_obj.step
        reason = verdict_obj.reason
        assert step is not None and reason is not None
        fa = "END" if reason == "goal_not_reached" else candidate_actions[step - 1]
        eff_fmt = "basic" if format_name == "basic" else ("minus" if format_name == "minus" else "state_null")
        fa_out = None if eff_fmt == "basic" else fa
        lsp = None
        ap = None
        usable = False

    text = format_feedback_text(
        format_name=eff_fmt,
        step=step,
        reason=reason,
        failed_action=fa_out,
        last_safe_position=lsp,
        attempted_position=ap,
    )
    return Feedback(
        origin="self",
        format=eff_fmt,
        text=text,
        verdict={"valid": False, "step": step, "reason": reason},
        failed_action=fa_out,
        last_safe_position=lsp,
        attempted_position=ap,
        coords_usable=usable,
    )


def select_coord_null_sample_ids(
    repair_reason_by_id: Mapping[str, str],
    *,
    ratio: float = 0.15,
    base_seed: int = 405106,
) -> Set[str]:
    """Deterministically select stratified `ratio` (default 15% = 210/1,400) repair IDs
    whose two coordinate fields are both masked to `null` during M1/M3 repair training.

    Distribution across the 4 canonical reasons (fixed order):
    On 1,400 samples (350 each), total = 210 -> [53, 53, 52, 52].
    """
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

    present_reasons = [r for r in VALID_REASONS if by_reason[r]]
    n_groups = len(present_reasons)
    if n_groups == 0:
        return set()

    # Exact stratified allocation matching proportional shares with deterministic remainder.
    quotas: Dict[str, int] = {}
    allocated = 0
    raw_shares = [
        (r, (len(by_reason[r]) / total_n) * target_total) for r in present_reasons
    ]
    for r, share in raw_shares:
        q = min(len(by_reason[r]), int(share))
        quotas[r] = q
        allocated += q

    remainder = target_total - allocated
    # Distribute remainder by largest fractional part, breaking ties by fixed VALID_REASONS order.
    ranked = sorted(
        raw_shares,
        key=lambda item: (-(item[1] - int(item[1])), VALID_REASONS.index(item[0])),
    )
    for r, _ in ranked:
        if remainder <= 0:
            break
        if quotas[r] < len(by_reason[r]):
            quotas[r] += 1
            remainder -= 1

    selected: Set[str] = set()
    for r in present_reasons:
        ids = list(by_reason[r])
        rng = random.Random(derive_seed(base_seed, "coord_null_mask_v22", r))
        rng.shuffle(ids)
        selected.update(ids[: quotas[r]])
    return selected
