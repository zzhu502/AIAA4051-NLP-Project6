#!/usr/bin/env python3
"""Full-corpus tokenizer benchmark for Flan-T5-small, Flan-T5-base, and BART-base (v2.2 §3.3).

Measures across all practice splits (train/dev/test_id/test_ood):
- Input & target token length distributions (min / P50 / P95 / P99 / max) with & without special tokens.
- Direct comparison of `stcot-indexed` vs `stcot-compact` (plus direct verify, generate, basic/state repair).
- Zero `<unk>` verification and exact round-trip encode -> decode verification (string + strict parser).
- Reproduction of the `[S4]` single-example collision probe (`0:0,0 1:1,0!` vs `0,0 1,0!`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoTokenizer

from p6_core import (
    VALID_SPLITS,
    parse_cot_verdict,
    parse_plan,
    parse_verdict,
)
from p6_models.dataset_io import load_split_bundle
from p6_models.prompt_builder import PromptBuilder

DEFAULT_MODELS = (
    "google/flan-t5-small",
    "google/flan-t5-base",
    "facebook/bart-base",
)


def _percentile(values: Sequence[int], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(s[lo])
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _summarize_lengths(lengths: Sequence[int]) -> Dict[str, Any]:
    if not lengths:
        return {"n": 0}
    return {
        "n": len(lengths),
        "min": min(lengths),
        "p50": round(_percentile(lengths, 0.50), 2),
        "p95": round(_percentile(lengths, 0.95), 2),
        "p99": round(_percentile(lengths, 0.99), 2),
        "max": max(lengths),
        "mean": round(sum(lengths) / len(lengths), 2),
    }


def _check_texts(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    parser_mode: str = "none",
    cand_lengths: Sequence[int] | None = None,
    cot_style: str | None = None,
) -> Dict[str, Any]:
    lens_with_spec: List[int] = []
    lens_no_spec: List[int] = []
    unk_id = tokenizer.unk_token_id
    unk_count = 0
    unk_examples: List[str] = []
    exact_roundtrip_fail = 0
    roundtrip_fail_examples: List[Dict[str, str]] = []
    parser_roundtrip_fail = 0

    for i, text in enumerate(texts):
        ids_spec = tokenizer.encode(text, add_special_tokens=True)
        ids_nospec = tokenizer.encode(text, add_special_tokens=False)
        lens_with_spec.append(len(ids_spec))
        lens_no_spec.append(len(ids_nospec))

        if unk_id is not None and (unk_id in ids_spec or unk_id in ids_nospec):
            unk_count += 1
            if len(unk_examples) < 5:
                unk_examples.append(text)

        decoded = tokenizer.decode(ids_spec, skip_special_tokens=True)
        # Normalize only outer whitespace (SentencePiece/BPE may emit/trim leading space)
        if decoded.strip() != text.strip():
            exact_roundtrip_fail += 1
            if len(roundtrip_fail_examples) < 5:
                roundtrip_fail_examples.append({"orig": text, "decoded": decoded})

        if parser_mode == "plan":
            if parse_plan(decoded) != parse_plan(text):
                parser_roundtrip_fail += 1
        elif parser_mode == "verdict":
            assert cand_lengths is not None
            p_orig = parse_verdict(text, cand_lengths[i])
            p_dec = parse_verdict(decoded, cand_lengths[i])
            if not (p_orig.parse_ok and p_dec.parse_ok and p_orig.valid == p_dec.valid and p_orig.step == p_dec.step and p_orig.reason == p_dec.reason):
                parser_roundtrip_fail += 1
        elif parser_mode == "stcot":
            assert cand_lengths is not None and cot_style is not None
            p_orig = parse_cot_verdict(text, cand_lengths[i], style=cot_style)
            p_dec = parse_cot_verdict(decoded, cand_lengths[i], style=cot_style)
            if not (
                p_orig.strict_parse_ok
                and p_dec.strict_parse_ok
                and p_orig.valid == p_dec.valid
                and p_orig.step == p_dec.step
                and p_orig.reason == p_dec.reason
                and p_orig.trace.coords_prefix() == p_dec.trace.coords_prefix()
                and p_orig.trace.terminal_marker == p_dec.trace.terminal_marker
            ):
                parser_roundtrip_fail += 1

    return {
        "with_special": _summarize_lengths(lens_with_spec),
        "without_special": _summarize_lengths(lens_no_spec),
        "unk_sample_count": unk_count,
        "unk_examples": unk_examples,
        "exact_roundtrip_fail_count": exact_roundtrip_fail,
        "roundtrip_fail_examples": roundtrip_fail_examples,
        "parser_roundtrip_fail_count": parser_roundtrip_fail,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark ST-CoT formats on official HF tokenizers.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/practice/data_prac_v22"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/practice/tokenizer_benchmark_v22.json"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=VALID_SPLITS,
        default=list(VALID_SPLITS),
        help="Splits to inspect (use `--splits train dev` on formal datasets while test splits remain sealed).",
    )
    args = parser.parse_args(argv)

    pb = PromptBuilder()
    selected_splits = tuple(dict.fromkeys(args.splits))

    # Collect selected splits once (pure CPU; never loads unrequested sealed splits!)
    buckets: Dict[str, Dict[str, List[Any]]] = {
        "generate": {"inputs": [], "targets": []},
        "verify_direct_plain": {"inputs": [], "targets": [], "cand_lens": []},
        "verify_direct_numbered": {"inputs": [], "targets": [], "cand_lens": []},
        "verify_stcot_indexed_plain": {"inputs": [], "targets": [], "cand_lens": []},
        "verify_stcot_indexed_numbered": {"inputs": [], "targets": [], "cand_lens": []},
        "verify_stcot_compact_plain": {"inputs": [], "targets": [], "cand_lens": []},
        "verify_stcot_compact_numbered": {"inputs": [], "targets": [], "cand_lens": []},
        "repair_basic": {"inputs": [], "targets": []},
        "repair_state_with_15pct_null": {"inputs": [], "targets": []},
    }
    by_split_stcot: Dict[str, Dict[str, List[Any]]] = {
        sp: {"indexed_targets": [], "compact_targets": [], "cand_lens": []}
        for sp in selected_splits
    }

    for sp in selected_splits:
        bundle = load_split_bundle(args.dataset_dir, sp, include_private_targets=True)
        assert bundle.targets_by_id is not None

        # 15% deterministic coord-null mask on train repair split
        coord_null_ids = (
            pb.build_repair_coord_null_mask(
                bundle.samples_by_task["repair"],
                bundle.targets_by_id,
                ratio=0.15,
                base_seed=405106,
            )
            if sp == "train"
            else set()
        )

        for s in bundle.samples_by_task["generate"]:
            ex = pb.export_training_example(
                sample_record=s,
                target_record=bundle.targets_by_id[s["sample_id"]],
                task=bundle.tasks_by_hash[s["task_hash"]],
            )
            buckets["generate"]["inputs"].append(ex["input_text"])
            buckets["generate"]["targets"].append(ex["target_text"])

        for s in bundle.samples_by_task["verify"]:
            tgt = bundle.targets_by_id[s["sample_id"]]
            tv = bundle.tasks_by_hash[s["task_hash"]]
            clen = len(s["candidate_actions"])
            for numbered, ntag in ((False, "plain"), (True, "numbered")):
                ex_d = pb.export_training_example(
                    sample_record=s, target_record=tgt, task=tv,
                    verify_cot_style=None, numbered_actions=numbered,
                )
                buckets[f"verify_direct_{ntag}"]["inputs"].append(ex_d["input_text"])
                buckets[f"verify_direct_{ntag}"]["targets"].append(ex_d["target_text"])
                buckets[f"verify_direct_{ntag}"]["cand_lens"].append(clen)

                ex_i = pb.export_training_example(
                    sample_record=s, target_record=tgt, task=tv,
                    verify_cot_style="indexed", numbered_actions=numbered,
                )
                buckets[f"verify_stcot_indexed_{ntag}"]["inputs"].append(ex_i["input_text"])
                buckets[f"verify_stcot_indexed_{ntag}"]["targets"].append(ex_i["target_text"])
                buckets[f"verify_stcot_indexed_{ntag}"]["cand_lens"].append(clen)

                ex_c = pb.export_training_example(
                    sample_record=s, target_record=tgt, task=tv,
                    verify_cot_style="compact", numbered_actions=numbered,
                )
                buckets[f"verify_stcot_compact_{ntag}"]["inputs"].append(ex_c["input_text"])
                buckets[f"verify_stcot_compact_{ntag}"]["targets"].append(ex_c["target_text"])
                buckets[f"verify_stcot_compact_{ntag}"]["cand_lens"].append(clen)

                if not numbered:
                    by_split_stcot[sp]["indexed_targets"].append(ex_i["target_text"])
                    by_split_stcot[sp]["compact_targets"].append(ex_c["target_text"])
                    by_split_stcot[sp]["cand_lens"].append(clen)

        for s in bundle.samples_by_task["repair"]:
            tgt = bundle.targets_by_id[s["sample_id"]]
            tv = bundle.tasks_by_hash[s["task_hash"]]
            ex_b = pb.export_training_example(
                sample_record=s, target_record=tgt, task=tv, repair_use_state=False,
            )
            buckets["repair_basic"]["inputs"].append(ex_b["input_text"])
            buckets["repair_basic"]["targets"].append(ex_b["target_text"])

            ex_s = pb.export_training_example(
                sample_record=s,
                target_record=tgt,
                task=tv,
                repair_use_state=True,
                coord_null_ids=coord_null_ids,
            )
            buckets["repair_state_with_15pct_null"]["inputs"].append(ex_s["input_text"])
            buckets["repair_state_with_15pct_null"]["targets"].append(ex_s["target_text"])

    s4_probes = {
        "bracketed": "0:[0,0] 1:[1,0]! || invalid | step=1 | reason=collision",
        "indexed": "0:0,0 1:1,0! || invalid | step=1 | reason=collision",
        "compact": "0,0 1,0! || invalid | step=1 | reason=collision",
    }

    report: Dict[str, Any] = {
        "dataset_dir": str(args.dataset_dir),
        "splits_checked": list(selected_splits),
        "models": {},
    }

    for model_id in args.models:
        tok = AutoTokenizer.from_pretrained(model_id)
        s4_res: Dict[str, Any] = {}
        for k, txt in s4_probes.items():
            ids_ns = tok.encode(txt, add_special_tokens=False)
            ids_sp = tok.encode(txt, add_special_tokens=True)
            dec = tok.decode(ids_sp, skip_special_tokens=True)
            s4_res[k] = {
                "len_no_special": len(ids_ns),
                "len_with_special": len(ids_sp),
                "unk_count": sum(1 for tid in ids_sp if tok.unk_token_id is not None and tid == tok.unk_token_id),
                "exact_roundtrip": dec.strip() == txt.strip(),
            }

        model_res: Dict[str, Any] = {
            "vocab_size": tok.vocab_size,
            "unk_token_id": tok.unk_token_id,
            "s4_collision_probe": s4_res,
            "all_splits_combined": {},
            "stcot_targets_by_split": {},
        }

        for bname, bdata in buckets.items():
            in_stats = _check_texts(tok, bdata["inputs"], parser_mode="none")
            if bname.startswith("generate") or bname.startswith("repair"):
                pmode, cstyle = "plan", None
            elif bname.startswith("verify_direct"):
                pmode, cstyle = "verdict", None
            elif "indexed" in bname:
                pmode, cstyle = "stcot", "indexed"
            else:
                pmode, cstyle = "stcot", "compact"

            tgt_stats = _check_texts(
                tok,
                bdata["targets"],
                parser_mode=pmode,
                cand_lengths=bdata.get("cand_lens"),
                cot_style=cstyle,
            )
            model_res["all_splits_combined"][bname] = {
                "inputs": in_stats,
                "targets": tgt_stats,
            }

        for sp in selected_splits:
            model_res["stcot_targets_by_split"][sp] = {
                "indexed": _check_texts(
                    tok,
                    by_split_stcot[sp]["indexed_targets"],
                    parser_mode="stcot",
                    cand_lengths=by_split_stcot[sp]["cand_lens"],
                    cot_style="indexed",
                ),
                "compact": _check_texts(
                    tok,
                    by_split_stcot[sp]["compact_targets"],
                    parser_mode="stcot",
                    cand_lengths=by_split_stcot[sp]["cand_lens"],
                    cot_style="compact",
                ),
            }

        report["models"][model_id] = model_res

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console summary table
    print("=== [S4] Single-Example Collision Probe (no special / with special) ===")
    for mid, mres in report["models"].items():
        p = mres["s4_collision_probe"]
        print(
            f"{mid:24s} | bracketed={p['bracketed']['len_no_special']}/{p['bracketed']['len_with_special']} "
            f"| indexed={p['indexed']['len_no_special']}/{p['indexed']['len_with_special']} "
            f"| compact={p['compact']['len_no_special']}/{p['compact']['len_with_special']}"
        )

    n_ver = len(buckets["verify_direct_plain"]["inputs"])
    print(f"\n=== Checked Splits ({'/'.join(selected_splits)}: {n_ver} verify records) ===")
    for mid, mres in report["models"].items():
        print(f"\n[{mid}]")
        for bname in (
            "generate",
            "verify_direct_plain",
            "verify_stcot_indexed_plain",
            "verify_stcot_indexed_numbered",
            "verify_stcot_compact_plain",
            "repair_basic",
            "repair_state_with_15pct_null",
        ):
            bd = mres["all_splits_combined"][bname]
            ins = bd["inputs"]
            tgts = bd["targets"]
            print(
                f"  {bname:30s} | IN(spec) P50={ins['with_special']['p50']:5.1f} P95={ins['with_special']['p95']:5.1f} MAX={ins['with_special']['max']:3d} unk={ins['unk_sample_count']} "
                f"| TGT(spec) P50={tgts['with_special']['p50']:5.1f} P95={tgts['with_special']['p95']:5.1f} MAX={tgts['with_special']['max']:3d} "
                f"(noSpec P95={tgts['without_special']['p95']:5.1f}) unk={tgts['unk_sample_count']} rtFail={tgts['exact_roundtrip_fail_count']} parseFail={tgts['parser_roundtrip_fail_count']}"
            )


if __name__ == "__main__":
    main()
