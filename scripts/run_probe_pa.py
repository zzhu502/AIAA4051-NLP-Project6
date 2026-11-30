#!/usr/bin/env python3
"""Controlled practice-track sub-probe P-A: Full-path state repair vs `keep p | <suffix>` (v2.2 §3.3(3)).

Trains a reversible `keep p | <suffix>` state-repair head on the exact same 1,400 train
repair samples (with the identical deterministic 15% stratified coord-null mask), where
each gold label `(p, suffix)` uses the LONGEST feasible prefix `cand[:p]` that can still
be completed to a global shortest path of length `L*` (allowing `p=0` full-path fallback).

Evaluates head-to-head against full-path state repair (`M1`) on `dev` (`N=70`) under BOTH:
- `E+` (executor diagnosis)
- `S+` (ST-CoT verifier diagnosis), stratified by verifier localization:
  `early` (pred_step < gold_step), `exact` (pred_step == gold_step),
  `late` (pred_step > gold_step), and `missed` (false-accept / parse-error).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from p6_core import (
    TaskView,
    build_executor_feedback,
    execute,
    extract_self_feedback,
    forbid_online_executor,
    parse_cot_verdict,
    parse_plan,
    shortest_path,
)
from p6_models import PromptBuilder
from p6_models.dataset_io import load_split_bundle
from p6_models.hf_runner import DecodingConfig, HFModelRunner
from p6_models.trainer import _TokenizedSeq2SeqDataset

_KEEP_RE = re.compile(r"^\s*keep\s+(0|[1-9][0-9]*)\s*\|(.*)$", re.ASCII)

PA_REPAIR_TEMPLATE = (
    "[REP-KEEP]\n{grid_text}Candidate plan: {candidate_text}\n"
    "Feedback: {feedback_text}\n"
    "Task: Output 'keep P | SUFFIX' where P is the number of leading candidate actions to keep "
    "(use P=0 to rewrite from Start) and SUFFIX is the remaining action sequence from [up, down, left, right].\n"
    "Answer:"
)


def compute_longest_optimal_prefix(
    task: TaskView,
    candidate_actions: Sequence[str],
    shortest_length: int,
) -> Tuple[int, List[str]]:
    """Return `(p, suffix)` with maximal `p` such that `cand[:p] + suffix` is valid and length `L*`."""
    best_p = 0
    best_suffix = list(shortest_path(task) or [])

    # Prefix p can only be kept if executing cand[:p] is feasible (no collision/OOB/illegal)
    # and shortest_path from resulting position has length L* - p.
    for p in range(1, min(len(candidate_actions), shortest_length) + 1):
        prefix = list(candidate_actions[:p])
        res = execute(task, prefix)
        if not res.feasible:
            break
        pos_p = res.trace[-1]
        if pos_p == task.goal:
            if p == shortest_length:
                best_p = p
                best_suffix = []
            continue
        rem_budget = shortest_length - p
        if rem_budget <= 0:
            continue
        sub_task = TaskView(
            height=task.height,
            width=task.width,
            cells=task.cells,
            start=pos_p,
            goal=task.goal,
        )
        sub_path = shortest_path(sub_task)
        if sub_path is not None and len(sub_path) == rem_budget:
            best_p = p
            best_suffix = list(sub_path)
    return best_p, best_suffix


def format_keep_suffix_target(p: int, suffix: Sequence[str]) -> str:
    if suffix:
        return f"keep {p} | {' '.join(suffix)}"
    return f"keep {p} |"


def parse_keep_suffix(
    raw_text: str, candidate_actions: Sequence[str]
) -> Tuple[bool, Optional[int], Optional[List[str]]]:
    """Strictly parse `keep P | SUFFIX` and reconstruct full actions `cand[:P] + suffix`."""
    m = _KEEP_RE.match(raw_text.strip())
    if m is None:
        return False, None, None
    p = int(m.group(1))
    if p < 0 or p > len(candidate_actions):
        return False, None, None
    suffix_acts = parse_plan(m.group(2))
    return True, p, list(candidate_actions[:p]) + suffix_acts


def render_pa_prompt(
    pb: PromptBuilder,
    task: TaskView,
    cand: Sequence[str],
    fb_text: str,
    *,
    numbered_actions: bool = False,
) -> str:
    from p6_core.parser import format_candidate_actions

    return PA_REPAIR_TEMPLATE.format(
        grid_text=pb.render_grid(task),
        candidate_text=format_candidate_actions(cand, numbered=numbered_actions),
        feedback_text=fb_text,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P-A keep-prefix vs full-path repair probe on dev.")
    parser.add_argument("--model-id", default="google/flan-t5-small")
    parser.add_argument("--dataset-dir", type=Path, default=Path("artifacts/practice/data_prac_v22"))
    parser.add_argument("--matrix-dir", type=Path, required=True, help="Completed M0-M3 matrix output dir.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cot-style", default="indexed")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--numbered-actions", action="store_true")
    parser.add_argument("--seed", type=int, default=405106)
    args = parser.parse_args()

    out_root = args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    pb = PromptBuilder()

    train_bundle = load_split_bundle(args.dataset_dir, "train", include_private_targets=True)
    dev_bundle = load_split_bundle(args.dataset_dir, "dev", include_private_targets=True)
    assert train_bundle.targets_by_id is not None and dev_bundle.targets_by_id is not None

    coord_null_ids = pb.build_repair_coord_null_mask(
        train_bundle.samples_by_task["repair"],
        train_bundle.targets_by_id,
        ratio=0.15,
        base_seed=args.seed,
    )

    def _build_pa_pairs(bundle, apply_mask: bool) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for s in bundle.samples_by_task["repair"]:
            sid = s["sample_id"]
            tv = bundle.tasks_by_hash[s["task_hash"]]
            cand = s["candidate_actions"]
            tgt = bundle.targets_by_id[sid]
            gold_exec = execute(tv, cand)
            fb_fmt = "state_null" if (apply_mask and sid in coord_null_ids) else "state"
            fb = build_executor_feedback(gold_exec, format_name=fb_fmt)
            p_opt, suf_opt = compute_longest_optimal_prefix(tv, cand, int(tgt["shortest_length"]))
            rows.append(
                {
                    "sample_id": sid,
                    "input_text": render_pa_prompt(pb, tv, cand, fb.text, numbered_actions=args.numbered_actions),
                    "target_text": format_keep_suffix_target(p_opt, suf_opt),
                    "gold_p": p_opt,
                }
            )
        return rows

    train_pairs = _build_pa_pairs(train_bundle, apply_mask=True)
    dev_pairs = _build_pa_pairs(dev_bundle, apply_mask=False)
    rng = random.Random(args.seed)
    rng.shuffle(train_pairs)

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_id)

    def _tok_ds(pairs):
        out = []
        for ex in pairs:
            enc = tok(ex["input_text"], add_special_tokens=True, truncation=False)
            lab = tok(text_target=ex["target_text"], add_special_tokens=True, truncation=False)
            assert tok.unk_token_id not in enc["input_ids"], f"unk in input: {ex['input_text']}"
            assert tok.unk_token_id not in lab["input_ids"], f"unk in target: {ex['target_text']}"
            out.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lab["input_ids"]})
        return _TokenizedSeq2SeqDataset(out)

    train_ds = _tok_ds(train_pairs)
    dev_ds = _tok_ds(dev_pairs)

    ckpt_dir = out_root / "final_model"
    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())

    if not ckpt_dir.is_dir():
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_id)
        if args.grad_checkpointing:
            model.config.use_cache = False
            model.gradient_checkpointing_enable()
        import math

        steps_per_ep = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
        total_steps = int(math.ceil(steps_per_ep * args.epochs))
        targs = Seq2SeqTrainingArguments(
            output_dir=str(out_root / "trainer_work"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=16,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            weight_decay=0.01,
            warmup_steps=int(round(total_steps * 0.06)),
            bf16=use_bf16,
            gradient_checkpointing=args.grad_checkpointing,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",
            seed=args.seed,
            data_seed=args.seed,
        )
        trainer = Seq2SeqTrainer(
            model=model,
            args=targs,
            train_dataset=train_ds,
            eval_dataset=dev_ds,
            processing_class=tok,
            data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100, pad_to_multiple_of=8 if use_cuda else None),
        )
        trainer.train()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(ckpt_dir))
        tok.save_pretrained(str(ckpt_dir))
        import shutil
        shutil.rmtree(out_root / "trainer_work", ignore_errors=True)
        del trainer, model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    # Load M1's ST-CoT verifier, M1's full-path state repair, and P-A keep-prefix repair
    ver_ckpt = args.matrix_dir / "checkpoints" / f"pt_verify_stcot_{args.cot_style}" / "final_model"
    full_rep_ckpt = args.matrix_dir / "checkpoints" / "pt_repair_state" / "final_model"
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    dev_obj = torch.device("cuda" if use_cuda else "cpu")

    ver_runner = HFModelRunner.from_pretrained(
        ver_ckpt,
        base_model_id=args.model_id,
        decoding=DecodingConfig(dtype="bfloat16" if use_bf16 else "float32"),
        device=dev_obj,
    )
    full_runner = HFModelRunner.from_pretrained(
        full_rep_ckpt,
        base_model_id=args.model_id,
        decoding=DecodingConfig(dtype="bfloat16" if use_bf16 else "float32"),
        device=dev_obj,
    )
    pa_model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt_dir), dtype=dtype).to(dev_obj).eval()

    def _run_pa_infer(prompt_text: str) -> Tuple[str, int]:
        enc = tok(prompt_text, return_tensors="pt", truncation=False).to(dev_obj)
        with torch.inference_mode():
            out = pa_model.generate(
                **enc,
                do_sample=False,
                num_beams=1,
                max_new_tokens=32,
                max_length=None,
                min_new_tokens=0,
                no_repeat_ngram_size=0,
                repetition_penalty=1.0,
                length_penalty=1.0,
            )
        seq = out[0].tolist()
        out_toks = len([t for t in seq[1:] if tok.pad_token_id is None or t != tok.pad_token_id])
        return tok.decode(out[0], skip_special_tokens=True), out_toks

    # Evaluate on dev 70 controlled repair samples under E+ and S+
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "all_E+": [],
        "all_S+": [],
        "S+_early": [],
        "S+_exact": [],
        "S+_late": [],
        "S+_missed": [],
    }

    for s in dev_bundle.samples_by_task["repair"]:
        sid = s["sample_id"]
        tv = dev_bundle.tasks_by_hash[s["task_hash"]]
        cand = s["candidate_actions"]
        gold_exec = execute(tv, cand)
        gold_step = int(gold_exec.step)

        # 1. E+ executor feedback
        fb_e = build_executor_feedback(gold_exec, format_name="state")
        full_p_e = pb.render_repair(tv, cand, fb_e, use_state_template=True, numbered_actions=args.numbered_actions)
        full_call_e = full_runner.repair_plan(tv, cand, fb_e, full_p_e, sample_id=sid, request_id=f"pa:e:full:{sid}")
        full_valid_e = execute(tv, parse_plan(full_call_e.raw_text or "")).valid

        pa_raw_e, pa_toks_e = _run_pa_infer(render_pa_prompt(pb, tv, cand, fb_e.text, numbered_actions=args.numbered_actions))
        pa_ok_e, pa_p_e, pa_acts_e = parse_keep_suffix(pa_raw_e, cand)
        pa_valid_e = execute(tv, pa_acts_e).valid if (pa_ok_e and pa_acts_e is not None) else False
        buckets["all_E+"].append(
            {
                "sample_id": sid,
                "full_valid": full_valid_e,
                "full_out_tokens": full_call_e.output_tokens or 0,
                "pa_parse_ok": pa_ok_e,
                "pa_p": pa_p_e,
                "pa_valid": pa_valid_e,
                "pa_out_tokens": pa_toks_e,
            }
        )

        # 2. S+ self-verification (strictly inside forbid_online_executor)
        with forbid_online_executor("P-A S+ probe"):
            vp = pb.render_verify(tv, cand, cot_style=args.cot_style, numbered_actions=args.numbered_actions)
            vcall = ver_runner.verify_plan(tv, cand, vp, sample_id=sid, request_id=f"pa:s:ver:{sid}")
            parsed_v = parse_cot_verdict(
                vcall.raw_text or "", len(cand), style=args.cot_style,
                public_start=tv.start, candidate_actions=cand,
            )
            if not parsed_v.parse_ok or parsed_v.valid is True:
                stratum = "S+_missed"
                full_valid_s, full_toks_s = False, 0
                pa_ok_s, pa_p_s, pa_valid_s, pa_toks_s = True, None, False, 0
            else:
                pred_step = int(parsed_v.step)
                if pred_step < gold_step:
                    stratum = "S+_early"
                elif pred_step == gold_step:
                    stratum = "S+_exact"
                else:
                    stratum = "S+_late"
                fb_s = extract_self_feedback(parsed_v, cand, format_name="state")
                full_p_s = pb.render_repair(tv, cand, fb_s, use_state_template=True, numbered_actions=args.numbered_actions)
                full_call_s = full_runner.repair_plan(tv, cand, fb_s, full_p_s, sample_id=sid, request_id=f"pa:s:full:{sid}")
                full_acts_s = parse_plan(full_call_s.raw_text or "")
                full_toks_s = full_call_s.output_tokens or 0

                pa_raw_s, pa_toks_s = _run_pa_infer(render_pa_prompt(pb, tv, cand, fb_s.text, numbered_actions=args.numbered_actions))
                pa_ok_s, pa_p_s, pa_acts_s = parse_keep_suffix(pa_raw_s, cand)
                # Exit guard before offline execution
                full_valid_s = None
                pa_valid_s = None

        if stratum != "S+_missed":
            full_valid_s = execute(tv, full_acts_s).valid
            pa_valid_s = execute(tv, pa_acts_s).valid if (pa_ok_s and pa_acts_s is not None) else False

        rec_s = {
            "sample_id": sid,
            "stratum": stratum,
            "full_valid": bool(full_valid_s),
            "full_out_tokens": full_toks_s,
            "pa_parse_ok": pa_ok_s,
            "pa_p": pa_p_s,
            "pa_valid": bool(pa_valid_s),
            "pa_out_tokens": pa_toks_s,
        }
        buckets["all_S+"].append(rec_s)
        buckets[stratum].append(rec_s)

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "full_sr": round(sum(1 for r in rows if r["full_valid"]) / n, 4),
            "pa_sr": round(sum(1 for r in rows if r["pa_valid"]) / n, 4),
            "pa_parse_error_rate": round(sum(1 for r in rows if not r["pa_parse_ok"]) / n, 4),
            "pa_p0_rollback_rate": round(sum(1 for r in rows if r["pa_p"] == 0) / n, 4),
            "full_mean_out_tokens": round(sum(r["full_out_tokens"] for r in rows) / n, 2),
            "pa_mean_out_tokens": round(sum(r["pa_out_tokens"] for r in rows) / n, 2),
        }

    report = {
        "model_id": args.model_id,
        "train_gold_p0_ratio": round(sum(1 for r in train_pairs if r["gold_p"] == 0) / len(train_pairs), 4),
        "strata": {k: _agg(v) for k, v in buckets.items()},
    }
    (out_root / "probe_pa_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    ver_runner.release_cuda_memory()
    full_runner.release_cuda_memory()


if __name__ == "__main__":
    main()
