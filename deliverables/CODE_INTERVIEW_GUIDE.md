# AIAA 4051 NLP Project 6 — Individual Code Interview Handbook (12% / 100 pts)

> **Scoring Structure (100 pts → 12% of course grade)**:
> - **Code Understanding (60 pts)**: **Q1 Core Implementation (20 pts)** · **Q2 Trace Reported Results (20 pts)** · **Q3 Behavior & Failures (20 pts)**.
> - **Code Readability (40 pts)**: Organization & Modularity (10) · Naming & Local Clarity (10) · Comments & Documentation (10) · Configuration & Experiment Traceability (10).
> - Every file path and line number below is verified directly against `HEAD` (post-`8315579`).

---

## Part 1 — Q1: Core Implementation Map (20 pts)

### 1.1 Architectural Boundary (Strongest Modularity Talking Point!)
- **`src/p6_core/` (100% pure Python stdlib, ZERO `torch`/`transformers` imports)**: Guarantees that data synthesis, hashing, symbolic execution, ST-CoT parsing, scoring, and cost accounting are completely deterministic, CPU-runnable in seconds, and immune to GPU/HF library drift.
- **`src/p6_models/` (PyTorch / Transformers 5.x layer)**: Prompt serialization, constrained decoding (`constrained.py` + `cpat.py`), HF runner (`hf_runner.py`), trainer with Option A resumable pilot (`trainer.py`), inference pipelines (`pipeline.py`), and statistical reporting (`reporting.py`).
- **`scripts/` (Orchestration CLI layer)**: `build_formal_data.py`, `run_pilot.py`, `run_formal_track.py`, `run_tier2_extensions.py`, `run_stage6_innovations.py`, `export_final_deliverables.py`.

### 1.2 Exact Module & Line Cheat-Sheet (Open Directly During Interview!)

| Subsystem | Exact File & Line | What It Does (30-Second Verbal Summary) |
| :--- | :--- | :--- |
| **Symbolic Executor & Online Guard** | `src/p6_core/executor.py:45` (`forbid_online_executor`), `:132` (`execute`), `:216` (`shortest_path`) | Context manager sets thread-local guard so any `execute()` inside `S`/`S+`/`cross_verifier` immediately raises `ContractError`. `execute()` checks failure priority: `illegal_action` → `out_of_bounds` → `collision` → `goal_not_reached`; distinguishes `feasible` vs. `valid` vs. `optimal`. |
| **Deterministic Hashing & Seeds** | `src/p6_core/hashing.py:34` (`canon`), `:75` (`compute_env_hash`), `:87` (`compute_task_hash`), `:111` (`compute_candidate_id`), `:125` (`derive_seed`) | Canonical JSON SHA-256 (rejects floats/bools) for environment/task/candidate identity; `derive_seed(base_seed, purpose, key)` isolates RNG streams so split assignment never perturbs edit sampling. |
| **Controlled Single & Double Edits** | `src/p6_core/edits.py:163` (`canonicalize_edit`), `:251` (`validate_double_edit_anchors`), `:273` (`replay_edits`), `:392` (`propose_single_error`), `:444` (`propose_double_error`) | Synthesizes single-error (`m=1`) and non-interfering double-error (`m=2`) candidates by replaying edits in **descending original-anchor order** (avoiding index shift corruption), verified by `verify_perturbation_replay()` (`:545`). |
| **ST-CoT Parser & 5 Self-Consistency Gates** | `src/p6_core/parser.py:357` (`_check_online_consistency`), `:430` (`parse_cot_verdict`), `:614` (`extract_self_feedback`), `:709` (`select_coord_null_sample_ids`) | Parses `0:r0,c0 1:r1,c1 ... \|\| verdict`. Checks 5 online gates using ONLY public `start` + candidate actions (zero obstacle lookup!); failed gates set `coords_usable=False` and fall back to `state_null` coordinates. `select_coord_null_sample_ids` deterministically picks the exact `210/1,400` masked train IDs (`1949fd58...`). |
| **Sample-ID Scorer & Invariants** | `src/p6_core/scorer.py:48` (`_align_predictions`), `:239` (`_compute_binary_macro_f1`), `:486` (`score_verification`), `:570` (`score_controlled_repair`), `:682` (`score_end_to_end`), `:759` (`compute_k1_to_k2_transitions`), `:831` (`paired_cluster_bootstrap_ci`) | `_align_predictions` joins strictly by `sample_id` (rejects duplicate/extra IDs; keeps missing IDs in denominator as `inference_error`). `compute_k1_to_k2_transitions` (`:809`) enforces `N_regressed == 0` for `E`/`E+`/`E_` conditions. `paired_cluster_bootstrap_ci` resamples by `env_hash` clusters. |
| **Dual-Cost Resource Ledger** | `src/p6_core/ledger.py:24` (`CostLedger`), `:76` (`summarize`) | Separates `cpu` / `gpu_4060ti_practice` / `gpu_4060ti_formal`, tracks `actual_spend` (`cache_hit=False`) vs. `standalone_equivalent_spend` (`cache_hit=False+True`), and separates peak VRAM allocated vs. reserved. |
| **Constrained Decoding & CPAT** | `src/p6_models/cpat.py:44` (`TabuEdge`), `:65` (`extract_cpat_tabu_edge`), `:113` (`route_violates_hard_bans`), `:140` (`CounterfactualTabuLogitsProcessor`), `:360` (`invoke_repair_with_cpat`) | Compiles executor/self error into `(prefix, banned_action)` (`EOS` for `goal_not_reached`). Builds exact multi-token subword tries (SentencePiece T5 + BPE BART) and masks ONLY the diverging token of banned edges to `-inf` (hard ban for `E+`) or `-lambda * weight` (soft penalty for `S+`, `H=empty`), flagging `cpat_infeasible` explicitly if allowed set is empty. |
| **Prompt Serialization (`coords` & `grid_only`)** | `src/p6_models/prompt_builder.py:97` (`render_grid_only_lines`), `:116` (`parse_grid_only_text`), `:162` (`PromptBuilder`) | Single source of truth for train & inference prompts (`template_bundle_hash` logged in every `train_manifest.json`); `coords` preserves bit-for-bit Stage 5 hash `7c0ca569...`; `grid_only` is round-trip lossless (`parse_grid_only_text(render_grid(tv)) == tv`). |
| **Inference Pipeline & Shared `G` Cache** | `src/p6_models/pipeline.py:146` (`InitialGenCache`), `:304` (`_run_iterative_repair_chain`), `:478` (`run_controlled_repair_panel`), `:637` (`run_end_to_end_panel`) | Regular Stage 5 / 6.1 / 6.2 `grid_only` panels share `G` via in-memory `InitialGenCache` (logging `cache_hit=True` for `S`/`E`/`S+`/`E+`). |
| **Stage 6.2 Zero-Retrain Gate & CPAT Runner** | `scripts/run_stage6_innovations.py:199` (`_verify_checkpoint_disk_hash`), `:322` (`validate_stage62_checkpoint`), `:866` (`_load_validated_g_predictions`), `:892` (`_load_source_g_costs_by_id`), `:957` (`_compute_arm_k1_to_k2_transitions`), `:2147` (pre-load dual gate) | Before calling `load_split_bundle`, recomputes `compute_checkpoint_hash` on disk for both `Coords-M3` & `Grid-Only M3`, validates template + 210-mask + config, imports `pred_e2e_G.jsonl` strictly by `sample_id`, replays shared-`G` & historical training costs as `cache_hit=True`, and enforces `E+__...` zero-regression. |

---

## Part 2 — Q2: Tracing Any Reported Number End-to-End (20 pts)

If the interviewer points to ANY number in the Report or Poster and says *"Prove to me how this number was computed and trace it back to raw predictions"*, follow this 4-step chain:

### Example Trace A: `test_ood` `Coords-M3 + CPAT` Controlled Repair K2 = `43/70` (`+21.43pp` vs. Greedy `28/70`)
1. **Report / Table**: `deliverables/final_tables.md` Table 6A contrasts (`43/59` Succ/Feas, `+21.43pp [+12.86, +30.00]`).
2. **Archived Summary JSON**: `artifacts/formal/tier2_stage6_innovations_gate2/stage62_summary.json` → `["innovation_a_cpat_coords_m3"]["test_ood"]["controlled_repair_cpat"]["ctrl_arm3_cpat_E+"]["k2"]["n_success"] == 43` (and `["paired_contrasts"]["ctrl_cpat_vs_greedy_k2"]`).
3. **Raw Per-Sample Predictions**: `artifacts/formal/tier2_stage6_innovations_gate2/cpat_coords_m3/test_ood/pred_ctrl_arm3_cpat_E+.jsonl` (70 rows, each with `sample_id`, `initial_actions`, `round1_actions`, `final_actions`, `rounds[*].added_hard_edge`, `final_execution`).
4. **Scoring & Statistical Code**:
   - Joined by `sample_id` against frozen `artifacts/formal/data_formal_v22/samples/repair_test_ood.jsonl` + `private/targets/test_ood.jsonl` inside `score_controlled_repair` (`src/p6_core/scorer.py:570`, `expected_denominator=70`).
   - Paired CI computed by `paired_cluster_bootstrap_ci` (`src/p6_core/scorer.py:831`) grouping the 70 samples into `42` `env_hash` clusters (`n_resamples=2000`, `base_seed=405106`).
   - Zero-regression checked via `_compute_arm_k1_to_k2_transitions` (`scripts/run_stage6_innovations.py:957`) passing `"E+__ctrl_arm3_cpat_E+"` into `src/p6_core/scorer.py:809`.

### Example Trace B: Gate 2 Resource Spend = `0.1725 GPU-h` Actual / `0.2588 GPU-h` Standalone (`620.88s` / `931.79s`)
1. **Raw Per-Call Ledger**: `artifacts/formal/tier2_stage6_innovations_gate2/cost_ledger_stage62.jsonl` (`21,445` unique records).
2. **Aggregation Code**: `CostLedger.summarize()` (`src/p6_core/ledger.py:76`) filters `not r.cache_hit` for `actual_spend` (`6,460` infer calls, `0` train steps, `620.88s`) vs. all records for `standalone_equivalent_spend` (`3,000` replayed Gate 1 Grid-Only train steps + `8,980` infer calls = `6,460` actual + `2,520` shared-`G` cache hits, `931.79s`).
3. **Exact Offline Executor Trace**: `6,760` offline calls = `4,480 eval_final` + `900 eval_r1` + `990 eval_in` (`src/p6_models/pipeline.py:801`) + `210 eval` (regen) + `180 eval_g`.

### Crucial Code-Precision Traps to State Honestly (Never Get Caught Bluffing!)
1. **`zip()` Question**: *"Did you avoid `zip()` everywhere in scoring?"*
   - **Honest Answer**: All public scoring entrypoints join predictions to frozen manifests strictly by `sample_id` via `_align_predictions()` (`src/p6_core/scorer.py:48`), rejecting duplicate/extra IDs and keeping missing IDs in the denominator. Inside the internal helper `_compute_binary_macro_f1()` (`src/p6_core/scorer.py:253`), there is one `zip(gold_labels, pred_labels)` strictly *after* asserting `len(gold_labels) == len(pred_labels)` on already-aligned arrays.
2. **Shared `G` Mechanism Question**: *"How is `G` shared across conditions?"*
   - **Honest Answer**: Two clean paths: regular panels (`Stage 5 / 6.1 / 6.2 grid_only`) use the in-memory `InitialGenCache` (`src/p6_models/pipeline.py:146`), while Stage 6.2 CPAT panels import the archived `pred_e2e_G.jsonl` strictly by `sample_id` (`scripts/run_stage6_innovations.py:866`) and replay exact per-sample `G` token/latency records from the source ledger (`:892`) with `cache_hit=True`.
3. **`forbid_online_executor()` Scope Question**: *"Does `forbid_online_executor()` wrap `G` too?"*
   - **Honest Answer**: It explicitly wraps all `S`/`S+` verification & self-feedback branches (`pipeline.py`, `run_stage6_innovations.py`) and the fixed-candidate `cross_verifier`. Standard `G` (`pipeline.py:664`) and standalone `verify` are not wrapped in that context manager, though every ledger empirically confirms `executor_calls_online == 0` for all of them.
4. **Upstream Executor Parity Question**: *"Are you 100% identical to PPNL's `executor-point-sg.py`?"*
   - **Honest Answer**: On all `1,504` unique canonical 4-action routes, **100% identical** (verified via Layer 2 AST + SHA-256 test). On `2/4` routes containing the injected `jump` token, upstream's permissive parser diverges; our contract intentionally enforces strict `illegal_action` classification (`DESIGN_v2.md:238`).

---

## Part 3 — Q3: Sharpest Examiner Questions & Bullet-Proof Answers (20 pts)

1. **Q: The executor already tells you the exact error — what did CPAT itself contribute?**
   - **A**: The executor only evaluates the current candidate and supplies text feedback (`step=t, reason=r`). Under standard greedy decoding (`arm0_greedy_E+`), the 77M model ignores that feedback and verbatim repeats the failed route `81.8%–96.0%` of the time. CPAT compiles the diagnosis into a prefix-action hard ban — forbidding `a_t` after prefix `(a_1..a_{t-1})` for collision/OOB, or forbidding `EOS` after `(a_1..a_L)` for `goal_not_reached` — while the model still chooses the next route. Our matched `WholePath-Ban` control (`arm2_wholepath_ban_E+`) proves the gain isn't just "force any different output": `WholePath-Ban` still keeps the failing prefix on `26/33, 20/25, 25/33` routes and gains `0` E2E rescues, whereas CPAT eliminates error-prefix repeats (`0%`) and gains `+20.00pp [+11.11, +28.99]` on `test_ood` Controlled Repair K=2 (`43` vs. `29/70`).
2. **Q: If `E+` guarantees zero regression, why did `test_ood` `arm3_cpat_E+` Feasible drop from `54/60` (K=1) to `49/60` (K=2)?**
   - **A**: Early stopping protects **`valid=True`** (reached goal safely), NOT `feasible=True, valid=False` (`goal_not_reached`). At K=1, valid was `35/60`; at K=2, valid strictly rose to `37/60` with **0 valid regressions**. Among the remaining `goal_not_reached` routes (feasible but invalid), banning `EOS` forced Round-2 extension: `7` routes stepped `out_of_bounds` (`True→False=7`, e.g., Case 4 `p6v22_test_ood_generate_00009`), while `2` infeasible routes became feasible (`False→True=2`), yielding net `-5` feasible (`54→49`).
3. **Q: If Gate 2 did zero retraining, why does the standalone table show `3,000` training steps and two different GPU-hour numbers?**
   - **A**: The `3,000` steps belong to Gate 1's `Grid-Only M3` training and are replayed into Gate 2's ledger with `cache_hit=True` so standalone-equivalent comparisons remain fair without double-counting Gate 1's GPU time into Gate 2's actual spend. Gate 2 actual incremental spend is `0` training steps, `6,460` inference calls, **`0.1725 GPU-h`** (`620.88s`), whereas standalone-equivalent is **`0.2588 GPU-h`** (`931.79s`). For a concrete marginal slice, Round 2 of `Coords-M3 CPAT` on `test_ood` took just `25` repair calls / `195` output tokens / `1.637s` for `+2` extra E2E rescues.
4. **Q: Why did 77M `Flan-T5-small` beat 248M `Flan-T5-base` in Stage 5 selection, yet lose under Stage 6.1 `M3`?**
   - **A**: Under Stage 5's `M0` per-task budget (only `1,200` generate / `1,400` verify / `1,400` repair examples, `3` epochs), 77M optimized faster at `lr=1e-3` (`Score_dev=0.3169` vs. `0.2857`), so per protocol we froze 77M strictly on `dev` without peeking at `M3` or test splits. In Stage 6.1's isolated appendix, once all 4,000 examples are pooled with ST-CoT (`M3`), 248M uses its extra capacity (`Score_dev=0.6924` vs. `0.6064`), but at `2×` training time (`363.5s` vs. `181.4s`) and `3×` peak VRAM (`4,778` vs. `1,595 MiB`), placing 77M cleanly on the compute-efficiency knee.
5. **Q: Why did `M3` achieve super-additivity (`+0.21–0.25`) over `M1` and `M2`?**
   - **A**: `M1` (ST-CoT per-task) teaches the *verify* checkpoint step-by-step spatial simulation (`Verify F1` jumps to `0.88`), but its separate *generate* checkpoint never sees coordinate traces (`G` stays `3.3%–5.0%`). `M2` (multitask without ST-CoT) shares weights across tasks, but direct `valid/invalid` labels provide too weak a spatial gradient (`G` collapses to `0%–1.7%`). Only `M3` backpropagates dense step-by-step coordinate supervision from ST-CoT into the *same* encoder-decoder weights used for generation and repair (`G` leaps to `45%–58%`).
6. **Q: Why didn't 2D ASCII `Grid-Only` fix obstacle collision blindness?**
   - **A**: On the exact same Stage 5 `G` collision failures, `Grid-Only` detected `2/23` (`dev`), `0/19` (`test_id`), and `0/24` (`test_ood`) with `0` parse errors (100% confident `valid=True`, identical to `Coords S+` R1 `2/23, 0/19, 1/24`, e.g., Case 1 `p6v22_test_id_generate_00001`). Expanding inputs from ~165 to ~261 tokens increases sequence load on the 77M encoder without giving it the multi-hop relational capacity needed to cross-reference its evolving `(r, c)` cursor against `#` obstacle cells at every step — unlike boundary arithmetic (`r < 0` or `r > 5`) or lexical `jump` checks (`100%` localized).
7. **Q: Why does a simple Row-First Manhattan baseline (`36/41/39`) still beat your 77M `Coords-M3 + CPAT K=2` (`31/39/37`)?**
   - **A**: Because most `6×6` PPNL maps have sparse obstacles where a straight L-shaped Manhattan path already succeeds (`36–41/60`), whereas a 77M Seq2Seq model trained on only `1,200` generate examples still makes coordinate-counting errors (`goal_not_reached`) and misses obstacles (`RF-Fail` detours solved: only `0→2 / 0→1 / 2→2`). Disclosing this baseline honestly frames our contribution accurately: CPAT is a strong local repair mechanism on frozen small LMs, not a replacement for symbolic BFS planners.
8. **Q: Why are `dev` and `test_id` E2E CPAT vs. WholePath `p = 0.125` even though the bootstrap 95% CIs `[+1.67, +13.33]` exclude 0?**
   - **A**: Because there are only `4` discordant pairs (`+4/−0`, zero negative pairs), so percentile bootstrap resamples almost always draw `≥1` positive pair (lower bound `+1.67pp`), whereas an exact two-sided binomial sign test over `n=4` has minimum possible `p = 2 × 0.5^4 = 0.125`. On `test_ood` (`+7/−0`), exact sign `p = 0.0156`, and on Controlled Repair (`+12/+14/+15` over Greedy, `+14` over WholePath on `test_ood`), evidence is overwhelmingly strong. Reporting both CI and exact discordant counts avoids overclaiming.
9. **Q: Why did `dev` `Grid+CPAT` (`35/60`) lose to `Coords+CPAT` (`39/60`, `37/60`) on test splits?**
   - **A**: On `dev`, `Grid+CPAT` happened to rescue `6` `RF-Fail` maps vs. `2` for `Coords+CPAT` (`+6.67pp [-6.67, +18.33]`, CI wide and spanning 0). On `test_id` (`-3.33pp`) and `test_ood` (`-8.33pp`), `Grid-Only`'s weaker base `G` (`29/60` vs. `35/60` ID; `25/60` vs. `27/60` OOD) outweighed any CPAT delta — proving why Gate 2 test evaluation was essential and why we reject claiming stable synergy from `dev`.
10. **Q: Can you claim `λ=4.0` soft-tabu helped `S+`?**
    - **A**: No — only as an exploratory weak signal (`+2/+1/+1` on Coords, `+1/+2/+0` on Grid, all CIs touching 0), and specifically confounded because `arm5_splus_soft_tabu` also enables 4-action grammar constraints (`scripts/run_stage6_innovations.py:635`) without a grammar-only `S+` control arm.
11. **Q: How did you handle `transformers 5.24.1` and BART quirks?**
    - **A**: (1) `hf_runner.py` handles `transformers 5.x` `dtype=` vs. deprecated `torch_dtype=` fallback and `processing_class=` in `Seq2SeqTrainer`; (2) `BART-base`'s default `generation_config` enables hidden `no_repeat_ngram_size=3`, which illegally blocks valid repeated moves like `down down down down`! We explicitly override `no_repeat_ngram_size=0` and verify it in `tests/test_gpu_models.py`.

---

## Part 4 — Live Code Readability & Verification Commands (40 pts)

Run these two read-only commands live if asked to demonstrate modularity, traceability, and test coverage:

```bash
# 1. Full contract, Layer 2 upstream parity, and GPU integration test suite (57 passed, 0 skipped, ~24s)
cd /home/zzhu/projects/NLP_Project6
PPNL_EXECUTOR_PATH=.cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py \
  /home/zzhu/.venvs/nlp_project6/bin/python -m pytest -v

# 2. Pure-CPU deterministic regeneration of all final tables & 10-case library (~1.5s, strictly read-only)
/home/zzhu/.venvs/nlp_project6/bin/python scripts/export_final_deliverables.py
```
