# AIAA 4051 NLP Project 6 — V3 Rebuild Context, Hard Rules & Benchmark Baseline

> **Document Role:** Read-only ground-truth foundation shared across **Antigravity (Execution Architect)**, **Astra 6.3 (External Auditor & Ideation Partner)**, and all **new V3 chat sessions**.
> **Scope:** Independent clean-slate **V3 Rebuild** on Git branch `v3-rebuild` (`v3/`, `run_v3.py`, `configs/v3.json`, `tests_v3/`, `artifacts/v3/`; existing `rebuild-main`, `src/`, `scripts/`, `report/`, `poster/`, `artifacts/data/`, `artifacts/runs/`, `artifacts/formal/`, and `logs/` remain strictly untouched as backup).
> **Honest Cumulative Compute Ledger:** Official spec caps total compute at `≤ 20.0 GPU-h` for the *complete project*. V3 maintains a fresh single append-only ledger (`artifacts/v3/cost_ledger.jsonl`) with an immutable opening balance referencing V2's frozen historical spend (**`7.15 GPU-h`**), plus transparent Phase 1 / Phase 1.5 (gated deep-dive) / Phase 2 rows so cumulative project spend stays **`≤ 12.75 / 20.0 GPU-h`**.

---

## 1. User Priorities & North-Star Objectives

1. **Priority #1 — Top-Tier Empirical Performance Across All 7 Evaluation Axes:**
   - Strictly within official hard rules, aim to outperform both same-cohort peer teams (Group A and Group B) across **all 7 axes**:
     1. `6×6 ID Direct G`
     2. `6×6 ID Arm E (Executor-Guided E2E)`
     3. `6×6 ID Arm S (Zero-Online-Executor Self-Verify E2E)`
     4. `Verify Macro-F1 (ID / OOD)` & collision localization
     5. `6×6 OOD (2-Error) Controlled Repair`
     6. `6×6 High-Obstacle Dense E2E`
     7. `7×7 Zero-Shot Transfer E2E`
   - **Originality Principle:** Do **not** blindly copy Group A's heavy grid-specific custom RNN/spatial-lookup architecture or Group B's decoder-embedded grid physics guard (`⑤ legal-move guard`). Build a cleaner, more general, scientifically sharper neuro-symbolic design.
2. **Priority #2 — Code Interview Simplicity & Traceability (12% Individual Course Grade):**
   - Official Code Interview rubric (`100 pts → 12%`): `Q1 Core implementation (20)` + `Q2 Trace reported results (20)` + `Q3 Behavior & failures (20)` + `Code Readability (40: Organization 10, Naming 10, Comments 10, Config & Traceability 10)`.
   - V2 grew to **12,203 LOC** across 16 Python files (`data.py` 1,950 lines, `run.py` 1,706 lines). **V3 target: ~2,500–3,000 LOC** across 7–8 clean, modular files (~150–400 LOC each), driven by one declarative config so any reported metric traces back to exact code and logs in <10 seconds.
3. **Priority #3 — Computational Efficiency & Honest Dual-Row Accounting (23/100 of Report Grade):**
   - Official Report rubric (`100 pts → 13%`): `Research & reporting (77)` + `Computational efficiency (23: Resource measurements 8, Efficiency choices & justification 8, Quality vs cost 7)`.
   - **Honest Cumulative Ledger Policy:** Log **100%** of V3 GPU & CPU runs (including exploratory screening, deep-dive escalations, and rejected probes) into one append-only ledger (`artifacts/v3/cost_ledger.jsonl`), reported transparently alongside V2's frozen historical spend (`7.15 GPU-h`):
     - `Historical Opening Balance (Frozen V2)`: `7.15 GPU-h` (read-only reference)
     - `V3 Phase 1 — Nominal Exploratory Screening (Cat 1–2, E1–E5)`: `≤ 1.90 GPU-h`
     - `V3 Phase 1.5 — Gated Deep-Dive Escalation Reserve (only on < Group-A bar + 0-GPU autopsy)`: `≤ 1.50 GPU-h`
     - `V3 Phase 2 — Frozen Final System + Focused Ablation + Sealed 4-Split Eval`: `~1.80–2.20 GPU-h`
     - **Cumulative Project Total Ceiling:** `≤ 12.75 / 20.0 GPU-h` (`> 7.25 GPU-h` safety margin) — simultaneously 100% audit-proof and ultra-efficient.

---

## 2. Official Hard Red Lines vs. Encouraged Innovation Space

Source: `项目要求/Project6_Grid_Path_Planning.pdf` & `项目要求/AIAA4051_Project_Evaluation.pdf`.

### Hard Red Lines (Zero Tolerance — Must Enforce in Code)
1. **Task Scope:** Single-goal grid path planning on PPNL (`6×6` training and in-distribution testing; multi-goal excluded).
2. **Environment-Level Zero Overlap:** Split strictly by grid layout so no training grid appears in dev or test. **V3 upgrades this to 8-symmetry canonical layout hashing (all 4 rotations × 2 reflections collapsed before splitting)** to eliminate even geometric-isomorphism leakage.
3. **Training Data Budget:** Total training examples across Generate + Verify + Repair **`≤ 4,000`**.
4. **Synthetic Training Error & Positive-Mix Rules (Critical!):** Official spec mandates *"Include both optimal paths and feasible but non-optimal paths as valid examples"*, *"Use **single-error** candidates for training and in-distribution testing; use candidates containing **two independently introduced errors** as the required out-of-distribution evaluation set."*
   - **Hard Rule:** Part 1 matched baselines and ALL evaluation splits (`dev`, `test_id`, `test_ood`, `test_dense`, `test_7x7`) use strictly canonical 4-edit corruptions (`substitute`, `delete`, `insert`, `truncate`); synthetic training corruptions never inject 2-error candidates; unverified multi-error on-policy OOF rollouts are used strictly for **offline real-error diagnosis**, NOT blindly mixed into training. Any Part 2.3 training-data augmentation (such as single adjacent-transposition `adjacent_swap` Map-Contrastive Twins inside the `4,000` cap) is isolated as a strict subset inside the `4,000` mother pool and explicitly ablated.
5. **Evaluation Set Caps:** `dev ≤ 200` examples; each required single-error (ID) and multiple-error (OOD) test set `≤ 200` examples (optional `Dense` and `7×7` also capped at `200` each).
6. **Epochs & Seed:** At most **`3` passes (`epochs ≤ 3.0`)** over each applicable training subset; **`1` fixed random seed**.
7. **Zero Test Leakage:** Select primary model and training config strictly using `dev` (or `train`-internal splits) — **never peek at `test_id`, `test_ood`, `test_dense`, or `test_7x7` during design, tuning, or pre-runs**.
8. **Model Transparency:** *"Do not **silently** treat T5 and Flan-T5 as the same checkpoint."* Any small encoder–decoder (`Flan-T5-base`, `T5-base`, `CodeT5+-220m`, `BART-base`, etc.) is compliant per *"models **such as** Flan-T5-small, Flan-T5-base, or BART-base"*, provided every checkpoint ID is explicitly named and distinguished.
9. **Compute & Logging:** `≤ 20 GPU-hours` total; CPU data build & executor checks logged separately from GPU spend; exact executor parity audited against pinned upstream PPNL `executor-point-sg.py` (commit `5fd0376fc50ae9860bc986085165ebac5675fd44`).

### Explicitly Encouraged Innovation Space (Spec Part 2.3)
- Structured state-tracking representations/prompts, Chain-of-Thought, iterative repair (note: **no official cap on repair rounds `K`**), verifier-guided decoding, constrained action decoding, multitask learning, training-data augmentation, optional second-model study, and optional `Dense 6×6` & `7×7` generalization sets.

---

## 3. Verified Infrastructure, Cached Official Data & V2 Engineering Lessons

### Hardware & Environment (Instructor-Approved Self-Owned GPU Disclosure)
- **Host / Python:** WSL2 Ubuntu 22.04 (`node-nlp-wsl`), `/home/zzhu/.venvs/nlp_project6/bin/python` (Python `3.11.18`).
- **GPU:** `1 × NVIDIA GeForce RTX 4060 Ti 8GB` (Ada SM `8.9`, native **`bf16`**; `torch 2.15.0+cu132`, `transformers 5.24.1`, `accelerate 1.16.0`, `datasets 5.2.0`).
- **Measured Speed Anchor (V2):** 4,000-example 3-epoch `bf16` `bs=4` run on `flan-t5-base` (247.6M) takes **~8.7 min (`0.145 GPU-h`)**, peak VRAM **`4.80 GB` allocated / `5.60 GB` reserved** (`0` OOM).

### Cached Official PPNL Files (`.cache/ppnl_official/ppnl-spatial-temporal-reasoning/single_goal/`)
- Standard 6×6 pool: `1_train_set_6x6_samples.json`, `1dev_set_6x6_samples.json`, `1_goals_test_seen_6x6_samples.json`, `1goals_unseen_6x6_samples.json`. *(Gate 1 read-only audit on `1_train_set_6x6_samples.json` alone verified `656` raw layouts → `540` D4-canonical layouts `(-17.68%)` across `11,971` valid unique tasks `≥ 3` steps; therefore hardcoded `637/60/60/60` layout quotas are abandoned in favor of capacity- and obstacle-stratified D4 group splitting.)*
- High-obstacle 6×6 pool: `1_goals_test_unseen_6x6more_obstacles_samples.json` (150 unseen dense layouts, 0 overlap with standard pool).
- **Never-Touched Unseen 7×7 Pool:** `1_goals_test_unseen_7x7_samples.json` (7.2 MB, completely untouched so far).
- Also present: `1_goals_test_unseen_5x5_samples.json`.

### Hard-Won V2 Pitfalls & Reusable Assets
- **`transformers 5.24.1` quirks:** (a) `Trainer` increments `global_step` even on skipped updates → track `actual_optimizer_updates` separately; (b) custom `compute_loss` must preserve exact GA scaling equivalence; (c) always use native **`bf16`**, never `fp16` on T5 family.
- **`facebook/bart-base` trap:** Default `generation_config.no_repeat_ngram_size=3` blocks valid repeated moves (`down down down down`) → force `no_repeat_ngram_size=0` everywhere.
- **V2 Empirical Failure Diagnoses (Root Causes V3 Must Cure):**
  1. `1200 G / 1400 V / 1400 R` starved generation (`M0 flan-t5-base` collapsed to `0%`; unified `Direct G` plateaued at `63.3% ID / 48.3% Dense`).
  2. Unordered obstacle coordinate lists (`[3,4], [1,2]...`) + pure offline synthetic single edits caused `0/9` collision step localization across all 8 V2 arms.
  3. 35-token autoregressive ST-CoT dominated 75.9% of target tokens (`token_mean` vs `sample_mean` Verify-vs-Planning seesaw) and slowed Arm S to `391 ms/ex`.
  4. Greedy repair repeated failed plans verbatim on `72/76` (`90.9–96.8%`) cases; CPAT cut repeats to `0/76` and lifted Feasibility to `96.7%`, yet **40/51 (`78.4%`) residual failures were safe paths with 34/40 (`85.0%`) stopping 1 step short (`dist=1`)** (offline `+1-step` ceiling: `93.3% ID / 95.0% OOD / 83.3% Dense`).
  5. Over-aggressive Row-First stratification (`40/40/20` in `aug_4k`) rescued Dense reorders (`1/25 → 20/25`) but traded away `RF_valid` (`29 → 23/29`).
- **Directly Reusable V2 Primitives (to slim & port into `v3/`):** 1-based strict executor & Layer-2 AST audit (`src/p6_core/executor.py`), `forbid_online_executor()` runtime guard, SentencePiece/BPE prefix-free subword trie (`src/p6_models/decoding.py`), `sample_id`-aligned cluster-Bootstrap scorer (`src/p6_core/scorer.py`), and single-file compute ledger (`src/p6_core/ledger.py`).

---

## 4. Objective Benchmark Table: V2 vs. Same-Cohort Peer Teams (Both Compliant)

All numbers below are directly verified from our frozen V2 report (`report/main.tex`) and the two same-cohort peer posters (both compliant with official hard rules):

| Axis | V2 Ours (`std_sm` / `aug_4k`) | Peer Group A (Chen / Li / Hou) | Peer Group B (Group 5 · Xiang et al.) | V3 Ambition Target |
| :--- | :---: | :---: | :---: | :---: |
| **Backbone & Checkpoints** | `Flan-T5-base` · 1 ckpt (248M) | `T5-base` + custom state tracker · 2 ckpts (~440M+) | `Flan-T5-base` · 3 ckpts (~744M; R init from G) | **Decoupled 2-module (~333M: Seq2Seq Planner + Encoder-Only Verifier)** |
| **4k Train Split** | `1200 G / 1400 V / 1400 R` | `3000 G / 1000 V / 0 R` | `2000 G / 1200 V / 800 R` (incl. own mistakes) | **Frozen `2600 G / 400 R / 1000 V`** *(strict subset test `2600 G / 0 R`, `union ≡ 4,000`)* |
| **6×6 ID Direct G** | `63.3%` (`aug 70.0%`) | `78.3%` *(sparse 1–5 obs)* | `67.0%` (`134/200`) | **Go `≥ 80%` / Stretch `≥ 83–86%`** |
| **6×6 ID Arm E (Exec E2E)** | `76.7%` (`Feas 96.7%`) | `91.7%` *(sparse, 2×3 search)* | `90.0%` *(w/ map guard ⑤; w/o ⑤: `74.0%`)* | **Go `≥ 93.5%` / Stretch `≥ 95–97%`** *(0 hardcoded map rules)* |
| **6×6 ID Arm S (0-Exec E2E)** | `65.0%` *(strict 0-exec)* | `91.7%` *(custom tracker + disp. anchor)* | `84.0%` *(w/ map guard ⑤; w/o ⑤: `70.5%`)* | **Go `≥ 92.0%` / Stretch `≥ 93–95%`** *(strict `forbid_online_executor()`)* |
| **Verify Macro-F1 (ID / OOD)** | `72.5% / 76.2%` *(tok: `82/90%`)* | `96.4% / 97.8%` *(Coll 20/20)* | `72% / 73%` *(Coll 10/12; OOB 0/6; 36/134 FP)* | **Go `≥ 97 / 98%` / Stretch `≥ 98 / 98.5%`** *(`≤ 6 ms`, OOF same-disp Coll `≥ 92%`)* |
| **6×6 OOD (2-Err) Ctrl Repair** | `68.6%` (`aug 65.7%`) | `88.8%` (`71/80` Exec) | `82.0%` *(w/ guard ⑤)* | **Go `≥ 90%` / Stretch `≥ 92–93%`** |
| **6×6 High-Obstacle Dense E2E** | `63.3%` (`aug 71.7%`) | *Not tested* | *Not tested* | **Go `≥ 85 / 80%` / Stretch `≥ 90 / 84%`** *(E / S)* |
| **7×7 Zero-Shot Transfer E2E** | *Not tested* | `70.0%` (`42/60`; Direct `50%`, `1/26` on new row/col) | Repair `80/73%` *(n.s. vs base+⑤)* | **Go `≥ 75%` / Stretch `≥ 80–85%`** *(new row/col 6 `≥ 60–70%`)* |
| **Compute & Code Footprint** | `7.15h` · `12,203 LOC` | No ledger on poster | No ledger on poster | **V3 `≤ 4–5.6h` (`≤ 12.75 / 20h` cum.) · `≤ 2,600 LOC`** |
