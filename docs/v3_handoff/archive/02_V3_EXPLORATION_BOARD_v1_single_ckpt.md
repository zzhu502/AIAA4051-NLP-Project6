# AIAA 4051 Project 6 — V3 Exploration Board, Pre-Run Matrix & 4-Gate Review Cadence

> **Document Role:** Living collaboration board shared by **User**, **Antigravity (Execution Architect)**, and **Astra 6.3 (External Auditor & Cross-Perspective Ideator)**.
> **Current Phase:** **Gate 1 (Blueprint Review)** — Design not yet frozen; zero V3 code written yet.
> **Core Rule:** Performance is **Priority #1**; Code Interview cleanliness (~2,500–3,000 LOC) is **Priority #2**; Hard Red Lines (`01_CONTEXT_AND_RULES.md`) are **inviolable**.

---

## 1. Candidate V3 Design Directions (7 Axes + 3 Redesigned High-Ceiling Patches)

### Direction 1 — Small Encoder–Decoder Backbone Race (`dev`-Selected, Explicit Naming)
- Publicly compare **`google/flan-t5-base` (247.6M)**, **`google-t5/t5-base` (222.9M)**, **`Salesforce/codet5p-220m` (220M)**, and **`facebook/bart-base` (139.4M, `no_repeat_ngram_size=0`)**.
- Hypothesis: `CodeT5+-220m` (code/index/execution pretrained) and `T5-base` (no NLP instruction collapse) may outperform `Flan-T5-base` on structured 2D layouts and exact step counting.
- Code overhead: **~0 LOC** (config-driven `AutoModelForSeq2SeqLM`).

### Direction 2 (★ Redesigned Patch 2) — Spatial Representation PK for 6×6 Dense + 7×7 Transfer
Cures two flaws simultaneously: (a) V2's unordered obstacle-list lookup failure, and (b) Group A's `7×7` collapse (`1/26 = 3.8%` when paths enter unseen coordinate `6`) plus naive 2D board row-stride mismatch (`+6` vs `+7`):
- **Candidate `2-Alpha` (Action-Basis Relative Frame — 100% Size- & Stride-Invariant, ~20 LOC):**
  - Express everything relative to Start using the action vocabulary + non-negative integers (zero minus signs, zero mental subtraction), with obstacles sorted nearest-first by Manhattan distance:
    - `Goal: up 4 right 1` (eliminates mental `g - s` subtraction and `dist=1` off-by-one drift)
    - `Walls: up 4, down 1, left 3, right 2`
    - `Obs: up 1 right 1; up 2 right 1; left 3; ...`
- **Candidate `2-Beta` (Shift-Augmented Fixed-Stride `8×8` Canvas + Action-Delta, ~25 LOC):**
  - Embed every official `6×6` training grid inside a **fixed `8×8` wall-padded (`X`) canvas** with deterministic random translation `(off_r, off_c) ∈ {0, 1, 2}` per training example, paired with `Goal: up 4 right 1`.
  - **Properties:** (i) identical row stride (`+8`) across `5×5`, `6×6`, `7×7`, and `8×8`; (ii) coordinates `0..7` are all densely covered during `6×6` training (zero `7×7` coordinate-`6` OOD cliff without using a single `7×7` training example!); (iii) preserves full 2D spatial neighborhood topology for Dense obstacle routing & collision detection.
  - **Arm E Visual Feedback Rendering (Executor-Only, Never in Arm S):** On Arm E repair prompts, render the executor's already-returned `last_safe_position` (`@`) and `attempted_position` (`!`) directly onto the 2D canvas (zero search/BFS, pure visual projection of executor feedback).

### Direction 3 — Action Output Format (`Plain Actions` vs `Step-Indexed Actions` A/B)
- Because Direction 2 already supplies `Goal: up 4 right 1` in the input, **plain 4-action outputs (`up down left right`)** remain the primary fast baseline (~6 tokens).
- Keep **`Step-Indexed Actions` (`1:up 2:right ...`)** strictly as a controlled 8-minute A/B test to verify whether explicit output indices reduce residual `dist=1` errors enough to outweigh 2–3× longer decoding.

### Direction 4 (★ Redesigned Patch 1) — `Unified Encoder + 1-Layer Step-GRU + Global Pathwise Softmax + Dense Discrete Aux Heads` (~50 LOC)
Replaces V2's slow (349 ms), gradient-hogging (75.9% tokens) autoregressive ST-CoT decoder **without** copying Group A's grid-hardcoded spatial-lookup layers:
1. **Architecture (1 Shared Checkpoint):**
   - **Decoder** handles ONLY short `[GEN]` and `[REP]` action sequences → **eliminates Verify-vs-Planning decoder length seesaw completely!**
   - **Encoder** encodes `[VER] <grid_repr> | 1:up 2:right ... [END]`. Extract step token hidden states `[h_0(start), h_1, ..., h_L, h_END]`, pass through a **1-layer `nn.GRU(d_model, d_model)`** (general Markov sequential state accumulation, 0 hardcoded grid physics!).
2. **Global `Pathwise Joint-Outcome Softmax` (First-Error-Wins by Construction):**
   - For a plan of length $L$, gather scalar logits for all **`3L + 2` mutually exclusive outcomes**: `valid` (at `h_END`), `(t, coll / oob / illegal)` for $t=1..L$ (at `h_t`), and `(L+1, gnr)` (at `h_END`). Train with ONE exact `(3L+2)`-way Cross-Entropy loss + 4 lightweight `dev`-calibrated class offsets.
   - Outputs globally calibrated **$P_{\text{ver}}(\text{valid} \mid \mathcal{G}, a)$** in **~10 ms single pass (35× faster than V2 ST-CoT!)**.
3. **Training-Only Dense Discrete Auxiliary Supervision (Discarded at Inference → 0 ms Overhead):**
   - On every prefix step $t \le t^*$ (suffix $t > t^*$ masked with `-100`), apply **discrete Cross-Entropy** for relative displacement `(dr_t, dc_t)` (exact cell precision, NOT blurry L2 MSE, and 100% size-invariant for `7×7`!) + binary BCE for `aux_is_obs` and `aux_is_oob`. Provides 6–10× richer spatial gradients per training example under the `≤ 4,000` cap.
- **Control Baseline in Pre-Run:** Compare directly against **pure-text `Cell-Lookup ST-CoT`** (`2:3,4=#! || invalid ...`) and **Encoder-Linear (no GRU)** in 2-Fold OOF!

### Direction 5 — Data Engineering (Strictly `≤ 4,000` Total, `≤ 3.0 Epochs`, 8-Symmetry Isolation)
- **8-Symmetry Canonical Hashing:** Collapse 4 rotations × 2 reflections into canonical layout keys before splitting fresh unseen `train / dev / test_id / test_ood`, plus sealed `test_dense` and never-touched `test_7x7`.
- **Rebalanced 4k Allocation + Gentle De-Shortcutting:** Test ~`2200 G / 900 V / 900 R` (or `2400 / 800 / 800`) using uniform random shortest paths (breaking Row-First shortcut without V2's over-skewed `40/40/20` drop on `RF_valid`).
- **2-Fold OOF On-Policy Mistake Harvesting (Strictly Inside `train`):** Run 2-fold out-of-fold generation across `train` environments to harvest genuine unseen-grid model mistakes, mix them into `V` and `R` (synthetic corruptions remain **strictly 1-error**; total `G + V + R ≤ 4,000`), and train the **final single unified model from pretrained weights for strictly `≤ 3.0 epochs`**.

### Direction 6 (★ Redesigned Patch 3) — `Diverse CPAT-Tree` + `K`-Round Pareto + `Arm S` Neural Confidence Pool (~35 LOC)
Preserves V2's cleanest moat (**zero hardcoded map physics in decoder; strict `forbid_online_executor()` on Arm S**):
- **Arm E (`Diverse CPAT-Tree`):** Each repair round runs a single batched **Group-Diverse Beam Search** (`num_beam_groups=3~4, diversity_penalty`, native HF) under the CPAT subword prefix trie. Executor checks beams (`0.026 ms/check`): early-stop on first valid (**strict 0 regressions**); if all fail, **batch-accumulate up to 3–4 distinct failing prefix edges** into the CPAT trie simultaneously! Also benchmark **`K=2` vs `K=3/4`** rounds (no official cap on $K$) to map the latency–accuracy Pareto frontier on 2-error OOD and Dense.
- **Arm S (`Self-Verified CPAT-Tree` + Neural Confidence Pool):** Strictly inside `forbid_online_executor()` with **zero hardcoded map rules**: score all `beam=3~4` candidates in ~10 ms via Patch 1's calibrated verifier, turn high-confidence predicted first errors into soft/calibrated tabu guidance for Round 2, and select $\arg\max_{a \in \mathcal{C}} P_{\text{ver}}(\text{valid} \mid \mathcal{G}, a)$ across `a^{(0)}` and repair rounds → near-zero regressions purely via neural confidence!

### Direction 7 — Minimalist 8-Module Codebase (~2,500–3,000 LOC) + 4-Split Evaluation
Clean rebuild on branch `v3-rebuild`:
- `v3/grid.py` (~250 LOC): 8-sym canonical hash, 1-based executor, `forbid_online_executor()`, BFS, upstream AST audit.
- `v3/data.py` (~350 LOC): Zero-overlap splits (`train/dev/test_id/test_ood/test_dense/test_7x7`), 1-err/2-err builders, OOF mistake integration, budget guard.
- `v3/prompts.py` (~180 LOC): `2-Alpha` / `2-Beta` representations & action parsers.
- `v3/model.py` (~220 LOC): Unified Seq2Seq + Step-GRU + Pathwise Softmax + Discrete Aux heads + dev calibration.
- `v3/cpat.py` (~280 LOC): Subword prefix trie + Diverse `CPAT-Tree` multi-edge banning + Arm S soft tabu.
- `v3/engine.py` (~420 LOC): `bf16` Trainer (`≤ 3 epochs`, GA-exact) + isolated Arm E / Arm S GVR pipelines.
- `v3/eval.py` (~300 LOC): `sample_id`-aligned scoring, cluster Bootstrap, failure & `dist=1` diagnostics, dual-row GPU/CPU ledger.
- `run_v3.py` (~250 LOC) + `configs/v3.json`: Single-config declarative entrypoint + concise pytest suite.

---

## 2. Tailored 5-Category Pre-Run Validation Matrix (No Blind One-Size-Fits-All `inner_val`)

Strict rule: **Zero contact with `test_id / test_ood / test_dense / test_7x7`**. Use `train`-internal holdout **only** where multi-hyperparameter tuning would overfit `dev`; use full `4,000` training on `dev` where sample-starvation distortion would falsely kill strong methods.

| Category | Validation Mechanism | Target Directions | Mechanistic Go / No-Go KPI (Not Just Coarse Total!) | Est. Time / GPU-h |
| :--- | :--- | :--- | :--- | :---: |
| **Cat 1: Zero-GPU Static Audit** | Pure CPU tokenizer, max-len, UNK, prefix-free subword trie & 8-sym split tests | Dir 1, 2, 3, 5 | `0` UNK, `0` truncation (`≤ 256` in), 100% CPAT prefix-free unit pass, `0` 8-sym overlap | 10 s / `0.00 h` |
| **Cat 2: Slim `train_sub → inner_val` Fast Screen** *(Retained ONLY for multi-HP sweeps)* | 1–2 epoch LR / BS / G:V:R grid screen inside `train` (prevents `dev` overfitting) | LR per backbone, G:V:R ratio, loss weight $\alpha$ | No NaN, no constant-string mode collapse, stable loss curve → locks HPs before `dev` | ~15 min / `~0.25 h` |
| **Cat 3: Full-4,000 → Official `dev(200)` Direct Race** | Full `4,000` × `3 epochs` single-shot eval on `dev` (avoids 3,518-vs-4,000 cliff!) | Dir 1 (4 backbones), Dir 2 (`2-Alpha` vs `2-Beta`), Dir 3 (plain vs step-idx) | Dir 1: best `dev` composite & Direct G `>65%`; Dir 2: `RF_fail_reorder` & shifted-coord jump; Dir 3: `dist=1` gap drop | ~55 min / `~0.85 h` |
| **Cat 4: `train`-Internal 2-Fold OOF Diagnostic** *(Upgraded `inner_val`)* | 2 disjoint 8-sym folds inside `train`: Fold A→B & B→A gives **100+ real unseen-map failures** | Dir 4 (`GRU+Pathwise+Aux` vs `Linear` vs `Cell-Lookup ST-CoT`) & Dir 5 (OOF mixing) | `100+` real on-policy collision recall `>85%`, Valid FP `<3%`, Verify latency `<15 ms`; OOF data directly reused for final 4k train! | ~25 min / `~0.40 h` |
| **Cat 5: Frozen Full-4k Model Paired Decoding on `dev`** | Inference-only on frozen full-4k winner (+ `dev`-map synthetic 2-error & dense-subset stress) | Dir 6 (`Diverse CPAT-Tree`, `beam`, `K=2 vs 3/4`, Arm S pool & 4 calibration offsets) | Arm E repeat `0%`, significant gain over Greedy/beam=1; Arm S beats Direct G cleanly under `forbid_online_executor()` | ~10 min / `~0.15 h` |

**Total Estimated Screening Cost (Phase 1, 100% logged honestly):** **`~1.65 GPU-h`** (leaving `> 18 GPU-h` headroom under the 20 GPU-h cap!).

---

## 3. Four-Gate Dual-Brain Review Cadence (`Antigravity` ↔ `Astra 6.3`)

Every review gate sits immediately before an irreversible / expensive action and focuses on **1 concrete job**:

| Gate | Trigger Timing (Before Irreversible Action) | Focused Task for `Astra 6.3` | Exit Criterion / Convergence Action |
| :--- | :--- | :--- | :--- |
| **Gate 1: Blueprint Review** *(NOW!)* | Right after `01_CONTEXT_AND_RULES.md` & `02_V3_EXPLORATION_BOARD.md` are written, **before writing Line 1 of V3 code** | 1. **Strict Audit (incl. proposing/running quick sanity checks, strictly zero test touching):** Ruthlessly critique all 7 directions & 3 upgraded patches, catch subtle red-line/leakage traps, audit the 5-category pre-run matrix.<br>2. **Cross-Perspective Ideation:** Propose 3–5 genuinely fresh, high-ceiling, controllable-code ideas from different angles. | Bring feedback to a **brand-new Antigravity chat**, reconcile & freeze the final V3 Design Spec once; **stop adding new ideas afterward**. |
| **Gate 2: Code Audit** *(Biggest GPU Saver!)* | After `v3/` (~2,500–3,000 LOC) is written & CPU unit tests pass 100%, **before launching GPU runs** | Direct source audit of `v3/` targeting 4 lethal bugs: (1) 8-sym zero-overlap & `forbid_online_executor()` guard; (2) `Encoder-Span` subword alignment, GRU & `3L+2` Pathwise Softmax masking; (3) `≤ 4k / ≤ 3 epochs` & 1-error synthetic training hard assertions; (4) code bloat / readability for Code Interview. | Fix verified bugs & leaks only; once green, launch full pre-run screening immediately. |
| **Gate 3: Data Audit** *(Locks Final Lineup)* | After all 5 pre-run categories finish and results are logged below, **before freezing final models & 4-split sealed evaluation** | Independent Go/No-Go verdict on the consolidated pre-run table: which modules genuinely lift metrics (promote), which stall or overfit `dev` (cut ruthlessly). | Lock final frozen configuration, run final training + single-shot sealed 4-split evaluation (`ID / OOD / Dense / 7×7`). |
| **Gate 4: Final Audit + Mock Code Interview** | After sealed evaluation completes and Report/Poster drafts are ready | Cross-check 3-way numerical consistency across code logs / dual-row compute ledger / Report & Poster; spot final academic-writing loopholes; act as a tough TA conducting a live **Mock Code Interview** on the ~2,500-LOC codebase. | Patch any discrepancies, finalize submission, enter live Poster Pre & Code Interview fully battle-tested. |

---

## 4. Live Collaboration Slots (To Be Filled Across Gates 1–4)

### Section A — Gate 1 Feedback from `Astra 6.3` (Audit + Cross-Perspective New Proposals)
> *Pending Gate 1 run. Paste or summarize Astra 6.3's critique & new proposals here.*

### Section B — Frozen V3 Architecture & Code Budget Decision (Post-Gate 1)
> *Pending consensus in new Antigravity chat.*

### Section C — Pre-Run Screening Log & Go/No-Go Decisions (Before Gate 3)
| Run ID | Category | Changed Factor | Key Mechanistic KPI | `dev` / OOF Result | Wall / GPU-h | Decision |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| *(TBD)* | | | | | | |
