# Architecture & Engineering Evolution — AIAA 4051 NLP Project 6

> This document summarizes the continuous two-stage engineering progression of our PPNL Single-Goal Grid Path Planning (**Generate–Verify–Repair, GVR**) project under `≤ 4,000` Stage-2 training examples (`3,920` formal / `4,000` 27-run union from fresh pinned backbones), `≤ 3.0` epochs, and `≤ 20.0 GPU-h` cumulative project compute (including all `7.15 GPU-h` from Stage-1 prototyping).

---

## 1. Continuous Two-Stage Progression

### Stage 1 — Core Infrastructure & Unified Multitask Exploration (`7.15 GPU-h`)
In Stage 1 (preserved cleanly in Git branch `rebuild-main` / tag `stage1-unified`, commit `c5aec59`), we built the foundational systems primitives carried throughout the project and evaluated the standard single-checkpoint multitask Seq2Seq paradigm (`Flan-T5-base`, `248M`, `1,200 G / 1,400 V / 1,400 R`, coordinate-list prompts + autoregressive ST-CoT):

- **Core Engineering Primitives Carried Directly into Stage 2:**
  1. Strict 1-based grid executor (`execute()`) with Layer-2 SHA-256 + AST verification against pinned upstream PPNL `executor-point-sg.py`;
  2. Context-local zero-leakage guard (`forbid_online_executor()`) enforcing strict Arm E / Arm S isolation;
  3. Subword prefix-trie Counterfactual Prefix-Action Tabu (**CPAT**) constrained decoding;
  4. `sample_id`-aligned evaluation & cluster-paired Bootstrap;
  5. Single append-only compute ledger tracking wall time, GPU-h, and peak VRAM.
- **Three Mechanistic Diagnoses Driving Stage 2 Architecture Refinement:**
  1. **Data Geometry & Prefix Lock-In (Pure Training-Set Audit on `1_train_set_6x6_samples.json`):** `656` raw layouts collapse to `540` canonical layouts (`-17.68%`) under full D4 symmetry (`4` rotations × `2` reflections); among `45,274` single-substitution collisions, `60.18%` are delayed and `49.88%` lose shortest-path recoverability if the pre-collision prefix is frozen.
  2. **Verification Latency & Map-Blind Shortcut:** Autoregressive ST-CoT dominated `75.9%` of verifier target tokens (`391 ms/ex`), while single canonical edits always break net displacement ($\sum \Delta a_t \neq g - s$), creating a map-blind binary validity shortcut unless defeated by explicit step-level spatial grounding.
  3. **Numeric Extrapolation Collapse on `7×7` (Synthetic In-Memory Probes):** Arabic-digit relative displacements (`6`) suffer vocabulary collapse on unseen `7×7` spans (`|dr|=6` or `|dc|=6`).

---

### Stage 2 — Modular Decoupled 2D-Grounded GVR & Frozen Evaluation (`1.41 GPU-h`; Cumulative `~8.56 / 20.0 GPU-h`)

Consolidating all Stage-1 infrastructure into an 8-module PEP8-clean codebase (`v3/` + `run_v3.py`, `0` lines `> 120` chars repo-wide, `45/45` offline tests), Stage 2 introduced three targeted upgrades—all developed strictly on `train` / `dev` / synthetic probes prior to the single atomic sealed unlock (`e73a533`):

1. **Decoupled Two-Module Architecture (`~333M` Total, Zero Hardcoded Map Physics in Models):**
   - **`SpatialPlanner` (`google-t5/t5-base`, `~223M`, `dev`-selected over `Flan-T5-base` & `BART-base`):** Trained on `2,600 G + 400 R` with digit-free unary spatial displacement (**`alpha_unary`**, `max_length=512`, `truncation=False`) and forced `no_repeat_ngram_size=0`.
   - **`GroundedSurvivalVerifier` (Encoder-Only `google-t5/t5-base`, `~110M`, `10.4–10.7 ms/ex`):** Removes the 12-layer decoder (`~37×` faster than ST-CoT). Tracks step-by-step cell distributions on a `9×9` wall-framed canvas (`W O B S G |`) via learned **`3×3` Shift-Attention** (`shift_head = Linear(192, 9)`, `F.unfold` + `torch.bmm`, zero hardcoded `MOVES` or obstacle rules) + `3×3` goal patch + FP32-locked **Factorized Survival-Hazard (`3L+2`)** whose probabilities sum identically to `1.0`. Trained on `920` pure 4-edit single-error V samples (including `80` valid-half Twins, `0` Swap invalid) with **Step-to-Cell supervision (`cell_lambda=1.0`, `end_lambda=0.5`)** and dev-calibrated temperature clamped to `T >= 1.0` (`T=1.0000`).
   - *Active vs Exploratory Loss Disclosure:* Exploratory Stage-2 Phase-1 losses (`set_lambda`, `affordance_lambda`, `twin_lambda`) and `reciprocal_verify` were evaluated on `dev`/OOF and set to **`0`** in the frozen final `primary_full` checkpoints.
2. **Multi-Scale Adaptive CPAT & Zero-Executor Arm S (`v3_multiscale`):**
   - Stateless prefix-trie CPAT (`v3/cpat.py`) with PAD-safe multi-beam verification, `no_backtrack` on repair candidates, Round-1/Round-2 adaptive branching (`Global j=0` + `Step-k` + `Rewind k-1/k-2`), `Reciprocal Planning` (`S ↔ G` swap + action reverse/invert), orthogonal first-step exploration, and high-confidence Arm S early stop inside `forbid_online_executor()`.
3. **Strict D4 Isolation & Single-Factor Grounding Ablation:**
   - All `6` Stage-2 splits (`train / dev / test_id / test_ood / test_dense / test_7x7`) have **`0` pairwise D4 overlap (`15/15` pairs)**; pool vs sampled D4 counts are `85/83` (`test_id`), `84/82` (`test_ood`), `150/118` (`test_dense`), `109/95` (`test_7x7`).
   - Controlled ablation (`primary_ablation`) holds Planner, `920`-row Verifier training data & order, head init SHA-256, `702` updates, and `v3_multiscale` search **identical**, varying only training hyperparameter `cell_lambda = 1.0 → 0.0` (with temperature independently dev-calibrated via the same procedure: `1.0000 vs 1.0752`).

---

## 2. Verified Key Findings & Scientific Boundaries (Post-Gate-4 Audit)

- **End-to-End Zero-Executor Gains:** Across all four sealed splits (`240` Generate tasks), `primary_full` lifts end-to-end success from `177/240 (73.75%)` Direct G to **`228/240 (95.00%)`** in both `Arm E` and zero-executor `Arm S` (`+51` rescued, `0` regressions, `0` selection loss). Removing `cell_lambda` collapses Verify F1 from `100.0%` to `58.3%–61.9%`, drops `Arm S` by `-16.7` to `-28.3 pp` (all 4 D4-clustered 95% CIs strictly `> 0`; `40` selection losses), and increases latency `3.0×` (`170.3 ms → 517.0 ms`).
- **Anti-Shortcut Grounding Evidence:** On the 320 canonical sealed Verify samples (`same_disp_collision_n=0`), a map-blind net-displacement rule also achieves 100% binary validity. Genuine spatial grounding of `e4_v2_ntm` is instead established by: (a) **`160/160` (100%)** joint first-error step + reason localization; (b) post-hoc audit of all `476` Arm S candidates across the 4 splits showing **`104/104` real same-displacement collisions** and `9/9` same-displacement OOBs scored `≤ 0.00008387` vs `228/228` valid candidates scored `≥ 0.9995` (min `0.999539`); (c) Stage-2 OOF real rollouts (`400/400`, `183/183` same-disp collisions); and (d) the `cell_lambda=0` ablation.
- **Residual Failure Mechanism (`12/240` End-to-End, `10/240` Controlled Repair):** All `12` residual E2E failures (`1` ID, `2` OOD, `9` Dense, `0` 7×7) are **candidate coverage misses** on multi-step detours (`Dense` `RF_fail_detour`: `7/14 = 50.0%`, `L* ≥ 8`: `2/8`, extra detour `≥ 4`: `0/4`, while `RF_valid` = `22/22` and `11`-obstacle tasks = `11/11`); `0` failures are verifier selection errors. On `test_ood` controlled repair, `test_ood_r_015` illustrates valid non-optimal recovery (`L=7 > L*=5`) and `test_ood_r_027` illustrates clearing the initial step-1 OOB while introducing a step-10 OOB.
- **Explicit Scope Boundaries:**
  1. **Two-Stage Fresh-Backbone Accounting:** Stage 1 (`rebuild-main`, tag `stage1-unified`) trained its own unified `Flan-T5-base` prototype on an earlier non-$D_4$-collapsed 4,000-example split; after discovering `17.7%` $D_4$ layout symmetry in upstream layouts, Stage 2 rebuilt the benchmark from scratch under strict $D_4$ canonical isolation (`15/15` zero pairwise overlap) and initialized all 9 final checkpoints directly from fresh pinned HuggingFace weights (zero parameter inheritance from Stage 1). The automated `≤ 4,000` training union registry (`3,920` formal / `4,000` across all 27 Stage-2 runs) governs the entire Stage-2 pipeline, while all Stage-1 prototype GPU compute (`7.150000 GPU-h`, unrounded `7.151357h`) is carried forward in full in `artifacts/v3/cost_ledger.jsonl`.
  2. **Official Protocol Alignment:** Stage 2 follows `Project6_Grid_Path_Planning.pdf` and written course clarifications (comparing three base backbones `T5-base` / `Flan-T5-base` / `BART-base` with backbone-appropriate LRs under matched 3,920 data and 3.0 epochs, `60 G + 80 V + 60 R = 200` task-specific records per evaluation split, iterative `K=2` Multi-Scale CPAT repair, and single-factor `cell_lambda` ablation).
  3. `test_ood` double-error non-degeneracy (`0/100`) is defined relative to the designated reference path (`25/100` lie within 1 edit of an alternative equal-length shortest path).
  4. Zero-online-executor strictly governs `Arm S` online decision-making (models retain public-map structural priors: `alpha_unary` relative frame, `9×9` wall-framed canvas, `3×3` shift neighborhood, and action inversion).
  5. `e4_v2_ntm` exhibits step-22 drift on synthetic 24-step cyclic oscillations `(down up)×10 + right×4` (`>2×` max training length 12; excluded in primary repair decoding by `no_backtrack`).
  6. Compute ledger (`84` entries = `1` opening balance + `80` Stage-2 GPU runs + `3` CPU operations, including failed pilots `#3` & `#65`): Stage-1 `7.150000 GPU-h` (`7.151357h` unrounded) + Stage-2 `1.408406 GPU-h` = **`8.558406 / 20.0 GPU-h`** (`~8.56 GPU-h`; GPU wall `30,810.3 s`, CPU wall `5.2 s`). Peak VRAM: `4.91 / 5.28 GiB` (training), `1.35 / 1.78 GiB` (Gate 4 inference).
