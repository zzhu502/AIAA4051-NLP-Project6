# AIAA 4051 NLP Project 6 — Publication-Ready Master Tables (Verified Single Source of Truth)

> **Experimental Hygiene & Scope Separation**:
> - **Tables 1–3 (Stage 5 Sealed Main Line, `artifacts/formal/run_formal_v22/`, commit `6a5d995`)**: One-shot formal test evaluation under frozen v2.2 contract (primary `seed=405106`, `4,000/200/200/200` env-disjoint split, `≤3.0 epochs`).
> - **Table 4 (Mixed-Stage Focused Ablations)**: **Table 4a** belongs to **Stage 6.1** (`artifacts/formal/tier2_stage6/`, commit `d18cdbb`, `seed=405106`); in **Table 4b**, Action Numbering and 15% Coord-Null belong to **Stage 5** (`run_formal_v22/`, commit `6a5d995`), while the Feedback Attribution Micro-Probe belongs to **Stage 6.2 Gate 1** (`tier2_stage6_innovations/`, commit `d18cdbb`).
> - **Table 5 (Stage 6.1 Isolated Tier-2 Appendix, `artifacts/formal/tier2_stage6/`, commit `d18cdbb`)**: Cross-architecture M3 (`seed=405106`) and 3-seed sensitivity (primary `405106` plus `405107/405108`).
> - **Tables 6A–6C (Stage 6.2 Post-Diagnostic Exploration, `seed=405106`)**: Designed post-diagnostically from Stage 5 failure traces. **Gate 1** (`artifacts/formal/tier2_stage6_innovations/`, commit `d18cdbb`) trained `Grid-Only M3` strictly on `train` (using `dev` only for evaluation and gate check); **Gate 2** (`artifacts/formal/tier2_stage6_innovations_gate2/`, commit `8315579`) performed **0 retraining** and evaluated once across `dev / test_id / test_ood` using the already-seen Stage 5 test environments (`Coords-M3=30ad583e...`, `Grid-Only M3=ae2ce839...`, shared 210-mask `1949fd58...`).
> - **Table 7 (Project-Wide Computational Efficiency)**: All runs executed on `1× NVIDIA GeForce RTX 4060 Ti 8GB` (CC `8.9`, `bf16=True`, instructor-authorized 2026-12-01), separating Training Steps from Inference Calls, Actual vs Standalone-Equivalent spend, Selected Final Ledgers Subtotal vs All Accountable Formal GPU Total, and exact offline `execute()` breakdown (all seconds rounded once from raw `wall_ms`).

## Table 1. Stage 5 Three-Baseline `M0` Selection & Quality–Cost Pareto (`K=1`, Selected Strictly on `dev`)

| Model | Params | LR | Train Wall (s) | Peak VRAM Alloc/Res (MiB) | `dev` G SR | `dev` Ver F1 | `dev` Ctrl E | **`Score_dev`** | `test_id` G SR | `test_id` Ver F1 | `test_id` Ctrl E | Selected |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `google/flan-t5-small` | 76,961,152 | `1e-03` | 186.4 | 1435 / 1654 | 3.33% | 0.6317 | 28.57% | **0.3169** | 5.00% | 0.6513 | 22.86% | **Primary** |
| `facebook/bart-base` | 139,420,416 | `8e-05` | 169.1 | 2431 / 2706 | 1.67% | 0.5906 | 31.43% | **0.3072** | 0.00% | 0.5691 | 20.00% |  |
| `google/flan-t5-base` | 247,577,856 | `5e-04` | 352.0 | 4533 / 4896 | 1.67% | 0.5691 | 27.14% | **0.2857** | 0.00% | 0.5691 | 21.43% |  |

## Table 2. Stage 5 Sealed Main Results (`google/flan-t5-small`, 77M) — Full SR, Feasibility, Optimality & Verification

> Note: On `test_ood`, `Verify (N=70)` and `Controlled Repair (N=70)` evaluate **controlled double-error OOD**, while `End-to-End Generate (N=60)` is a **holdout-environment E2E control**. All Stage 5 valid outputs achieved `Opt-Given-Success = 100.0%` (`n_optimal == n_success`).

| Split | System | `G` Succ/Feas/Opt (N=60) | Verify Macro-F1 (Strict) | Verify Loc (N=35) | Ctrl `S/S+` K1 (Succ/Feas/Opt, N=70) | Ctrl `E/E+` K1 (Succ/Feas/Opt, N=70) | Ctrl `E/E+` K2 (Succ/Feas/Opt, N=70) | E2E `S/S+` K1 (N=60) | E2E `E/E+` K1 (N=60) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | `Zero-shot G` | 0/0/0 (0.0%) | — | — | — | — | — | — | — |
| `dev` | `M0 (Per-Task Baseline)` | 2/10/2 (3.3%) | 0.6317 (N/A) | 10/35 (28.6%) | 11/31/11 (15.7%) | 20/46/20 (28.6%) | 20/47/20 (28.6%) | 2/60 (3.3%) | 2/60 (3.3%) |
| `dev` | `M3 (ST-CoT+State+MT)` | 27/34/27 (45.0%) | 0.8693 (0.8604) | 21/35 (60.0%) | 28/47/28 (40.0%) | 35/46/35 (50.0%) | 37/48/37 (52.9%) | 27/60 (45.0%) | 27/60 (45.0%) |
| `test_id (ID, m=1)` | `Zero-shot G` | 0/0/0 (0.0%) | — | — | — | — | — | — | — |
| `test_id (ID, m=1)` | `M0 (Per-Task Baseline)` | 3/15/3 (5.0%) | 0.6513 (N/A) | 12/35 (34.3%) | 9/33/9 (12.9%) | 16/46/16 (22.9%) | 16/45/16 (22.9%) | 3/60 (5.0%) | 3/60 (5.0%) |
| `test_id (ID, m=1)` | `M3 (ST-CoT+State+MT)` | 35/40/35 (58.3%) | 0.7917 (0.7814) | 20/35 (57.1%) | 20/38/20 (28.6%) | 30/42/30 (42.9%) | 32/42/32 (45.7%) | 35/60 (58.3%) | 35/60 (58.3%) |
| `test_ood (OOD, m=2 ver/rep)` | `Zero-shot G` | 0/0/0 (0.0%) | — | — | — | — | — | — | — |
| `test_ood (OOD, m=2 ver/rep)` | `M0 (Per-Task Baseline)` | 2/13/2 (3.3%) | 0.6445 (N/A) | 9/35 (25.7%) | 3/31/3 (4.3%) | 4/37/4 (5.7%) | 4/38/4 (5.7%) | 2/60 (3.3%) | 2/60 (3.3%) |
| `test_ood (OOD, m=2 ver/rep)` | `M3 (ST-CoT+State+MT)` | 27/34/27 (45.0%) | 0.8693 (0.8356) | 23/35 (65.7%) | 12/38/12 (17.1%) | 19/40/19 (27.1%) | 28/42/28 (40.0%) | 27/60 (45.0%) | 30/60 (50.0%) |

## Table 3. Per-Failure-Type Breakdown on BOTH `test_id` (m=1) and `test_ood` (m=2) — Verification & Controlled Repair

| Split | Failure Type | Verify `M0` Det / Loc | Verify `M3` Det / Loc | Ctrl `M0 S` K1 | Ctrl `M0 E` K1 | Ctrl `M3 S+` K1 | Ctrl `M3 E+` K1 | Ctrl `M3 E+` K2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_id` | `collision` | 2/9 / 1/9 | **1/9 / 0/9** | 0/18 (0.0%) | 3/18 (16.7%) | 0/18 (0.0%) | 4/18 (22.2%) | **4/18 (22.2%)** |
| `test_id` | `out_of_bounds` | 0/9 / 0/9 | **9/9 / 9/9** | 0/18 (0.0%) | 2/18 (11.1%) | 8/18 (44.4%) | 9/18 (50.0%) | **9/18 (50.0%)** |
| `test_id` | `illegal_action` | 9/9 / 9/9 | **9/9 / 9/9** | 9/17 (52.9%) | 9/17 (52.9%) | 8/17 (47.1%) | 8/17 (47.1%) | **9/17 (52.9%)** |
| `test_id` | `goal_not_reached` | 2/8 / 2/8 | **2/8 / 2/8** | 0/17 (0.0%) | 2/17 (11.8%) | 4/17 (23.5%) | 9/17 (52.9%) | **10/17 (58.8%)** |
| `test_ood` | `collision` | 1/9 / 0/9 | **3/9 / 0/9** | 0/18 (0.0%) | 0/18 (0.0%) | 1/18 (5.6%) | 3/18 (16.7%) | **3/18 (16.7%)** |
| `test_ood` | `out_of_bounds` | 1/9 / 0/9 | **9/9 / 9/9** | 0/18 (0.0%) | 0/18 (0.0%) | 2/18 (11.1%) | 2/18 (11.1%) | **4/18 (22.2%)** |
| `test_ood` | `illegal_action` | 9/9 / 7/9 | **9/9 / 9/9** | 3/17 (17.6%) | 3/17 (17.6%) | 6/17 (35.3%) | 6/17 (35.3%) | **12/17 (70.6%)** |
| `test_ood` | `goal_not_reached` | 2/8 / 2/8 | **5/8 / 5/8** | 0/17 (0.0%) | 1/17 (5.9%) | 3/17 (17.6%) | 8/17 (47.1%) | **9/17 (52.9%)** |

## Table 4. Focused Ablations & Causal Diagnostics

### Table 4a. Stage 6.1 Formal 2×2 Factor Decomposition (`Flan-T5-small`, `seed=405106`)

| System | ST-CoT+State / Multitask | Checkpoints | Train (s) | `dev` Comp (`G` / `VerF1` / `Ctrl E`) | `test_id` Comp (`G` / `VerF1` / `Ctrl E`) | `test_ood` Comp (`G`* / `VerF1` / `Loc` / `Ctrl E K1→K2`) |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: |
| `M0` | No / No | 3 (Per-Task) | 186.4 | **0.3169** (3.3% / 0.6317 / 28.6%) | **0.3099** (5.0% / 0.6513 / 22.9%) | **0.2450** (3.3% / 0.6445 / 25.7% / 5.7%→5.7%) |
| `M1` | Yes / No | 3 (Per-Task) | 185.3 | **0.3868** (3.3% / 0.8842 / 24.3%) | **0.3799** (5.0% / 0.7754 / 31.4%) | **0.3294** (3.3% / 0.8693 / 62.9% / 8.6%→12.9%) |
| `M2` | No / Yes | 1 (Shared) | 177.7 | **0.3246** (1.7% / 0.6856 / 27.1%) | **0.2844** (0.0% / 0.6246 / 22.9%) | **0.2385** (0.0% / 0.6728 / 25.7% / 4.3%→7.1%) |
| `M3` | Yes / Yes | 1 (Shared) | 181.4 | **0.6064** (45.0% / 0.8693 / 50.0%) | **0.6012** (58.3% / 0.7917 / 42.9%) | **0.5302** (45.0% / 0.8693 / 65.7% / 27.1%→40.0%) |
- **Single-Seed (`405106`) Joint-Effect Interaction `Δ(M3−M0) − [Δ(M1−M0) + Δ(M2−M0)]`** (factor axis = `ST-CoT Verify + State-Conditioned Repair` × `Multitask Sharing`): `dev`=`+0.2120`, `test_id`=`+0.2468`, `test_ood`=`+0.2072` (super-additive single-seed combination effect across all 3 splits).

### Table 4b. Stage 5 Tier-1 #3 Numbering & 15% Coord-Null Ablations + Stage 6.2 Gate 1 `dev` Feedback Micro-Probe

- **Action Numbering (Stage 5, `dev` Verify, N=70 — two separately trained, format-matched single-task Verify checkpoints `pt_verify_stcot_indexed` vs `pt_verify_stcot_indexed_plain`)**: `1:down 2:right` vs `down right` yields Macro-F1 `0.8842` vs `0.5489` (**`+0.3353 [+0.2370, +0.4507]`**), Loc Acc `22/35 (62.9%)` vs `8/35 (22.9%)` (**`+40.00pp [+25.71, +57.14]`**), False-Accept `8/35` vs `22/35`.
- **Same-Checkpoint 15% Coord-Null Main Ablation (Stage 5, `E+` vs `E+_null`, K=1 — marginal increment of explicit coordinates given all remaining feedback fields)**: `dev` `35/70` vs `34/70` (`+1.43pp [+0.00, +4.76]`), `test_id` `30/70` vs `29/70` (`+1.43pp [+0.00, +4.92]`), `test_ood` `19/70` vs `19/70` (`+0.00pp [-4.05, +4.17]`).
- **Gate 1 `dev` Feedback Attribution Micro-Probe (Stage 6.2 Gate 1, `Flan-T5-small M3`, N=70, K=1)**: `real_state` `35/70 (50.0%, Feas=46)` vs `uninformative_state` (still provides `invalid` verdict) `31/70 (44.3%, Feas=43)` vs **step-upper-bound-constrained permutation** (`step <= L+1`, 0 OOR, with 51/70 donor `failed_action` mismatches against receptor action at `step`) `25/70 (35.7%, Feas=39)` (`Real − Uninformative` = `+5.71pp [-1.41, +12.90]`; `Real − Step-Bound Shuffled` = `+14.29pp [+4.41, +23.61]`; `Uninformative − Step-Bound Shuffled` = `+8.57pp [+1.47, +15.49]`).

## Table 5. Stage 6.1 Cross-Architecture `M0→M3` Frontier & 3-Seed Robustness

| Model (Params) | Sys | Train (s) | VRAM Alloc/Res (MiB) | `dev` Comp | `test_id` G / VerF1 / Ctrl E K1 | `test_ood` G* / VerF1 / Loc / Ctrl E K1→K2 |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: |
| `google/flan-t5-small` (77.0M) | `M0` | 186.4 | 1435 / 1654 | **0.3169** | 5.0% / 0.6513 / 22.9% | 3.3% / 0.6445 / 25.7% / 5.7%→5.7% |
| `google/flan-t5-small` (77.0M) | `M3` | 181.4 | 1595 / 2176 | **0.6064** | 58.3% / 0.7917 / 42.9% | 45.0% / 0.8693 / 65.7% / 27.1%→40.0% |
| `facebook/bart-base` (139.4M) | `M0` | 169.1 | 2431 / 2706 | **0.3072** | 0.0% / 0.5691 / 20.0% | 0.0% / 0.5691 / 22.9% / 5.7%→10.0% |
| `facebook/bart-base` (139.4M) | `M3` | 172.8 | 2447 / 3534 | **0.6547** | 55.0% / 0.9427 / 44.3% | 45.0% / 1.0000 / 71.4% / 27.1%→35.7% |
| `google/flan-t5-base` (247.6M) | `M0` | 352.0 | 4533 / 4896 | **0.2857** | 0.0% / 0.5691 / 21.4% | 0.0% / 0.5691 / 25.7% / 7.1%→14.3% |
| `google/flan-t5-base` (247.6M) | `M3` | 363.5 | 4778 / 5296 | **0.6924** | 60.0% / 0.8128 / 55.7% | 53.3% / 0.8900 / 65.7% / 37.1%→50.0% |
- **3-Seed Sensitivity (`Flan-T5-small M3`, seeds=`405106/405107/405108`)**: `test_id` G=`54.44% ± 9.77pp` (range 43.3%–61.7%), VerF1=`0.8004 ± 0.0081`, Col Loc=`0.0% ± 0.0pp`, Ctrl E+ K2=`46.19% ± 6.44pp`; `test_ood` G=`48.33% ± 5.77pp`, VerF1=`0.8836 ± 0.0534`, Ctrl E+ K2=`34.29% ± 7.56pp`.

## Table 6A. Stage 6.2 Post-Diagnostic Innovation A — Frozen Stage 5 `Coords-M3 + CPAT` (4 E+ Arms + 2 S+ Arms, 0 Retraining)

> Cost columns cover the **full `K≤2` chain** (`Actual Incr.` excludes shared `G`; `Standalone Equiv.` includes exact per-sample shared `G` cost from the source ledger, rounded once from raw `wall_ms`). Heuristic comparison baseline **Row-First Manhattan** solves `36/60` (`dev`), `41/60` (`test_id`), and `39/60` (`test_ood`) — higher overall than `Coords-M3 + CPAT` `K=2` (`31`, `39`, `37`), though `Coords-M3 + CPAT` still solves `2/24`, `1/19`, and `2/21` environments where Row-First fails (so Row-First is a comparison baseline, not a ceiling). Single training seed `405106`, reused Stage 5 test environments, unadjusted multiple-comparison `p`-values.

| Split | Arm | E2E `K=1` Succ (N=60) | E2E `K=1` Feas (N=60) | E2E `K=2` Succ (N=60) | E2E `K=2` Feas (N=60) | `Δ vs G` (`K=1`, 95% CI) | `Δ vs G` (`K=2`, 95% CI) | `RF-Fail Detours` (`K1→K2`) | `R1` Exact / Err-Prefix Rep | Hard-Ban Fired / Infeas | K≤2 Actual Wall / Out Toks | K≤2 Standalone Wall / Out Toks |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | `G` (shared baseline) | 27/60 (45.0%) | 34/60 | — | — | `0.00pp` | `0.00pp` | `0`/24 | — | — | 0.00s / 0 | 2.89s / 348 |
| `dev` | `arm0_greedy_E+` | 27/60 (45.0%) | 33/60 | **27/60 (45.0%)** | 33/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 31/33 (93.9%) / 32/33 | 0 / 0 | 4.27s / 402 | 7.16s / 750 |
| `dev` | `arm1_grammar_E+` | 27/60 (45.0%) | 33/60 | **27/60 (45.0%)** | 33/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 31/33 (93.9%) / 32/33 | 0 / 0 | 3.43s / 402 | 6.32s / 750 |
| `dev` | `arm2_wholepath_ban_E+` | 27/60 (45.0%) | 29/60 | **27/60 (45.0%)** | 27/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 0/33 (0.0%) / 26/33 | 80 / 0 | 4.25s / 497 | 7.14s / 845 |
| `dev` | `arm3_cpat_E+` | 29/60 (48.3%) | 46/60 | **31/60 (51.7%)** | 45/60 | +3.33pp [+0.00, +8.33] | +6.67pp [+1.67, +13.33] | `0→2` | 0/33 (0.0%) / 0/33 | 69 / 0 | 3.68s / 431 | 6.57s / 779 |
| `dev` | `arm4_splus_baseline` | 27/60 (45.0%) | 33/60 | **27/60 (45.0%)** | 33/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 31/33 (93.9%) / 32/33 | 0 / 0 | 15.65s / 2131 | 18.53s / 2479 |
| `dev` | `arm5_splus_soft_tabu` | 29/60 (48.3%) | 36/60 | **29/60 (48.3%)** | 36/60 | +3.33pp [+0.00, +8.33] | +3.33pp [+0.00, +8.33] | `0→0` | 27/33 (81.8%) / 29/33 | 0 / 0 | 14.96s / 2040 | 17.85s / 2388 |
| `test_id` | `G` (shared baseline) | 35/60 (58.3%) | 40/60 | — | — | `0.00pp` | `0.00pp` | `0`/19 | — | — | 0.00s / 0 | 2.77s / 328 |
| `test_id` | `arm0_greedy_E+` | 35/60 (58.3%) | 40/60 | **35/60 (58.3%)** | 40/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 24/25 (96.0%) / 25/25 | 0 / 0 | 2.43s / 286 | 5.19s / 614 |
| `test_id` | `arm1_grammar_E+` | 35/60 (58.3%) | 40/60 | **35/60 (58.3%)** | 40/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 24/25 (96.0%) / 25/25 | 0 / 0 | 2.52s / 286 | 5.28s / 614 |
| `test_id` | `arm2_wholepath_ban_E+` | 35/60 (58.3%) | 37/60 | **35/60 (58.3%)** | 35/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 0/25 (0.0%) / 20/25 | 60 / 0 | 3.09s / 359 | 5.86s / 687 |
| `test_id` | `arm3_cpat_E+` | 37/60 (61.7%) | 52/60 | **39/60 (65.0%)** | 50/60 | +3.33pp [+0.00, +8.33] | +6.67pp [+1.67, +13.33] | `0→1` | 0/25 (0.0%) / 0/25 | 51 / 0 | 2.68s / 310 | 5.45s / 638 |
| `test_id` | `arm4_splus_baseline` | 35/60 (58.3%) | 40/60 | **35/60 (58.3%)** | 40/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 25/25 (100.0%) / 25/25 | 0 / 0 | 12.98s / 1759 | 15.75s / 2087 |
| `test_id` | `arm5_splus_soft_tabu` | 36/60 (60.0%) | 41/60 | **36/60 (60.0%)** | 41/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 24/25 (96.0%) / 24/25 | 0 / 0 | 12.81s / 1736 | 15.58s / 2064 |
| `test_ood` | `G` (shared baseline) | 27/60 (45.0%) | 34/60 | — | — | `0.00pp` | `0.00pp` | `0`/21 | — | — | 0.00s / 0 | 3.00s / 366 |
| `test_ood` | `arm0_greedy_E+` | 30/60 (50.0%) | 35/60 | **30/60 (50.0%)** | 35/60 | +5.00pp [+0.00, +11.67] | +5.00pp [+0.00, +11.67] | `0→0` | 27/33 (81.8%) / 30/33 | 0 / 0 | 3.32s / 399 | 6.32s / 765 |
| `test_ood` | `arm1_grammar_E+` | 30/60 (50.0%) | 35/60 | **30/60 (50.0%)** | 35/60 | +5.00pp [+0.00, +11.67] | +5.00pp [+0.00, +11.67] | `0→0` | 27/33 (81.8%) / 30/33 | 0 / 0 | 3.42s / 399 | 6.42s / 765 |
| `test_ood` | `arm2_wholepath_ban_E+` | 30/60 (50.0%) | 32/60 | **30/60 (50.0%)** | 30/60 | +5.00pp [+0.00, +11.67] | +5.00pp [+0.00, +11.67] | `0→0` | 0/33 (0.0%) / 25/33 | 68 / 0 | 4.08s / 483 | 7.08s / 849 |
| `test_ood` | `arm3_cpat_E+` | 35/60 (58.3%) | 54/60 | **37/60 (61.7%)** | 49/60 | +13.33pp [+5.00, +21.67] | +16.67pp [+8.33, +26.67] | `2→2` | 0/33 (0.0%) / 0/33 | 62 / 0 | 3.50s / 412 | 6.50s / 778 |
| `test_ood` | `arm4_splus_baseline` | 27/60 (45.0%) | 34/60 | **27/60 (45.0%)** | 34/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 32/33 (97.0%) / 33/33 | 0 / 0 | 15.02s / 2039 | 18.02s / 2405 |
| `test_ood` | `arm5_splus_soft_tabu` | 28/60 (46.7%) | 36/60 | **28/60 (46.7%)** | 36/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 30/33 (90.9%) / 31/33 | 0 / 0 | 14.55s / 1980 | 17.55s / 2346 |

#### Key Paired Contrasts & Controlled Repair CPAT (Coords-M3; E2E N=60, Controlled Repair N=70)

- **`dev`**: E2E `CPAT − WholePath (K2)` = +6.67pp [+1.67, +13.33] (`+4/−0`, exact sign `p=0.1250`); Ctrl `CPAT − WholePath (K2)` = +17.14pp [+8.96, +26.76] | E2E `SoftTabu − Base S+ (K1)` = +3.33pp [+0.00, +8.33] *(confounded with 4-action grammar activation)* | Ctrl Repair (N=70, Succ/Feas): `Greedy` 35/46→37/48, `WholePath` 35/44→37/41, **`CPAT` 42/54→49/57** (`CPAT − Greedy K1`: +10.00pp [+2.94, +19.44], `K2`: +17.14pp [+8.96, +26.76])
- **`test_id`**: E2E `CPAT − WholePath (K2)` = +6.67pp [+1.67, +13.33] (`+4/−0`, exact sign `p=0.1250`); Ctrl `CPAT − WholePath (K2)` = +20.00pp [+10.77, +29.17] | E2E `SoftTabu − Base S+ (K1)` = +1.67pp [+0.00, +5.00] *(confounded with 4-action grammar activation)* | Ctrl Repair (N=70, Succ/Feas): `Greedy` 30/42→32/42, `WholePath` 30/40→32/34, **`CPAT` 39/53→46/56** (`CPAT − Greedy K1`: +12.86pp [+5.71, +21.54], `K2`: +20.00pp [+10.77, +29.17])
- **`test_ood`**: E2E `CPAT − WholePath (K2)` = +11.67pp [+5.00, +20.00] (`+7/−0`, exact sign `p=0.0156`); Ctrl `CPAT − WholePath (K2)` = +20.00pp [+11.11, +28.99] | E2E `SoftTabu − Base S+ (K1)` = +1.67pp [+0.00, +5.00] *(confounded with 4-action grammar activation)* | Ctrl Repair (N=70, Succ/Feas): `Greedy` 19/40→28/42, `WholePath` 20/39→29/36, **`CPAT` 25/51→43/59** (`CPAT − Greedy K1`: +8.57pp [+2.86, +15.15], `K2`: +21.43pp [+12.86, +30.00])
- **`test_ood` E2E `arm3_cpat_E+` K1→K2 Feasibility Accounting (`54→49/60` while Valid rises `35→37/60`, 0 valid regressions)**: `True→True=47`, `True→False=7` (all `{'out_of_bounds': 7}`: `6` directly extending their K=1 `goal_not_reached` prefix after EOS-ban, and `1` rewriting an earlier step `p6v22_test_ood_generate_00050`), `False→True=2`, `False→False=4`.

## Table 6C. Stage 6.2 Post-Diagnostic Combination — `Grid-Only M3 + CPAT` (4 E+ Arms + 2 S+ Arms, 0 Extra Retraining)

> Cost columns cover the **full `K≤2` chain** (`Actual Incr.` excludes shared `G`; `Standalone Equiv.` includes exact per-sample shared `G` cost from the source ledger, rounded once from raw `wall_ms`). Heuristic comparison baseline **Row-First Manhattan** solves `36/60` (`dev`), `41/60` (`test_id`), and `39/60` (`test_ood`) — higher overall than `Grid-Only M3 + CPAT` `K=2` (`35`, `37`, `32`), though `Grid-Only M3 + CPAT` still solves `6/24`, `2/19`, and `1/21` environments where Row-First fails (so Row-First is a comparison baseline, not a ceiling). Single training seed `405106`, reused Stage 5 test environments, unadjusted multiple-comparison `p`-values.

| Split | Arm | E2E `K=1` Succ (N=60) | E2E `K=1` Feas (N=60) | E2E `K=2` Succ (N=60) | E2E `K=2` Feas (N=60) | `Δ vs G` (`K=1`, 95% CI) | `Δ vs G` (`K=2`, 95% CI) | `RF-Fail Detours` (`K1→K2`) | `R1` Exact / Err-Prefix Rep | Hard-Ban Fired / Infeas | K≤2 Actual Wall / Out Toks | K≤2 Standalone Wall / Out Toks |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | `G` (shared baseline) | 26/60 (43.3%) | 33/60 | — | — | `0.00pp` | `0.00pp` | `0`/24 | — | — | 0.00s / 0 | 2.93s / 347 |
| `dev` | `arm0_greedy_E+` | 27/60 (45.0%) | 34/60 | **27/60 (45.0%)** | 34/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 32/34 (94.1%) / 33/34 | 0 / 0 | 3.36s / 402 | 6.29s / 749 |
| `dev` | `arm1_grammar_E+` | 27/60 (45.0%) | 34/60 | **27/60 (45.0%)** | 34/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 32/34 (94.1%) / 33/34 | 0 / 0 | 3.49s / 402 | 6.42s / 749 |
| `dev` | `arm2_wholepath_ban_E+` | 27/60 (45.0%) | 31/60 | **27/60 (45.0%)** | 31/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 0/34 (0.0%) / 26/34 | 80 / 0 | 4.26s / 500 | 7.19s / 847 |
| `dev` | `arm3_cpat_E+` | 29/60 (48.3%) | 47/60 | **35/60 (58.3%)** | 52/60 | +5.00pp [+0.00, +11.67] | +15.00pp [+6.67, +25.00] | `1→6` | 0/34 (0.0%) / 0/34 | 68 / 0 | 3.71s / 424 | 6.64s / 771 |
| `dev` | `arm4_splus_baseline` | 26/60 (43.3%) | 33/60 | **26/60 (43.3%)** | 33/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 33/34 (97.1%) / 34/34 | 0 / 0 | 14.71s / 1997 | 17.64s / 2344 |
| `dev` | `arm5_splus_soft_tabu` | 27/60 (45.0%) | 35/60 | **27/60 (45.0%)** | 36/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 30/34 (88.2%) / 31/34 | 0 / 0 | 14.38s / 1951 | 17.31s / 2298 |
| `test_id` | `G` (shared baseline) | 29/60 (48.3%) | 34/60 | — | — | `0.00pp` | `0.00pp` | `0`/19 | — | — | 0.00s / 0 | 2.80s / 328 |
| `test_id` | `arm0_greedy_E+` | 30/60 (50.0%) | 35/60 | **30/60 (50.0%)** | 35/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 28/31 (90.3%) / 30/31 | 0 / 0 | 2.93s / 344 | 5.73s / 672 |
| `test_id` | `arm1_grammar_E+` | 30/60 (50.0%) | 35/60 | **30/60 (50.0%)** | 35/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 28/31 (90.3%) / 30/31 | 0 / 0 | 3.00s / 344 | 5.80s / 672 |
| `test_id` | `arm2_wholepath_ban_E+` | 30/60 (50.0%) | 34/60 | **30/60 (50.0%)** | 31/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 0/31 (0.0%) / 25/31 | 74 / 0 | 3.69s / 432 | 6.49s / 760 |
| `test_id` | `arm3_cpat_E+` | 35/60 (58.3%) | 54/60 | **37/60 (61.7%)** | 49/60 | +10.00pp [+3.33, +18.33] | +13.33pp [+5.00, +21.67] | `1→2` | 0/31 (0.0%) / 0/31 | 60 / 0 | 3.13s / 357 | 5.93s / 685 |
| `test_id` | `arm4_splus_baseline` | 29/60 (48.3%) | 34/60 | **29/60 (48.3%)** | 34/60 | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | `0→0` | 30/31 (96.8%) / 31/31 | 0 / 0 | 14.08s / 1899 | 16.88s / 2227 |
| `test_id` | `arm5_splus_soft_tabu` | 31/60 (51.7%) | 36/60 | **31/60 (51.7%)** | 36/60 | +3.33pp [+0.00, +8.33] | +3.33pp [+0.00, +8.33] | `0→0` | 28/31 (90.3%) / 29/31 | 0 / 0 | 13.72s / 1852 | 16.52s / 2180 |
| `test_ood` | `G` (shared baseline) | 25/60 (41.7%) | 34/60 | — | — | `0.00pp` | `0.00pp` | `0`/21 | — | — | 0.00s / 0 | 3.04s / 363 |
| `test_ood` | `arm0_greedy_E+` | 27/60 (45.0%) | 38/60 | **27/60 (45.0%)** | 38/60 | +3.33pp [+0.00, +8.33] | +3.33pp [+0.00, +8.33] | `0→0` | 30/35 (85.7%) / 31/35 | 0 / 0 | 3.50s / 416 | 6.54s / 779 |
| `test_ood` | `arm1_grammar_E+` | 27/60 (45.0%) | 38/60 | **27/60 (45.0%)** | 38/60 | +3.33pp [+0.00, +8.33] | +3.33pp [+0.00, +8.33] | `0→0` | 30/35 (85.7%) / 31/35 | 0 / 0 | 3.59s / 416 | 6.63s / 779 |
| `test_ood` | `arm2_wholepath_ban_E+` | 28/60 (46.7%) | 33/60 | **28/60 (46.7%)** | 33/60 | +5.00pp [+0.00, +11.67] | +5.00pp [+0.00, +11.67] | `0→0` | 0/35 (0.0%) / 22/35 | 73 / 0 | 4.28s / 502 | 7.32s / 865 |
| `test_ood` | `arm3_cpat_E+` | 29/60 (48.3%) | 50/60 | **32/60 (53.3%)** | 51/60 | +6.67pp [+1.67, +13.33] | +11.67pp [+5.00, +20.00] | `0→1` | 0/35 (0.0%) / 0/35 | 65 / 0 | 3.92s / 455 | 6.96s / 818 |
| `test_ood` | `arm4_splus_baseline` | 26/60 (43.3%) | 36/60 | **26/60 (43.3%)** | 36/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 33/35 (94.3%) / 33/35 | 0 / 0 | 14.20s / 1932 | 17.25s / 2295 |
| `test_ood` | `arm5_splus_soft_tabu` | 26/60 (43.3%) | 36/60 | **26/60 (43.3%)** | 36/60 | +1.67pp [+0.00, +5.00] | +1.67pp [+0.00, +5.00] | `0→0` | 33/35 (94.3%) / 33/35 | 0 / 0 | 14.24s / 1932 | 17.29s / 2295 |

#### Key Paired Contrasts & Controlled Repair CPAT (Grid-Only M3; E2E N=60, Controlled Repair N=70)

- **`dev`**: E2E `CPAT − WholePath (K2)` = +13.33pp [+5.00, +21.67] (`+8/−0`, exact sign `p=0.0078`); Ctrl `CPAT − WholePath (K2)` = +18.57pp [+9.86, +28.12] | E2E `SoftTabu − Base S+ (K1)` = +1.67pp [+0.00, +5.00] *(confounded with 4-action grammar activation)* | Ctrl Repair (N=70, Succ/Feas): `Greedy` 32/45→34/47, `WholePath` 33/42→36/41, **`CPAT` 40/54→49/57** (`CPAT − Greedy K1`: +11.43pp [+4.23, +19.44], `K2`: +21.43pp [+12.68, +30.49])
- **`test_id`**: E2E `CPAT − WholePath (K2)` = +11.67pp [+5.00, +20.00] (`+7/−0`, exact sign `p=0.0156`); Ctrl `CPAT − WholePath (K2)` = +22.86pp [+12.33, +33.33] | E2E `SoftTabu − Base S+ (K1)` = +3.33pp [+0.00, +8.33] *(confounded with 4-action grammar activation)* | Ctrl Repair (N=70, Succ/Feas): `Greedy` 30/44→33/43, `WholePath` 32/42→35/36, **`CPAT` 43/56→51/58** (`CPAT − Greedy K1`: +18.57pp [+9.46, +28.36], `K2`: +25.71pp [+14.75, +35.94])
- **`test_ood`**: E2E `CPAT − WholePath (K2)` = +6.67pp [+1.67, +13.33] (`+4/−0`, exact sign `p=0.1250`); Ctrl `CPAT − WholePath (K2)` = +14.29pp [+5.56, +23.88] | E2E `SoftTabu − Base S+ (K1)` = +0.00pp [+0.00, +0.00] *(confounded with 4-action grammar activation)* | Ctrl Repair (N=70, Succ/Feas): `Greedy` 16/40→19/37, `WholePath` 16/39→22/32, **`CPAT` 17/50→32/52** (`CPAT − Greedy K1`: +1.43pp [+0.00, +4.55], `K2`: +18.57pp [+9.09, +28.57])
- **Dev Combination Lead Did Not Replicate on Held-Out Test Splits (`Grid+CPAT − Coords+CPAT` K2)**: `dev`=+6.67pp [-6.67, +18.33]; `test_id`=-3.33pp [-13.33, +5.00]; `test_ood`=-8.33pp [-18.33, +1.67] (all 95% CIs span 0).

## Table 6B. Stage 6.2 Post-Diagnostic Innovation B — `Grid-Only` 2D Spatial-Grid Serialization (Mechanistic Negative Result)

| Split | System | `G` Succ / Feas (N=60) | Verify F1 (N=70) / Loc (N=35) | `Col Loc` / `Col Det` (N=9) | Valid False-Rej (N=35) | Ctrl `E+` K1→K2 (Succ/Feas) | Ctrl `S+` K1 (Succ/Feas) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | `Coords-M3 (Stage 5)` | 27/34 (45.0%) | 0.8693 / 21/35 | **1/9** / 6/9 | 0/35 (0.0%) | 35/46→37/48 | 28/47 |
| `dev` | `Grid-Only M3` | 26/33 (43.3%) | 0.8389 / 20/35 | **0/9** / 4/9 | 0/35 (0.0%) | 32/45→34/47 | 23/43 |
| `test_id` | `Coords-M3 (Stage 5)` | 35/40 (58.3%) | 0.7917 / 20/35 | **0/9** / 1/9 | 0/35 (0.0%) | 30/42→32/42 | 20/38 |
| `test_id` | `Grid-Only M3` | 29/34 (48.3%) | 0.7636 / 18/35 | **0/9** / 1/9 | 0/35 (0.0%) | 30/44→33/43 | 18/39 |
| `test_ood` | `Coords-M3 (Stage 5)` | 27/34 (45.0%) | 0.8693 / 23/35 | **0/9** / 3/9 | 0/35 (0.0%) | 19/40→28/42 | 12/38 |
| `test_ood` | `Grid-Only M3` | 25/34 (41.7%) | 0.7967 / 19/35 | **0/9** / 2/9 | 0/35 (0.0%) | 16/40→19/37 | 7/35 |

### Table 6B-2. Fixed-Candidate Cross-Verifier Audit on Stage 5 `Coords-M3 G` Failures

| Split | Stage 5 `G` Fails | Collision Fails | `Coords-M3 S+` R1 Col Det | `Grid-Only` Col Det | `Grid-Only` Col False-Accept (`valid=True`) | `Grid-Only` Col Parse-Error / Abstain | `Grid-Only` Col Localized |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | 33 | 23 | 2/23 (8.7%) | **2/23** (8.7%) | 21 | 0 | **0/23** (0.0%) |
| `test_id` | 25 | 19 | 0/19 (0.0%) | **0/19** (0.0%) | 19 | 0 | **0/19** (0.0%) |
| `test_ood` | 33 | 24 | 1/24 (4.2%) | **0/24** (0.0%) | 24 | 0 | **0/24** (0.0%) |

## Table 7. Project-Wide Computational Efficiency & `CostLedger` Accounting (`RTX 4060 Ti 8GB` vs `20.0 GPU-h` Cap)

| Stage / Ledger | Scope | Actual GPU Train Steps | Actual GPU Infer Calls | Standalone GPU Train Steps / Infer Calls | Actual GPU In / Out Toks | Actual GPU Wall (s) / GPU-h | Standalone GPU Wall (s) / GPU-h | Peak VRAM Act / Std (MiB) | CPU Exec Online / Offline |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data_build` | Stage 1 Data Build (CPU only) | 0 | 0 | 0 / 0 | 0 / 0 | 0.00s / 0.0000 (CPU 3.52s) | 0.00s / 0.0000 | — / — | 0 / 6,912 |
| `stage5_main` | Stage 5 Sealed Main Line (`run_formal_v22/cost_ledger.jsonl`) | 14,100 | 6,534 | 14,100 / 7,734 | 9,762,243 / 812,038 | 1502.40s / 0.4173 | 1569.77s / 0.4360 | 4533/4896 / 4533/4896 | 2,732 / 7,311 |
| `stage61_appendix` | Stage 6.1 Isolated Appendix (`tier2_stage6`) | 16,050 | 14,403 | 16,050 / 16,803 | 12,676,577 / 1,118,729 | 2615.99s / 0.7267 | 2744.46s / 0.7623 | 4778/5296 / 4778/5296 | 6,155 / 15,423 |
| `stage62_gate1_dev` | Stage 6.2 Gate 1 (`dev` + Grid-Only Train on `train`) | 3,000 | 2,432 | 3,000 / 2,552 | 3,705,999 / 225,065 | 417.23s / 0.1159 | 423.24s / 0.1176 | 1753/2338 / 1753/2338 | 2,172 / 2,345 |
| `stage62_gate2_all` | Stage 6.2 Gate 2 (`dev/test_id/test_ood`, 0 Retrain) | 0 | 6,460 | 3,000 / 8,980 | 1,549,328 / 79,681 | 620.88s / 0.1725 | 931.79s / 0.2588 | — / 1753/2338 | 5,704 / 6,760 |
| **SUBTOTAL (Selected Final Ledgers)** | **Above 5 Primary Ledgers Only** | **33,150** | **29,829** | — | — | **5156.51s / 1.4324 GPU-h** (7.16% of 20h cap) | — | **4778 / 5296** | **16,763 / 38,751** |
| `stage5_phase_a_dev_infer` | Stage 5 Gate A `dev` Infer Only (train counted once in `stage5_main`) | 0 | 2,023 | 0 / 2,383 | 290,983 / 11,589 | 97.40s / 0.0271 | 119.95s / 0.0333 | — / — | 986 / 2,175 |
| `stage5_phase_b_dev_infer` | Stage 5 Gate B `dev` Infer Only (train counted once in `stage5_main`) | 0 | 2,981 | 0 / 3,461 | 455,645 / 28,583 | 221.91s / 0.0616 | 249.08s / 0.0692 | — / — | 1,359 / 3,101 |
| `stage5_pilots_decode` | 4 Option A Pilots Decode Benchmarks (`4×30`; 160 train steps in `stage5_main`) | 0 | 120 | — | — / 2,088 | 14.62s / 0.0041 | — | 1474/1478 / 1474/1478 | 0 / 0 |
| **TOTAL (All Accountable Formal GPU)** | **Full Formal Track (Training Counted Once)** | **33,150** | **34,953** | — | — | **5490.44s / 1.5251 GPU-h** (7.63% of 20h cap) | — | **4778 / 5296** | **19,108 / 44,027** |

> **精确记账、上游核验与代码守卫口径 (Verified Full Formal Audit)**:
> 1. **主账本小计 vs 全正式轨可核算总计**：上方 5 份主账本小计为 `33,150` 训练步、`29,829` 推理调用、`5156.51s / 1.4324 GPU-h`（占 20h 额度 `7.16%`）。因 Stage 5 人工分阶段闸门（`--stop-after phase_a / phase_b / all`）虽复用已训权重（训练步仅计一次）但在 Phase A 与 Phase B 实际执行了 `2,023` 次（`97.40s`）与 `2,981` 次（`221.91s`）`dev` GPU 推理，且 4 个 Option A Pilot 另执行了 `120` 次（`4×30`，`14.62s`）解码基准测试（`decode_pilot`），将上述实际 GPU 推理全部纳入后，**全正式轨可核算合计为 `33,150` 训练步、`34,953` 次推理、`5490.44s / 1.5251 GPU-h`（占 20h 额度 `7.63%`）**。4 个 Option A Pilot 的 `160` 个训练步（`21.22s`）均无缝续训并已完整计入 `stage5_main`（0 浪费梯度步）。
> 2. **训练步数与推理调用严格分列**：Stage 6.2 Gate 2 的 Standalone 原始汇总 `11,980` 实为 `3,000` 历史 Grid-Only 训练步（`cache_hit=True` 回放，因 manifest 秒数保留三位小数较 Gate 1 原始计时多 `0.338 ms`）+ `8,980` 推理调用（其中 `6,460` 实际增量 + `2,520` 共享 `G` 缓存回放：`2,160` 来自 36 组 CPAT 臂 + `360` 来自 6 组 `grid_only` 常规评估 `S+/E+` 共享 `G`）。Gate 2 实际推理显存峰值未逐调用记录（故 Actual VRAM 栏记 `—` 即未测，未对 Gate 2 推理显存增量作无实测宣称）。
> 3. **Gate 2 执行器明细**：在线 `5,704` 次、已记账离线 `6,760` 次 = `eval_final` `4480` + `eval_r1` `900` + `eval_in`（受控修复 `pipeline.py:597` 计 `630` + E2E `pipeline.py:801` 计 `360`）`990` + `eval`（重生成评估）`210` + `eval_g`（`G` 评估）`180`；后处理评分/曼哈顿绕障/自助法内的纯 CPU 复算不另记账，账面 CPU `wall_ms=0.0` 表示未计时。
> 4. **执行器代码守卫准确边界**：独立 `verify` 入口（`src/p6_models/pipeline.py:248`）、全部 `S` / `S+` 验证与自反馈/修复分支（`pipeline.py:345,431`、`run_stage6_innovations.py:537,637,650`）以及固定候选 `cross_verifier`（`run_stage6_innovations.py:1492`）均显式运行在 `forbid_online_executor()` 守卫内；仅常规 `G` 生成调用（`pipeline.py:668`）未包裹该上下文管理器（`HFModelRunner` 无执行器依赖，且对应 `G` / `verify` / `S` / `S+` / `cross_verifier` 分支账本实测 `executor_calls_online == 0`，其后 `:723` 的 `execute()` 为离线评估 `online=False`）。
> 5. **正式数据集上游 Layer 2 执行器核验（`data_manifest.json`）**：共核验 `6,912` 个唯一 `(task, route)` 对（`7,820` 次出现），其中 **`6,305` 个规范 4 动作 `(task, route)` 对与上游 `executor-point-sg.py` 的 `is_goal` 返回码 `0` 失配（`100.0%` 一致）**；**`607` 个含非规范动作（`jump`）的对严格首错分布为 `illegal_action` 603、`out_of_bounds` 3、`collision` 1，其中 `370` 个返回码与上游 `is_goal` 不同**（上游宽松解析跳过未知词元，本项目严格执行器按优先级判定首错步与原因）。
