# AIAA 4051 NLP Project 6 — Locked Writing & Defense Redlines

> **Audit Status**: **PASS WITH NOTES** (External independent review + internal 10,035-assertion sample-level re-verification on commit `8315579`, `57 passed, 0 skipped`). Every statement in the Report, Poster, and 12% Personal Code Interview MUST obey the redlines below without exception.

---

## 1. Strict Experimental Scope Labels (Never Conflate!)

| Experimental Track / Stage | Archived Directory (Read-Only) | Required Label in Report / Poster |
| :--- | :--- | :--- |
| **Stage 5 Main Line** | `artifacts/formal/run_formal_v22/` | **Primary Sealed Formal Main Results** (one-shot evaluation on held-out `test_id` / `test_ood`; primary model `google/flan-t5-small` selected strictly on `dev`). |
| **Stage 6.1 Extensions** | `artifacts/formal/tier2_stage6/` | **Isolated Tier-2 Systematic Appendix** (formal 2×2 `M0/M1/M2/M3`, cross-architecture 77M/139M/248M `M3`, 3-seed sensitivity `405106/405107/405108`). |
| **Stage 6.2 Gate 1 & Gate 2** | `artifacts/formal/tier2_stage6_innovations/` & `artifacts/formal/tier2_stage6_innovations_gate2/` (`commit 8315579`) | **Post-Diagnostic Exploration on Already-Seen Test Environments** (designed from Stage 5 failure traces: **Gate 1** trained `Grid-Only M3` on `train/dev` and ran the `dev` gate; **Gate 2** performed **0 retraining** and evaluated once across `dev / test_id / test_ood` on frozen `Coords-M3` `30ad583e...` & `Grid-Only M3` `ae2ce839...`). |

- Always distinguish `test_ood` panels clearly: **`Verify` (N=70, 35 invalid) and `Controlled Repair` (N=70) are controlled double-error OOD (`m=2`)**, whereas **`End-to-End Generate` (N=60) is a held-out environment E2E control**.

---

## 2. Three Strong Claims (Fully Backed by Evidence)

1. **ST-CoT + Multitask Super-Additivity (`M0 → M3`) & Candidate Action Numbering (`+40.00pp` Loc Acc)**:
   - Formal 2×2 decomposition (`Flan-T5-small`, `seed=405106`) shows strong super-additivity (`Δ(M3−M0) − [Δ(M1−M0) + Δ(M2−M0)]`): `+0.2120` (`dev`), `+0.2468` (`test_id`), `+0.2072` (`test_ood`). Neither `M1` (ST-CoT per-task, `G=3.3%–5.0%`) nor `M2` (multitask without ST-CoT, `G=0.0%–1.7%`) unlocks generation; only their joint combination `M3` reaches `45.0% / 58.3% / 45.0%` using 1 shared 77M model (vs 3 per-task models).
   - Candidate action numbering (`1:down 2:right` vs plain `down right`, `dev` Verify) yields `+0.3353 [+0.2370, +0.4507]` Macro-F1 and `+40.00pp [+25.71, +57.14]` localization accuracy.
2. **Diagnostic Prefix-Edge Value of CPAT (`Coords-M3 + CPAT`, 0 Retraining) Beyond Whole-Path Deduplication**:
   - Eliminates Round-1 exact-route repeat (`81.8%–96.0% → 0.0%`) AND error-prefix repeat (`90.9%–100% → 0.0%`), whereas `WholePath-Ban` still preserves the original failing prefix on `26/33` (`dev`), `20/25` (`test_id`), and `25/33` (`test_ood`) routes.
   - **Strongest empirical regime is Controlled Repair (`N=70`, K=2)**: `CPAT` beats `Greedy E+` by `+17.14pp [+8.96, +26.76]` (`dev`, 37→49), `+20.00pp [+10.77, +29.17]` (`test_id`, 32→46), and `+21.43pp [+12.86, +30.00]` (`test_ood`, 28→43), and beats `WholePath-Ban` by `+17.14pp` / `+20.00pp` / **`+20.00pp [+11.11, +28.99]`** (`test_ood`, 29→43).
   - Across 991 CPAT repair outputs (889 with non-empty hard-ban sets) across both models and all 3 splits: `0` hard-ban violations, `0` decoder infeasibilities, `0` K1→K2 valid regressions across all 42 `E+` panels.
3. **Mechanistic Negative Result for `Grid-Only` 2D Spatial-Grid Serialization**:
   - Under matched 4k/3ep/210-mask budget, `Grid-Only M3` underperforms `Coords-M3` across all 3 splits on `G`, `Verify F1`, `Verify Loc`, and `Ctrl S+` (while on `test_id Ctrl E+` it ties K1 at `30/70` vs `30/70` and slightly leads K2 at `33/70` vs `32/70`, still trailing on `dev` `32/34` vs `35/37` and `test_ood` `16/19` vs `19/28`).
   - On the exact same Stage 5 `G` collision failures (`23 / 19 / 24` across `dev / test_id / test_ood`), `Coords-M3 S+` R1 detects `2/23, 0/19, 1/24` and `Grid-Only` detects `2/23, 0/19, 0/24` with **`0` parse errors** (all `43` test-split collision misses parsed cleanly as `valid=True` with `0` parse errors), and `0/9` collision localization on all 3 Verify splits. Scope cleanly: *under this 77M encoder-decoder, frozen training recipe, and 2D ASCII serialization, rewriting obstacle format does not resolve collision blindness*.

---

## 3. Three Downgraded Claims (Mandatory Statistical & Scope Limits)

1. **CPAT Is a Local Frozen-Model Repair Improvement — NOT General Detour Planning**:
   - On E2E K2 `CPAT − WholePath-Ban`, always report comparator, point diff, cluster bootstrap 95% CI, AND discordant pair counts / exact two-sided sign-test `p` together: `dev` `+6.67pp [+1.67, +13.33]` (`+4/−0`, `p=0.1250`), `test_id` `+6.67pp [+1.67, +13.33]` (`+4/−0`, `p=0.1250`), `test_ood` `+11.67pp [+5.00, +20.00]` (`+7/−0`, `p=0.0156`). Disclose single training seed (`405106`), unadjusted multiple comparisons, and post-diagnostic reuse of already-seen Stage 5 test environments.
   - Proactively disclose the **obstacle-blind Row-First Manhattan baseline**: `36/60` (`dev`), `41/60` (`test_id`), `39/60` (`test_ood`) — STILL HIGHER than BOTH neural `Coords-M3 + CPAT K2` (`31`, `39`, `37`) AND `Grid-Only M3 + CPAT K2` (`35`, `37`, `32`)! And on `RF-Fail` obstacle maps, `Coords-M3 + CPAT` rescues only `0→2/24`, `0→1/19`, `2→2/21` detours.
   - Explicitly explain the `test_ood` E2E `arm3_cpat_E+` K1→K2 Feasibility drop (`54→49/60` while Valid rises `35→37/60`): early-stop protects `valid=True` (0 regressions), NOT `feasible=True, valid=False` (`goal_not_reached`); banning `EOS` at K1 causes 7 safe-but-incomplete routes to fail `out_of_bounds` (`True→False=7`: `6` extending their K1 prefix directly, `1` rewriting an earlier step `p6v22_test_ood_generate_00050`) while 2 infeasible routes become feasible (`False→True=2`, net `-5`).
2. **Never Overclaim "Negative Synergy" — State Precisely: "Dev Combination Lead Did Not Replicate on Test Splits"**:
   - `Grid-Only M3 + CPAT` vs `Coords-M3 + CPAT` at K2: `35:31` (`dev`, `+6.67pp [-6.67, +18.33]`), `37:39` (`test_id`, `-3.33pp [-13.33, +5.00]`), `32:37` (`test_ood`, `-8.33pp [-18.33, +1.67]`). All three CIs span 0 (and difference-in-differences relative to each model's Greedy E+ is `+6.67 / +5.00 / -3.33pp`, all spanning 0). Reject claiming stable synergy from `dev`, AND avoid claiming a proven universal negative interaction.
3. **`S+ Soft-Tabu` Is an Exploratory Weak Signal Confounded with Grammar Constraints**:
   - Gains over `S+` baseline are small and all 95% CIs include 0 (`+2/+1/+1` on Coords, `+1/+2/+0` on Grid).
   - Because `arm5_splus_soft_tabu` invokes `cpat_repair_fn` (which activates 4-action grammar constraints + soft penalty `λ=4.0`) while `arm4_splus_baseline` uses unconstrained `repair_plan` without a grammar-only `S+` control, NEVER attribute those 1–2 sample differences solely to `λ=4.0`.

---

## 4. Mandatory Accounting, Table & Code-Precision Corrections

1. **Table Formatting**: Use continuous single tables across `dev / test_id / test_ood` (`deliverables/final_tables.md`), separate `Success (n/60)` and `Feasible (n/60)` columns, label CPAT cost columns explicitly as **`K≤2` chain**, title Table 6A as **"4 E+ Arms + 2 S+ Arms"** (`Coords+CPAT` `31/39/37` vs Row-First `36/41/39`) and Table 6C as **"Combination"** (`Grid+CPAT` `35/37/32` vs Row-First `36/41/39`).
2. **Full Formal GPU Total & Training Steps vs. Inference Calls**:
   - **Selected 5 Primary Ledgers Subtotal**: `33,150` training steps, `29,829` inference calls, `5,156.51s` (`1.4324 GPU-h`, `7.16%` of 20h cap).
   - **All Accountable Formal GPU Total (Primary Headline Number)**: Counting training strictly once (`33,150` unique steps, since Stage 5 Phase B/All reused checkpoints and Option A pilots resumed seamlessly) and adding Stage 5 Phase A (`2,023` actual `dev` infer calls, `97.40s`), Stage 5 Phase B (`2,981` actual `dev` infer calls, `221.91s`), and the 4 Pilots' `decode_pilot` benchmarks (`120` calls, `14.62s`), the full accountable formal track totals **`33,150` training steps, `34,953` inference calls, `5,490.44s`, `1.5251 GPU-h` (`7.63%` of 20h cap)**.
   - Never conflate training steps and inference calls into a single `11,980` figure! Gate 2 Standalone = `3,000` replayed Gate 1 training steps (`cache_hit=True`, `+0.338 ms` rounding delta from 3-decimal `train_manifest.json`) + `8,980` inference calls (`6,460` actual + `2,520` shared-`G` cache hits). Gate 2 Actual = `0` training steps + `6,460` inference calls (`620.88s` / `0.1725 GPU-h`; per-call inference VRAM delta was not logged — NEVER claim "zero extra VRAM").
3. **Offline Executor Breakdown**: Gate 2 `5,704` online / `6,760` logged offline = `4,480 eval_final` + `900 eval_r1` + **`990 eval_in` (`630` ctrl at `pipeline.py:597` + `360` E2E at `pipeline.py:801`)** + `210 eval` (regen) + `180 eval_g`. CPU `wall_ms=0.0` means unmeasured (not literally 0 ns), and post-hoc scoring/detour/bootstrap CPU calls are unbilled.
4. **`forbid_online_executor()` Scope**: Explicitly wraps standalone `verify` (`src/p6_models/pipeline.py:248`), all `S`/`S+` verification & self-feedback/repair branches (`pipeline.py:345,431`, `run_stage6_innovations.py:537,637,650`), and `cross_verifier` (`run_stage6_innovations.py:1492`); only standard `G` generation (`src/p6_models/pipeline.py:668`) is not wrapped in that context manager (`HFModelRunner` has zero executor imports, all ledgers empirically record `executor_calls_online == 0`, and `:723` `execute()` is offline `online=False`).
5. **`dev_fb_probe` Naming & Training Schedule**: Describe `length_valid_shuffled_state` strictly as **"step-upper-bound-constrained permutation (`step <= L+1`, 0 OOR, but 51/70 donor `failed_action` mismatches with receptor step)"**, and note that `uninformative_state` still provides the `invalid` verdict. Training uses **linear LR schedule with 6% warmup** (`src/p6_models/trainer.py:609`), NOT cosine.
6. **Code Interview Exactness**:
   - Standard panels reuse `G` via `InitialGenCache` (`src/p6_models/pipeline.py:146`); CPAT enters the shared-`G` import branch at `scripts/run_stage6_innovations.py:1022`, reads validated `pred_e2e_G.jsonl` by `sample_id` at `:1023`, loads source per-sample `G` cost records at `:1032`, and replays/logs them into the ledger at `:1167`; Gate 2 pre-load dual-checkpoint validation calls live at `:2166` (sealed `Coords-M3`) and `:2219` (`Grid-Only M3`).
   - All public scoring entrypoints join strictly by `sample_id` (zero `zip()`); the internal Macro-F1 helper `src/p6_core/scorer.py:253` contains one `zip()` strictly AFTER validating equal lengths.
   - Formal dataset Layer 2 upstream `executor-point-sg.py` parity (`artifacts/formal/data_formal_v22/data_manifest.json:257`): across `6,912` unique `(task, route)` pairs (`7,820` occurrences), all **`6,305` canonical 4-action `(task, route)` pairs have `0` upstream `is_goal` return-code mismatches (100% parity)**; among **`607` non-canonical (`jump`-containing) pairs, `370` show expected return-code divergences** (upstream skips unknown tokens, whereas our strict executor `src/p6_core/executor.py` classifies them `illegal_action` and supplies exact first-error step and failure reason; `DESIGN_v2.md:238`).
