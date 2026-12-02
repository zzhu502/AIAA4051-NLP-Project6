# AIAA 4051 NLP Project 6 — Academic Poster Content & Visual Blueprint (10% / 100 pts)

> **Rubric Coverage Map (100 pts → 10% course grade)**:
> - **Participation (10 pts)**: 3-minute structured oral pitch + crisp Q&A handling below.
> - **Base Content (60 pts)**: Panel 1 Background (20) · Panel 2 Solution & Pipeline (20) · Panel 3 Main & Post-Diagnostic Experiments (20).
> - **Advanced Content (30 pts)**: Panel 4 Baselines & 2×2 / Numbering / Coord-Null Ablations (10) · Panel 5 Formal Theory & Invariants (10) · Panel 6 Verified Full-Chain Case Studies (10).
> - **Source of Truth**: Every number below matches `deliverables/final_tables.md` and `deliverables/case_library.md` bit-for-bit and obeys `deliverables/WRITING_REDLINES.md`.

---

## Poster Header Banner (Full Width, Top)

- **Title**: **When Verification Guides Repair — and When Decoding Must Intervene: Structured State-Tracking & Counterfactual Prefix-Action Tabu for Small-LM Grid Path Planning**
- **Subtitle**: *AIAA 4051 NLP Project 6 · Single-Goal PPNL Generate–Verify–Repair Benchmark (`6×6` Env-Disjoint, Single-Error ID & Double-Error OOD)*
- **Key Headline Strip (4 Highlight Badges)**:
  1. **`M0 → M3` Super-Additivity**: 1 shared 77M model lifts `G` SR `+41.7–53.3pp` (`3.3–5.0% → 45.0–58.3%`) & Verify F1 `+0.14–0.24` (`0.63–0.65 → 0.79–0.87`).
  2. **Action Numbering (`1:act`)**: `+40.00pp` localization accuracy (`22.9% → 62.9%`) on `dev` with `+11.0` input tokens.
  3. **Post-Diagnostic CPAT (`0` Retraining)**: `+17.1–21.4pp` Controlled Repair K2 over Greedy `E+` (all 95% CIs > 0); eliminates `82–96% → 0.0%` fixed-point collapse.
  4. **Compute Efficiency**: Total accountable formal GPU = **`1.5251 GPU-h`** (`7.63%` of 20h cap; `1.4324 GPU-h` across 5 primary ledgers) on `1× RTX 4060 Ti 8GB` (`bf16`).

---

## Visual Layout (3-Column A0 Landscape Grid)

- **Left Column**: Panel 1 (Background & Motivation) + Panel 2 (Method: ST-CoT Multitask + Post-Diagnostic CPAT)
- **Center Column**: Panel 3 (Main Results & Post-Diagnostic Exploration) + Panel 4 (Baselines, 2×2 Synergy & Ablations)
- **Right Column**: Panel 5 (Formal Theory & Falsifiable Invariants) + Panel 6 (Verified Visual Case Studies) + Footer (Compute & Reproducibility)

---

## Panel 1: Background & Motivation (Base Content — 20 pts)

- **Why Grid Path Planning Fails in Small Seq2Seq LMs**:
  - Zero-shot `Flan-T5-small` (77M) solves **`0/60 (0.0%)`** paths across `dev`, `test_id`, and `test_ood`.
  - Even task-specific fine-tuning (`M0`, 3 separate models) achieves only **`3.3%–5.0%`** direct generation SR and **`5.7%`** double-error OOD repair SR.
- **Core Research Question**: *Can explicit verification (self-generated vs. symbolic executor) and structured state feedback improve plan validity, feasibility, and double-error recovery under strict compute budgets (`≤4,000` train examples, `≤3` epochs)?*
- **Benchmark Hygiene (`formal-v2.2`, `seed=405106`)**:
  - Official PPNL `6×6` single-goal environments partitioned strictly by `env_hash` (**0 environment overlap** across `train / dev / test_id / test_ood`: `637 / 60 / 60 / 60` unique maps).
  - Budgets: `4,000` train (`1,200 G / 1,400 V [700 valid, 700 invalid] / 1,400 R`), `200` each for `dev`, `test_id` (`m=1` single error), and `test_ood` (`60 G` held-out env control; `70 V` = `35` valid [18 shortest, 17 non-shortest] + `35` `m=2` double-error invalid; `70 R` = all `70` `m=2` double-error invalid).
  - Exact executor contract verified against official PPNL `executor-point-sg.py` (`data_manifest.json`: **`6,305` canonical 4-action `(task, route)` pairs with `0` upstream `is_goal` return-code mismatches [100.0% parity]**; `607` non-canonical pairs have strict first errors `603 illegal_action`, `3 out_of_bounds`, `1 collision`, with `370` differing from upstream `is_goal` return code).

---

## Panel 2: Solution — Unified ST-CoT Multitask (`M3`) & Post-Diagnostic CPAT (Base Content — 20 pts)

```mermaid
flowchart LR
    G["Grid Task (S, G, Obstacles)"] --> M3["Single Shared 77M Flan-T5-small (M3)"]
    M3 -->|"G: Direct Plan"| P0["Candidate Route a_1..a_L"]
    P0 -->|"S+ Branch (forbid_online_executor)"| V["Indexed ST-CoT Verifier + 5 Consistency Gates"]
    P0 -->|"E+ Branch (Symbolic Oracle)"| EX["Exact Grid Executor"]
    V -->|"Self State-Feedback (null fallback if gate fails)"| R["State-Conditioned Repair (K=1..2)"]
    EX -->|"Exact State-Feedback + Early Stop if Valid"| R
    EX -->|"Post-Diagnostic CPAT: TabuEdge(prefix, failed_act)"| CPAT["Subword-Trie Prefix Masking (LogitsProcessor, 0 Retrain)"]
    CPAT --> R
    R --> OUT["Repaired Action Sequence"]
```

- **Stage 5 Main Method (`M3`, 1 Shared 77M Checkpoint)**:
  1. **Indexed Action Serialization**: `1:down 2:right ...` anchors step indices cleanly.
  2. **Structured State-Tracking CoT (`ST-CoT`)**: `0:r0,c0 1:r1,c1 ... || invalid | step=t | reason=r` inside `forbid_online_executor()` (`pipeline.py:379-397`): verdict parse errors (`parse_ok=False`) keep the current route and stop; predicted `valid=True` early-stops; **only parsed-`invalid` outputs** run 5 public-input online consistency checks (`parser.py:369-427`: verdict+trace parse, trace length & consecutive 0-based indices, terminal marker vs verdict/reason, `t=0` matches public `start`, and 4-adjacent transitions matching public candidate actions — zero obstacle/executor lookup) and fall back to `state_null` coordinates for repair if a trace check fails.
  3. **Multitask Joint Training + 15% Deterministic `coord_null` Mask (`210/1,400`)**: Trains a single 77M model on `G + V + R` while calibrating graceful degradation when coordinates are unavailable.
- **Stage 6.2 Post-Diagnostic Innovation A (`CPAT` — 0 Retraining)**:
  - **Root Diagnosis from Stage 5**: Greedy `E+` repair repeated the exact failed `G` route **`81.8%–96.0%`** of the time (fixed-point collapse!).
  - **Mechanism**: Given executor first-error `(step=t, reason=r)`, extract exact counterfactual tabu edge:
    - For `collision` / `out_of_bounds` at step `t`: forbid action `a_t` after prefix `(a_1, ..., a_{t-1})`.
    - For `goal_not_reached`: forbid immediate `EOS` after `(a_1, ..., a_L)`.
  - **Exact Subword-Trie Masking**: `CounterfactualTabuLogitsProcessor` tracks multi-token subword tries (compatible with both SentencePiece T5 & BPE BART) and sets only the diverging token of banned edges to `-∞` while preserving all valid continuations.

---

## Panel 3: Sealed Main Results & Post-Diagnostic Exploration (Base Content — 20 pts)

### A. Stage 5 Sealed Formal Main Results (`Flan-T5-small`, 77M, `K=1` unless noted)
| Split | System | `G` SR (Feas) | Verify F1 (N=70) / Loc (N=35) | Ctrl `S/S+` K1 | Ctrl `E/E+` K1 → K2 | E2E `E/E+` K1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `test_id` (`m=1`) | `M0` (3 models) | 5.0% (15/60) | 0.6513 / 34.3% | 12.9% | 22.9% → 22.9% | 5.0% |
| `test_id` (`m=1`) | **`M3` (1 model)** | **58.3%** (40/60) | **0.7917 / 57.1%** | **28.6%** | **42.9% → 45.7%** | **58.3%** |
| `test_ood` (`m=2`*) | `M0` (3 models) | 3.3% (13/60) | 0.6445 / 25.7% | 4.3% | 5.7% → 5.7% | 3.3% |
| `test_ood` (`m=2`*) | **`M3` (1 model)** | **45.0%** (34/60) | **0.8693 / 65.7%** | **17.1%** | **27.1% → 40.0%** | **50.0%** |

* \*On `test_ood`, Verify has `35` valid (`18` shortest, `17` non-shortest) + `35` double-error `m=2` invalid; Controlled Repair has all `70` `m=2` invalid; `G`/E2E is a `60`-env held-out control. All Stage 5 valid routes achieved `Opt-Given-Success = 100%`.*

### B. Stage 6.2 Post-Diagnostic Exploration (Gate 1 Trained `Grid-Only` Strictly on `train` [Evaluated on `dev`], commit `d18cdbb`; Gate 2 Zero Retraining on Already-Seen Stage 5 Test Envs, commit `8315579`; Single Seed `405106`, Unadjusted `p`)
- **Innovation A — Frozen `Coords-M3 + CPAT` (`K=2`)**:
  - **Controlled Repair (`N=70`, strongest evidence)**:
    - `test_id`: Greedy `32/70` → WholePath `32/70` → **`CPAT 46/70`** (`+20.00pp [+10.77, +29.17]` vs both!)
    - `test_ood`: Greedy `28/70` → WholePath `29/70` → **`CPAT 43/70`** (`+21.43pp [+12.86, +30.00]` vs Greedy, **`+20.00pp [+11.11, +28.99]`** vs WholePath!)
  - **E2E (`N=60`, `K=2`, 0 hard-ban violations, 0 infeasibilities)**:
    - Paired `CPAT − WholePath-Ban` (`K=2`): `dev` `27→31/60` (`+6.67pp [+1.67, +13.33]`, `+4/−0`, `p=0.1250`), `test_id` `35→39/60` (`+6.67pp [+1.67, +13.33]`, `+4/−0`, `p=0.1250`), `test_ood` **`30→37/60`** (`+11.67pp [+5.00, +20.00]`, `+7/−0`, `p=0.0156`; `+16.67pp [+8.33, +26.67]` vs `G`; single training seed `405106`, reused Stage 5 test envs, unadjusted `p`).
    - R1 error-prefix repeat: `WholePath` `26/33, 20/25, 25/33` → **`CPAT` `0/33, 0/25, 0/33`** (full-path exact repeat `81.8%–96.0% → 0.0%`, error-prefix repeat `90.9%–100% → 0.0%`)!
  - **Heuristic Comparison Baseline (Not a Ceiling)**: Obstacle-blind **Row-First Manhattan** (`36 / 41 / 39`) achieves higher overall success than BOTH neural `Coords+CPAT K=2` (`31 / 39 / 37`) and `Grid+CPAT K=2` (`35 / 37 / 32`), though `Coords+CPAT` still solves `2/24, 1/19, 2/21` environments where Row-First fails — confirming CPAT is a local frozen-model repair accelerator rather than general detour planning.
- **Innovation B — `Grid-Only` 2D ASCII Serialization (Mechanistic Negative Result)**:
  - Trails `Coords-M3` across all 3 splits on `G` (`48.3% vs 58.3%` on `test_id`), `Verify F1`, `Verify Loc`, and `Ctrl S+` (ties `test_id Ctrl E+` K1 at `30/70` and slightly leads K2 at `33/70` vs `32/70`); on fixed Stage 5 collision failures, `Grid-Only` detects **`0/19` (`test_id`)** and **`0/24` (`test_ood`)** — all `43` test collision misses parsed cleanly as `valid=True` (`0` parse errors), vs `Coords S+` R1 `0/19, 1/24`.
  - Although `Grid+CPAT` beats its own `WholePath-Ban` (`dev` `+8/−0, p=0.0078`; `test_id` `+7/−0, p=0.0156`; `test_ood` `+4/−0, p=0.1250`), its `dev` lead over `Coords+CPAT` (`35 vs 31`) **did not replicate** on `test_id` (`37 vs 39`) or `test_ood` (`32 vs 37`).
- **`S+ Soft-Tabu` (Exploratory Weak Signal)**: `+2 / +1 / +1` over `S+` baseline (all CIs touch 0; confounded with 4-action grammar activation), confirming verifier collision blindness remains the binding constraint for executor-free `S+`.

---

## Panel 4: Baselines, 2×2 Factor Decomposition & Ablations (Advanced Content — 10 pts)

1. **Three-Baseline Selection (`M0`, strictly on `dev`)**:
   - **`Flan-T5-small` (77M)**: `Score_dev = 0.3169` (`186.4s`, `1435 MiB`) — **Selected Primary**
   - `BART-base` (139M): `0.3072` (`169.1s`, `2431 MiB`) · `Flan-T5-base` (248M): `0.2857` (`352.0s`, `4533 MiB`)
   - Cross-Arch `M3` (Stage 6.1): All 3 architectures leap dramatically (`BART-base M3` reaches `1.0000` `test_ood` Verify F1; `Flan-T5-base M3` reaches `53.3% G` / `50.0%` Ctrl E+ K2 at 2× time & 3× VRAM); 77M `Flan-T5-small M3` sits on the compute-efficiency knee.
2. **Formal 2×2 Single-Seed Combination Interaction (`M0/M1/M2/M3`, `Flan-T5-small`, `seed=405106`, axes = `ST-CoT Verify + State Repair` × `Multitask`)**:
   - `dev`: `M0=0.3169`, `M1(+ST-CoT+State)=0.3868`, `M2(+MT)=0.3246`, **`M3(Both)=0.6064`** → interaction **`+0.2120`**!
   - `test_id`: interaction **`+0.2468`** · `test_ood`: interaction **`+0.2072`** (single-seed combination effect).
3. **Targeted Ablations**:
   - **Action Numbering (Stage 5 `dev` Verify, two separately trained format-matched single-task Verify checkpoints)**: `1:act` vs plain `act` yields Macro-F1 `0.8842 vs 0.5489` (**`+0.3353`**), Loc Acc **`62.9% vs 22.9%` (`+40.00pp`)**.
   - **Same-Checkpoint 15% Coord-Null (Stage 5 `E+` vs `E+_null`)**: `+1.43pp / +1.43pp / 0.00pp` (isolates the marginal coordinate increment given all remaining feedback fields).
   - **Gate 1 `dev` Feedback Attribution Micro-Probe (`N=70`, K=1)**: `real_state` `35/70` vs `uninformative_state` (retains `invalid` verdict) `31/70` (**`+5.71pp [-1.41, +12.90]`**) vs step-upper-bound-constrained permutation (`step ≤ L+1`, `0` OOR, `51/70` donor `failed_action` mismatches with receptor step) `25/70` (`+14.29pp [+4.41, +23.61]`).
   - **Per-Failure-Type (`test_ood` Verify Loc)**: `out_of_bounds` **`9/9 (100%)`**, `illegal_action` **`9/9 (100%)`**, `goal_not_reached` `5/8 (62.5%)`, **`collision` `0/9 (0%)`** (seed-invariant `0.0% ± 0.0` across 3 seeds on `test_id`!).

---

## Panel 5: Formal Theory & Falsifiable Invariants (Advanced Content — 10 pts)

1. **Theorem 1 — Iterative `K=1 → K=2` Accounting Identity & Executor Zero-Regression**:
   $$\Delta \mathrm{SR} = \mathrm{SR}_{K=2} - \mathrm{SR}_{K=1} = \frac{N_{\text{rescued}} - N_{\text{regressed}}}{N}$$
   Under executor-guided early stopping (`E`/`E+`), any route valid at `K=1` halts immediately, guaranteeing $N_{\text{regressed}} \equiv 0$ and $\Delta \mathrm{SR} \ge 0$. **Empirical Audit**: `0` valid regressions across all 16 Stage 5 sealed-test panels (`8` `E`/`E+` + `8` `S`/`S+`) AND all 42 Stage 6.2 CPAT `E+` panels (enforced via `E+__...` + `ContractError`). *(Subtle boundary: `Feasible` is NOT monotonic when `EOS`-banning forbids terminating on `feasible=True, valid=False` routes — e.g., `test_ood` `54→49` via 7 `out_of_bounds` transitions [6 extending K1 prefix, 1 rewriting an earlier step] vs 2 gained, while Valid strictly rises `35→37`.)*
2. **Theorem 2 — CPAT Counterfactual Prefix-Automaton Guarantee**:
   For accumulated hard-ban set $H = \{(\pi_j, a_j)\}_{j=1}^k$, subword-trie masking over canonical 4-action sequences guarantees that every **completed** decoding avoids all edges currently in $H$, $y \notin \bigcup_{(\pi,a)\in H} \{\pi \cdot a \cdot \Sigma^*\}$ (or flags `cpat_infeasible` if the allowed set becomes empty). **Empirical Observation on This Batch**: across `991` CPAT repair calls (`889` with non-empty hard-ban sets $H$), we observe `0` hard-ban violations, `0` decoder infeasibilities, and `0%` Round-1 repetition without weight updates.
3. **Theorem 3 — Self-Verification Bottleneck Bound (`S+`)**:
   $$\Delta \mathrm{SR}_{S+} \le P(\text{fail}) \cdot \mathrm{Recall}_{\text{ver}}(\text{fail}) \cdot P(\text{fix} \mid \text{self-fb}) - P(\text{valid}) \cdot \mathrm{FPR}_{\text{ver}}(\text{valid}) \cdot P(\text{break})$$
   Because `70%–76%` of Stage 5 `G` failures are collisions where verifier recall is `0%–9%`, the sample-level net-gain upper bound is given directly by the count of initial-failed routes on which `S+` triggers repair: **`6/60` (`dev`), `1/60` (`test_id`), and `3/60` (`test_ood`)** (observed net gain = `0/60` on all 3 splits).

---

## Panel 6: Verified Full-Chain Case Studies (Advanced Content — 10 pts)

*(All 4 poster callouts pulled verbatim from `deliverables/case_library.md` — deterministic lexicographic selection, CPU re-executed)*

1. **Case 1 (`p6v22_test_id_generate_00001`) — Collision Blindness Across BOTH Serializations**:
   - `start=[1,4]`, `goal=[2,1]`, obstacle at `[2,4]`. Candidate `down left left left` hits `[2,4]` at step 1 (BFS reference shortest path `left down left left` shown separately from model rescues).
   - **Coords-M3 S+ R1**: `0:1,4 1:2,4 2:2,3 3:2,2 4:2,1=G || valid` (false-accept & early-stop!).
   - **Grid-Only M3 Cross-Verifier**: `0:1,4 1:2,4 2:2,3 3:2,2 4:2,1=G || valid` (parsed cleanly as `valid=True`, `0` parse errors!).
2. **Case 3 (`p6v22_test_ood_repair_00034`) — Double-Error `K=1` Partial Fix → `K=2` Optimal Rescue**:
   - `start=[5,5]`, `goal=[5,0]`, `L*=5`. Double-error input `right left left left` → step 1 `out_of_bounds` `[5,6]`.
   - **K=1 `E+`**: `left left left left` (fixes error #1, exposes error #2: step 5 `goal_not_reached` `[5,1]`).
   - **K=2 `E+`**: `left left left left left` → **`valid=True, optimal=True`** (`L*=5`).
3. **Case 7 (`p6v22_test_ood_generate_00006`) — CPAT Beats Both Greedy `E+` & WholePath-Ban `E+`**:
   - `start=[4,0]`, `goal=[5,2]`, obstacles at `[0,0], [4,3], [5,0], [5,1]` (`RF-Fail` map!).
   - `G` & `Greedy E+`: `right right right` (crashes `[4,3]` step 3; fixed-point collapse).
   - `WholePath-Ban E+`: `right right right down` (R1) → `right right right down down` (R2) (still crashes `[4,3]` step 3!).
   - **`CPAT E+`**: bans `('right','right') → 'right'` → immediately outputs **`right right down`** (**`valid=True, optimal=True, L*=3`** in R1!).
4. **Case 8 (`p6v22_test_ood_repair_00002`) — 2-Round Cumulative Tabu Escapes Double Obstacle Trap**:
   - `start=[3,2]` flanked by obstacles `[3,1]` (left) & `[3,3]` (right); `goal=[4,5]`. Input `left right right` crashes `[3,1]`.
   - `Greedy E+` (`right right right`) & `WholePath-Ban` (`right right right right`) both crash `[3,3]`.
   - **`CPAT E+`**: R1 bans `() → 'left'`, R2 bans `() → 'right'` → outputs **`down right right right`** (**`valid=True, L*=4`**!).

---

## Poster Footer Strip: Resource Efficiency & Reproducibility

- **Total Accountable Formal GPU Spend (Training Counted Once)**: **`1.5251 GPU-h`** (`5,490.44s`, **`7.63%`** of 20 GPU-h cap; `33,150` train steps, `34,953` infer calls) on `1× RTX 4060 Ti 8GB` (peak VRAM `4,778 / 5,296 MiB`): **`1.4324 GPU-h`** (`29,829` infer calls) across the 5 primary final ledgers (Stage 5 `0.4173h` incl. 4 Option A pilot training segments with 0 wasted gradient steps, Stage 6.1 `0.7267h`, Stage 6.2 Gate 1 `0.1159h`, Gate 2 `0.1725h` 0 retrain) **plus `0.0928 GPU-h`** (`5,124` infer calls) across Stage 5 Phase A/B gate `dev` evaluations (`2,023 + 2,981` calls) and 4 Pilot decode benchmarks (`120` calls).
- **Software Quality & Stage Commits**: `src/p6_core/` 100% pure Python stdlib · `57 passed, 0 skipped` regression tests · Stage 5 `6a5d995`, Stage 6.1 & Gate 1 `d18cdbb`, Gate 2 `8315579` · Primary seed `405106` (sensitivity `405107/405108`).

---

## 3-Minute Oral Presentation Script (Participation — 10 pts)

- **0:00–0:35 (Motivation & Setup)**: Direct zero-shot planning on 77M `Flan-T5-small` gets 0% on PPNL `6×6` grids, and even per-task fine-tuning (`M0`) solves only 3–5% of maps and 5.7% of double-error OOD repairs. We built a strict environment-disjoint benchmark (`4,000/200/200/200`, 100.0% upstream `is_goal` return-code parity across all `6,305` canonical pairs) and selected `Flan-T5-small` (77M) strictly on `dev` ahead of `BART-base` and `Flan-T5-base`.
- **0:35–1:25 (Stage 5 Main Finding — ST-CoT+State × Multitask Interaction)**: Unifying generation, indexed state-tracking CoT verification (guarded by 5 online self-consistency checks inside `forbid_online_executor()`), and state-conditioned repair into a single 77M multitask model (`M3`) leaps `G` from 5% to 58.3% (`test_id`) and double-error OOD repair from 5.7% to 40.0% at `K=2` with 0 regressions. Our formal 2×2 decomposition shows strong single-seed combination super-additivity (`+0.21–0.25`), and action numbering alone adds `+40.00pp` localization accuracy across two separately trained Verify checkpoints.
- **1:25–2:25 (Failure Diagnosis & Post-Diagnostic CPAT vs. Grid-Only)**: Deep error analysis uncovered two bottlenecks: (1) `81.8%–96.0%` full-route (`90.9%–100%` error-prefix) fixed-point repetition in greedy `E+` repair, and (2) `0/9` collision localization even when boundary and illegal-action localization hit 100%. Post-diagnostically (Gate 1 trained `Grid-Only` strictly on `train` and evaluated on `dev`; Gate 2 ran zero retraining on the already-seen Stage 5 test environments, single seed `405106`, unadjusted `p`), our **CPAT** prefix-trie tabu decoder drops error-prefix repeat to **0%**, boosting Controlled Repair K2 by `+17–21pp` over Greedy and `+20pp` over WholePath-Ban on `test_ood`, and E2E K2 by `+11.67pp [+5.00, +20.00]` (`+7/−0`, `p=0.0156`) on `test_ood` (0 violations, 0 regressions). Meanwhile, our **Grid-Only** 2D ASCII serialization gave a crisp negative result (`0/19` and `0/24` collision detection on test splits), showing that under this 77M model and training recipe, ASCII grid serialization does not resolve collision blindness.
- **2:25–3:00 (Honest Limits & Efficiency)**: We explicitly report our heuristic comparison baseline — an obstacle-blind Row-First heuristic still scores `36/41/39` overall vs `Coords+CPAT` `31/39/37` (though `Coords+CPAT` solves `2/24, 1/19, 2/21` maps where Row-First fails) and `Grid+CPAT` `35/37/32`, and `dev`'s `Grid+CPAT` lead did not replicate on test splits. The full accountable formal study ran in **`1.53 GPU-hours`** (`7.6%` of the 20h budget) on a single 8GB RTX 4060 Ti with 57 passing unit tests.
