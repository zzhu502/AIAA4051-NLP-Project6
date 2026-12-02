# Structured State-Tracking and Counterfactual Prefix-Action Tabu Decoding for Small-LM Grid Path Planning

**Course**: AIAA 4051 Natural Language Processing — Project 6 (Grid Path Planning)  
**Hardware & Reproducibility**: `1× NVIDIA GeForce RTX 4060 Ti 8GB` (CC `8.9`, `bf16=True`, instructor-authorized 2026-12-01), Python `3.11.18`, PyTorch `2.15.0+cu132`, Transformers `5.24.1`, Stage Commits: Stage 5 `6a5d995`, Stage 6.1 & Gate 1 `d18cdbb`, Gate 2 `8315579` (primary seed `405106`; sensitivity seeds `405107/405108`; `57 passed, 0 skipped`).

---

## Abstract

We study whether compact encoder-decoder language models (`77M–248M` parameters) can generate, verify, and iteratively repair grid navigation plans on single-goal `6×6` environments derived from the PPNL benchmark under strict environment-level splits (`4,000` training examples; `200` each for `dev`, single-error `test_id`, and double-error `test_ood`; `≤3.0` training epochs). Zero-shot `google/flan-t5-small` (77M) achieves `0.0%` (`0/60`) generation success, and per-task fine-tuning (`M0`, three separate checkpoints) yields only `3.3%–5.0%` direct generation success and `5.7%` double-error OOD controlled repair success. Selecting `Flan-T5-small` strictly on `dev` (`Score_dev = 0.3169`, outperforming `BART-base` `0.3072` and `Flan-T5-base` `0.2857`), we unify direct generation, indexed **State-Tracking Chain-of-Thought (ST-CoT)** verification with five online self-consistency checks, and state-conditioned repair into a single shared 77M multitask model (`M3`) with a deterministic 15% (`210/1,400`) coordinate-null training mask. On sealed one-shot test splits, `M3` improves direct generation from `5.0% → 58.3%` (`test_id`, `+53.33pp`) and `3.3% → 45.0%` (`test_ood`, `+41.67pp`), verification Macro-F1 from `0.6513 → 0.7917` (`test_id`) and `0.6445 → 0.8693` (`test_ood`), and `K=2` double-error controlled repair from `5.7% → 40.0%` with zero valid-route regressions. A formal `2×2` decomposition (toggling ST-CoT Verify + State-Conditioned Repair × Multitask sharing on primary seed `405106`) shows a strong single-seed super-additive combination interaction (`+0.2072` to `+0.2468`), while an action-numbering ablation comparing two separately trained, format-matched single-task Verify checkpoints (`1:act` vs. plain `act`) accounts for `+40.00pp` localization accuracy on `dev`.

Error analysis of the sealed Stage 5 run reveals two structural failure modes: (i) greedy executor-guided repair (`E+`) suffers `81.8%–96.0%` exact-route (`90.9%–100%` error-prefix) fixed-point repetition on failed generations, and (ii) verification attains `100%` localization on `out_of_bounds` and `illegal_action` (`9/9`) yet `0/9` on obstacle `collision`. In an explicitly separated **post-diagnostic exploration** (Gate 1 trains `Grid-Only M3` strictly on `train` and evaluates on `dev`, commit `d18cdbb`; Gate 2 performs **zero retraining** on frozen weights across `dev / test_id / test_ood` using the already-seen Stage 5 test environments, commit `8315579`, single seed `405106`, unadjusted `p`-values), we propose **Counterfactual Prefix-Action Tabu (CPAT)** subword-trie decoding, which converts executor first-error diagnoses into exact prefix-action hard bans. Across 991 CPAT repair calls (889 with non-empty hard-ban sets), we observe `0` hard-ban violations, `0` infeasibilities, and `0.0%` Round-1 exact and error-prefix repetition, boosting `K=2` Controlled Repair over greedy `E+` by `+17.14pp` (`dev`), `+20.00pp` (`test_id`), and `+21.43pp` (`test_ood`, `28/70 → 43/70`), and over whole-path deduplication (`WholePath-Ban`) by `+20.00pp [+11.11, +28.99]` on `test_ood`. On end-to-end `K=2` planning, CPAT lifts frozen `Coords-M3` to `51.7%` (`dev`), `65.0%` (`test_id`), and `61.7%` (`test_ood`, `+16.67pp` over `G`; `+11.67pp [+5.00, +20.00]` vs. `WholePath-Ban`, `+7/−0`, `p=0.0156`), though the obstacle-blind Row-First Manhattan heuristic comparison baseline (`36/60`, `41/60`, `39/60`) achieves higher overall success than both `Coords-M3 + CPAT` (`31`, `39`, `37`) and `Grid-Only M3 + CPAT` (`35`, `37`, `32`) (even though `Coords-M3 + CPAT` still solves `2/24, 1/19, 2/21` environments where Row-First fails). Conversely, replacing obstacle coordinate lists with a 2D ASCII spatial grid (`Grid-Only M3`) yields a decisive negative result (`0/19` and `0/24` collision detection on fixed Stage 5 test failures with `0` parse errors), showing that under this 77M encoder-decoder, frozen training recipe, and 2D ASCII serialization, rewriting obstacle format does not resolve collision blindness. Counting training strictly once across all formal stages, stage-gate `dev` evaluations, and pilot decode benchmarks, the entire accountable formal study consumes **`1.5251 GPU-hours`** (`5,490.44s`, `7.63%` of the 20 GPU-hour allocation cap; `1.4324 GPU-h` across the five primary final ledgers).

---

## 1. Introduction

Language models increasingly serve as symbolic-adjacent planners for embodied and structured tasks, yet open-loop action generation remains brittle: a single off-by-one step causes an obstacle collision, boundary violation, or premature termination. The **Generate–Verify–Repair (GVR)** paradigm seeks to mitigate this brittleness by decoupling plan proposal from explicit error diagnosis and feedback-conditioned revision. However, deploying GVR on compact open-weight models (`<250M` parameters) raises three foundational empirical questions:

1. **Self-Verification vs. Symbolic Execution**: Can a fine-tuned small language model accurately verify its own candidate plans — identifying *whether* a plan fails, *where* the first failure occurs, and *why* — without invoking an online simulator, and how does self-feedback (`S`/`S+`) compare against exact symbolic executor feedback (`E`/`E+`)?
2. **Generalization from Single-Error Training to Multi-Error OOD Plans**: When a model is trained strictly on single-error perturbations (`m=1`), does iterative repair (`K=1 → K=2`) recover double-error out-of-distribution plans (`m=2`) without regressing already-valid solutions?
3. **Why Repair Fails Even Under Perfect Feedback**: When symbolic feedback is exact, why does neural repair still stall, and can training-free decoding constraints or input representation changes break the bottleneck?

To answer these questions rigorously without data leakage or post-hoc test peeking, we enforce a strict three-tier experimental hygiene protocol:
- **Stage 5 Sealed Formal Main Line** (`artifacts/formal/run_formal_v22/`, commit `6a5d995`, primary `seed=405106`): All model selection (`Flan-T5-small` vs. `BART-base` vs. `Flan-T5-base`) is frozen strictly on `dev`, followed by one-shot evaluation on held-out `test_id` and `test_ood`.
- **Stage 6.1 Isolated Tier-2 Appendix** (`artifacts/formal/tier2_stage6/`, commit `d18cdbb`): Controlled `2×2` factor decomposition (`M0/M1/M2/M3`, `seed=405106`), cross-architecture `M3` efficiency frontier (`seed=405106`), and 3-seed robustness (primary `405106` plus sensitivity seeds `405107/405108`).
- **Stage 6.2 Post-Diagnostic Exploration** (`seed=405106`): Explicitly labeled post-diagnostic evaluations designed from Stage 5 failure traces. **Gate 1** (`artifacts/formal/tier2_stage6_innovations/`, commit `d18cdbb`) trained `Grid-Only M3` strictly on `train` (using `dev` only for evaluation and gate check); **Gate 2** (`artifacts/formal/tier2_stage6_innovations_gate2/`, commit `8315579`) performed **zero retraining** (`--require-existing-grid-ckpt`, disk SHA-256 verification before split loading) and evaluated once across `dev / test_id / test_ood` using the already-seen Stage 5 test environments to test Counterfactual Prefix-Action Tabu (`CPAT`) decoding and 2D spatial-grid (`Grid-Only`) serialization.

---

## 2. Related Work and Positioning

Our design connects directly to five established lines of NLP and reasoning research:

1. **PPNL Benchmark for Spatial-Temporal Grid Planning**: Aghzal et al. (2024) introduced PPNL (*"Can Large Language Models be Good Path Planners?"*) as a controlled testbed for spatial-temporal navigation in obstacle grids, demonstrating that even large LLMs struggle with multi-step obstacle avoidance and environment generalization. We adopt PPNL's official single-goal `6×6` environments and verify exact executor parity against `evaluate/executor-point-sg.py` (fixed commit `5fd0376`), extending the benchmark from direct generation to structured verification and single-/double-error repair.
2. **Chain-of-Thought (CoT) and ReAct**: Wei et al. (2022) showed that explicit intermediate reasoning traces improve compositional problem solving, while Yao et al. (2023) interleaved reasoning with external environment feedback in ReAct. Our **Indexed ST-CoT** adapts CoT to deterministic spatial simulation (`t:r,c` state transitions) and enforces five programmatic self-consistency checks before passing self-diagnosed states to repair.
3. **Self-Refine and Reflexion**: Madaan et al. (2023) (Self-Refine) and Shinn et al. (2023) (Reflexion) iteratively critique and revise model outputs using self-generated or environment feedback. Critically, Huang et al. (2024) (*"Large Language Models Cannot Self-Correct Reasoning Yet"*) cautioned that intrinsic self-correction without oracle feedback often fails or degrades performance. Our controlled comparison of `S+` (guarded by `forbid_online_executor()`) against `E+` provides fine-grained, per-failure-type mechanistic evidence explaining *where* intrinsic self-verification succeeds (`out_of_bounds`, `illegal_action`) and *where* it collapses (`collision`).
4. **Verifier-Guided and Neuro-Symbolic Generation**: Combining learned sequence generators with symbolic verifiers or formal decoding constraints (e.g., grammar-constrained decoding, NeuroLogic decoding; Lu et al., 2021; Willard & Louf, 2023) bridges neural fluency and symbolic validity. Our **CPAT** logits processor differs from generic grammar constraints and whole-path deduplication by compiling first-error symbolic diagnoses into dynamic counterfactual prefix-action bans over subword tries.
5. **Encoder-Decoder Models (T5, Flan-T5, BART)**: Raffel et al. (2020), Chung et al. (2024) (Flan-T5; arXiv preprint 2022), and Lewis et al. (2020) (BART) provide strong bidirectional-encoder sequence-to-sequence backbones well suited to structured input-output reasoning under tight memory budgets (`<5 GiB` VRAM in `bf16`). Following official benchmark hygiene, we explicitly record and audit the exact `google/flan-t5-small` and `google/flan-t5-base` checkpoints (never silently conflating them with vanilla T5) via recorded model IDs, manifest hashes, and zero-`<unk>` tokenizer audits.

---

## 3. Methodology and Implementation

### 3.1 Single-Goal Symbolic Executor and Data Synthesis Contract

We implement a zero-dependency pure-Python core (`src/p6_core/`) containing the exact single-goal grid executor (`executor.py`), canonical perturbation engine (`edits.py`), dataset builder (`dataset_builder.py`), ST-CoT parser (`parser.py`), sample-ID-aligned scorer (`scorer.py`), and dual-cost resource ledger (`ledger.py`).

- **Exact Executor Semantics**: Given a `6×6` grid with `start`, `goal`, `obstacles`, and action sequence $a = (a_1, \dots, a_L)$ over canonical tokens `{up, down, left, right}`, the executor simulates step-by-step coordinates and returns the **first failure** in strict priority order: `illegal_action` (e.g., injected `jump` token) → `out_of_bounds` → `collision` → `goal_not_reached` (at step $L+1$ if all $L$ moves remain in-bounds and obstacle-free without ending at `goal`). A plan is **feasible** if it completes all steps without `illegal_action`, `out_of_bounds`, or `collision` (so `goal_not_reached` plans are `feasible=True, valid=False`); **valid** (`Success`) if feasible and ending at `goal`; and **optimal** if valid with $L = L^*$ (BFS shortest length).
- **Upstream Layer 2 Parity**: We audit our executor against PPNL's official `executor-point-sg.py` using SHA-256 verification and AST isolation (`artifacts/formal/data_formal_v22/data_manifest.json`). Across all `6,912` unique `(task, route)` pairs (`7,820` occurrences) in the formal dataset, all **`6,305` canonical 4-action `(task, route)` pairs exhibit `0` upstream `is_goal` return-code mismatches (100.0% parity)**. Among **`607` non-canonical (`jump`-containing) pairs, strict first errors are `603 illegal_action`, `3 out_of_bounds`, and `1 collision`, with `370` differing from upstream `is_goal` return code** (upstream's permissive parser skips unknown tokens, whereas our strict executor `src/p6_core/executor.py` determines exact first-error step and failure reason in priority order; `DESIGN_v2.md:238`).
- **Environment-Disjoint Splits & Controlled Perturbations**: From 817 official single-goal environments, we partition strictly by `env_hash` with **0 overlap** across `train (637) / dev (60) / test_id (60) / test_ood (60)`. Valid examples mix shortest paths and bounded non-optimal round-trips (`+2` steps). Invalid candidates are synthesized from shortest paths via deterministic edits (`substitute`, `delete`, `insert`, `truncate`) replayed in descending anchor order and verified by the executor: single errors (`m=1`) for `train / dev / test_id`, and two independent non-interfering errors (`m=2`) for `test_ood` Verify and Controlled Repair.

### 3.2 Unified Multitask ST-CoT Architecture (`M3`)

All baselines (`M0`) train three task-specific models (`generate`, direct-verdict `verify`, basic-feedback `repair`) for `3.0` epochs (`BS=4, GA=1`). Our primary Stage 5 improvement (`M3`) consolidates all three tasks into **one shared checkpoint** under matched data (`4,000` examples) and compute (`3.0` epochs):

1. **Numbered Action Serialization**: Candidate sequences are formatted as `1:down 2:right ...` to align positional step indices cleanly with encoder self-attention.
2. **Indexed ST-CoT Verification & 5 Online Self-Consistency Gates**: The verifier outputs a step-indexed coordinate trace followed by the structured verdict:
   ```text
   0:0,2 1:-1,2! || invalid | step=1 | reason=out_of_bounds
   ```
   In executor-free `S+` mode (`forbid_online_executor()`), `_run_iterative_repair_chain` (`src/p6_models/pipeline.py:379-397`) enforces a strict three-way decision boundary: if the verdict fails to parse (`parse_ok=False`, `:379`), it keeps the current route and halts (`verify_parse_error`); if the parsed verdict is `valid=True` (`:386`), it early-stops (`predicted_valid_early_stop`); **only when the verdict parses cleanly as `invalid`** does `extract_self_feedback` (`:393-397`) run **five public-input online self-consistency checks** (`src/p6_core/parser.py:369-427` — zero obstacle or executor access: (1) verdict and trace parse cleanly, (2) trace length and consecutive 0-based indices align with `L` or predicted `step`, (3) terminal marker matches predicted verdict/reason, (4) `t=0` matches public `start`, and (5) every coordinate transition is 4-adjacent and matches the corresponding public candidate action), falling back to `state_null` (`last_safe_position=null, attempted_position=null`) for repair if any trace check fails.
3. **State-Conditioned Repair & 15% Deterministic `coord_null` Mask**: Repair prompts include `failed_action`, `last_safe_position`, and `attempted_position`. Exactly `15%` (`210/1,400`, SHA-256 `1949fd58...`) of training repair examples deterministically mask coordinates to `null`, allowing same-checkpoint evaluation of `E+` vs. `E+_null` and calibrating `S+` fallback robustness.

### 3.3 Formal Theoretical Invariants

- **Invariant 1 (`K=1 → K=2` Transition Identity & Executor Zero-Regression)**:
  $$\Delta \mathrm{SR} = \mathrm{SR}_{K=2} - \mathrm{SR}_{K=1} = \frac{N_{\text{rescued}} - N_{\text{regressed}}}{N}$$
  Under executor-guided early stopping (`E`/`E+`), valid Round-1 routes halt immediately, guaranteeing $N_{\text{regressed}} \equiv 0$ and $\Delta \mathrm{SR} \ge 0$. Note that **Feasibility** is *not* protected by validity early-stopping: a `feasible=True, valid=False` (`goal_not_reached`) route continues to Round 2 and may step out-of-bounds.
- **Invariant 2 (CPAT Prefix-Automaton Guarantee)**: Given accumulated diagnostic hard-ban set $H = \{(\pi_j, a_j)\}_{j=1}^k$, subword-trie masking over canonical 4-action sequences guarantees that every **completed** decoding avoids all edges currently in $H$, $y \notin \bigcup_{(\pi,a)\in H} \{\pi \cdot a \cdot \Sigma^*\}$ (or flags `cpat_infeasible=True` if no legal continuation exists). On this batch (`991` CPAT repair calls, `889` with non-empty $H$), we empirically observe `0` hard-ban violations, `0` infeasibilities, and `0%` Round-1 repetition without modifying weights.
- **Invariant 3 (Self-Verification Bottleneck Bound)**: In `S+`, net gain over direct generation is bounded by
  $$\Delta \mathrm{SR}_{S+} \le P(\text{fail}) \cdot \mathrm{Recall}_{\text{ver}}(\text{fail}) \cdot P(\text{fix} \mid \text{self-fb}) - P(\text{valid}) \cdot \mathrm{FPR}_{\text{ver}}(\text{valid}) \cdot P(\text{break}).$$
  Because collision failures dominate Stage 5 `G` errors (`70%–76%`) and verifier collision recall is `0%–9%`, the sample-level net-gain upper bound is given directly by the count of initial-failed routes on which `S+` triggers repair: `6/60` (`dev`), `1/60` (`test_id`), and `3/60` (`test_ood`) — with observed net gain `0/60` (`+0.00pp`) on all three splits.

### 3.4 Post-Diagnostic Innovations (Stage 6.2 — Zero Retraining for CPAT)

Designed strictly *after* inspecting Stage 5 failure traces:
1. **Innovation A — Counterfactual Prefix-Action Tabu (`CPAT`, `src/p6_models/cpat.py`)**: For an executor failure at step $t$ of candidate $(a_1, \dots, a_L)$:
   - If `reason ∈ {collision, out_of_bounds}`, extract `TabuEdge(prefix=(a_1, ..., a_{t-1}), banned_action=a_t)`.
   - If `reason == goal_not_reached`, extract `TabuEdge(prefix=(a_1, ..., a_L), banned_action=EOS)`.
   `CounterfactualTabuLogitsProcessor` builds exact multi-token subword tries (handling shared prefixes cleanly in both SentencePiece and BPE) and sets only the diverging token of banned edges to $-\infty$ while enforcing canonical 4-action grammar. To isolate diagnostic value from mere output deduplication, we evaluate a matched 4-arm `E+` control sharing identical Stage 5 `G` routes: `arm0_greedy_E+`, `arm1_grammar_E+`, `arm2_wholepath_ban_E+` (forbids only exact full-path `EOS`), and `arm3_cpat_E+`, alongside 2 `S+` arms (`arm4_splus_baseline` and `arm5_splus_soft_tabu`, soft penalty $\lambda=4.0$ on gate-passed self-diagnoses with $H = \emptyset$).
2. **Innovation B — `Grid-Only` 2D Spatial-Grid Serialization (`prompt_builder.py`)**: Replaces obstacle coordinate lists (`Obstacles: [r,c], ...`) with an explicit 2D ASCII map (`S`, `G`, `#`, `.` with row/column headers, semantically lossless round-trip verified) and trains a matched 77M `M3` model (`4,000` examples, `3.0` epochs, identical 210-sample mask `1949fd58...`, `0 <unk>`, mean input `261.4` vs. `164.7` tokens).

---

## 4. Experimental Setup

- **Dataset (`formal-v2.2-seed405106`)**: `4,000` train (`1,200 G / 1,400 V [700 valid: 350 optimal, 350 non-optimal; 700 m=1 invalid: 175 per reason] / 1,400 R`), `200` `dev`, `200` `test_id` (`60 G / 70 V / 70 R`, `m=1`), and `200` `test_ood` (`60 G` held-out env control; `70 V` = `35` valid [18 optimal, 17 non-optimal] + `35` `m=2` double-error invalid; `70 R` = all `70` `m=2` double-error invalid). Evaluation Verify splits (`dev / test_id / test_ood`) are balanced `35` valid (`18` optimal, `17` non-optimal) and `35` invalid (`9` collision, `9` out_of_bounds, `9` illegal_action, `8` goal_not_reached). Controlled Repair splits contain `70` invalid candidates (`18 / 18 / 17 / 17` across the four reasons) drawn from `40 / 40 / 42` unique environments (`dev / test_id / test_ood`).
- **Training & Pilot Protocol**: All models use `bf16`, AdamW, **linear LR schedule** with `6%` warmup (`src/p6_models/trainer.py:609`), `BS=4`, `GA=1`, `max_input_tokens=384`, `epochs=3.0`, primary `seed=405106` (sensitivity seeds `405107/405108`). Four 40-step Option A resumable pilots verified exact model checkpoints, input-length handling, memory, and throughput; for `primary_M3` (`google/flan-t5-small`), `Coords` `train/dev` max input length is `244` tokens against the `384`-token cap (`0 <unk>`), training throughput is `9.076 steps/s` (`1,529.51 / 1,744 MiB` peak allocated/reserved VRAM), and 40-step G / V / R decode latencies are `241.43 / 483.25 / 223.35 ms/call` with output-cap hits `10/10, 3/10, 10/10`. All four pilots' `160` training steps (`21.22s`) resumed seamlessly into full training (`0` wasted gradient steps), while their `120` diagnostic decode benchmarks (`14.62s`) are counted in our accountable formal total (§7.1).
- **Primary Model Selection**: Strictly on `dev` using composite score $\mathrm{Score}_{\text{dev}} = \frac{1}{3}(\mathrm{SR}_G + \mathrm{F1}_{\text{ver}} + \mathrm{SR}_{\text{Ctrl } E})$ with smallest-parameter tie-breaking.
- **Statistical Inference**: Paired differences use deterministic `env_hash`-clustered bootstrap (`2,000` resamples, `seed=405106`) for 95% percentile CIs. For sparse E2E discordant counts in Stage 6.2, we additionally report exact discordant counts (`+a/−b`) and exact two-sided binomial sign-test $p$-values.
- **Stage 6.2 Zero-Retrain Pre-Load Gate**: Gate 2 (`--require-existing-grid-ckpt`) verified both disk `final_model` SHA-256 hashes (`Coords-M3=30ad583e...` at `scripts/run_stage6_innovations.py:2166`, `Grid-Only M3=ae2ce839...` at `:2219`), template hashes, and the 210-sample mask (`1949fd58...`) *before* loading any test split, writing to an isolated directory `artifacts/formal/tier2_stage6_innovations_gate2/` without modifying Stage 5, Stage 6.1, or Gate 1 artifacts.

---

## 5. Results

### 5.1 Three-Baseline Model Selection (Stage 5, Strictly on `dev`)

| Model | Params | LR | Train Wall (s) | Peak VRAM Alloc/Res (MiB) | `dev` G SR | `dev` Ver F1 | `dev` Ctrl E | **`Score_dev`** | `test_id` G SR | `test_id` Ver F1 | `test_id` Ctrl E | Selected |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `google/flan-t5-small` | 77.0M | `1e-3` | 186.4 | 1435 / 1654 | 3.33% | 0.6317 | 28.57% | **0.3169** | 5.00% | 0.6513 | 22.86% | **Primary** |
| `facebook/bart-base` | 139.4M | `8e-5` | 169.1 | 2431 / 2706 | 1.67% | 0.5906 | 31.43% | 0.3072 | 0.00% | 0.5691 | 20.00% | — |
| `google/flan-t5-base` | 247.6M | `5e-4` | 352.0 | 4533 / 4896 | 1.67% | 0.5691 | 27.14% | 0.2857 | 0.00% | 0.5691 | 21.43% | — |

`Flan-T5-small` (77M) achieved the highest `Score_dev` (`0.3169`) at half the training wall-time and one-third the peak VRAM of `Flan-T5-base` (248M), and was frozen as the primary model before opening `test_id`/`test_ood`.

### 5.2 Stage 5 Sealed Main Results (`Flan-T5-small`, 77M)

| Split | System | `G` Succ/Feas/Opt (N=60) | Verify Macro-F1 (Strict) | Verify Loc (N=35) | Ctrl `S/S+` K1 (Succ/Feas/Opt, N=70) | Ctrl `E/E+` K1 (Succ/Feas/Opt, N=70) | Ctrl `E/E+` K2 (Succ/Feas/Opt, N=70) | E2E `S/S+` K1 (N=60) | E2E `E/E+` K1 (N=60) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev` | `Zero-shot G` | 0/0/0 (0.0%) | — | — | — | — | — | — | — |
| `dev` | `M0` | 2/10/2 (3.3%) | 0.6317 (N/A) | 10/35 (28.6%) | 11/31/11 (15.7%) | 20/46/20 (28.6%) | 20/47/20 (28.6%) | 2/60 (3.3%) | 2/60 (3.3%) |
| `dev` | **`M3`** | **27/34/27 (45.0%)** | **0.8693** (0.8604) | **21/35 (60.0%)** | **28/47/28 (40.0%)** | **35/46/35 (50.0%)** | **37/48/37 (52.9%)** | **27/60 (45.0%)** | **27/60 (45.0%)** |
| `test_id` (`m=1`) | `Zero-shot G` | 0/0/0 (0.0%) | — | — | — | — | — | — | — |
| `test_id` (`m=1`) | `M0` | 3/15/3 (5.0%) | 0.6513 (N/A) | 12/35 (34.3%) | 9/33/9 (12.9%) | 16/46/16 (22.9%) | 16/45/16 (22.9%) | 3/60 (5.0%) | 3/60 (5.0%) |
| `test_id` (`m=1`) | **`M3`** | **35/40/35 (58.3%)** | **0.7917** (0.7814) | **20/35 (57.1%)** | **20/38/20 (28.6%)** | **30/42/30 (42.9%)** | **32/42/32 (45.7%)** | **35/60 (58.3%)** | **35/60 (58.3%)** |
| `test_ood` (`m=2`*) | `Zero-shot G` | 0/0/0 (0.0%) | — | — | — | — | — | — | — |
| `test_ood` (`m=2`*) | `M0` | 2/13/2 (3.3%) | 0.6445 (N/A) | 9/35 (25.7%) | 3/31/3 (4.3%) | 4/37/4 (5.7%) | 4/38/4 (5.7%) | 2/60 (3.3%) | 2/60 (3.3%) |
| `test_ood` (`m=2`*) | **`M3`** | **27/34/27 (45.0%)** | **0.8693** (0.8356) | **23/35 (65.7%)** | **12/38/12 (17.1%)** | **19/40/19 (27.1%)** | **28/42/28 (40.0%)** | **27/60 (45.0%)** | **30/60 (50.0%)** |

* \*On `test_ood`, Verify has `35` valid (`18` optimal, `17` non-optimal) + `35` double-error `m=2` invalid; Controlled Repair has all `70` `m=2` invalid; `G`/E2E is a `60`-env held-out control. All Stage 5 valid outputs achieved `Opt-Given-Success = 100.0%` (`n_optimal == n_success`).*

Key Stage 5 takeaways:
- **Massive `M0 → M3` gains with 95% CIs far excluding 0**: `test_id` `G` `+53.33pp [+40.00, +66.67]`, Verify F1 `+0.1404 [+0.0326, +0.2688]`, Ctrl `E+` K1 `+20.00pp [+6.25, +35.48]`; `test_ood` `G` `+41.67pp [+28.33, +53.33]`, Verify F1 `+0.2248 [+0.1371, +0.3294]`, Loc `+40.00pp [+25.81, +55.56]`, Ctrl `E+` K1 `+21.43pp [+9.72, +32.88]`.
- **Iterative Double-Error Recovery (`K=1 → K=2`)**: On double-error `test_ood` Controlled Repair, `M3 E+` jumps from `19/70 (27.1%)` to `28/70 (40.0%)` (`+9` rescued, **`0` regressed**; `M3 S+` improves `12/70 → 16/70`, `+4` rescued, `0` regressed). Across all 16 Stage 5 sealed-test iterative panels (`8` `E`/`E+` + `8` `S`/`S+`), the transition identity holds identically with `0` valid regressions.
- **Why E2E `E+` Stalled Over `G` in Stage 5**: Despite strong Controlled Repair gains, Stage 5 E2E `E+` added `+0.00pp` over `G` on `dev` and `test_id`, and only `+5.00pp [+0.00, +11.67]` on `test_ood` (`27→30/60`), while `S+` added `+0.00pp` on all three splits.

### 5.3 Per-Failure-Type Breakdown (`test_id` & `test_ood`, Official Requirement)

| Split | Failure Type | Verify `M0` Det/Loc | Verify `M3` Det/Loc | Ctrl `M0 S` K1 | Ctrl `M0 E` K1 | Ctrl `M3 S+` K1 | Ctrl `M3 E+` K1 | Ctrl `M3 E+` K2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_id` | `collision` | 2/9 / 1/9 | **1/9 / 0/9** | 0/18 (0.0%) | 3/18 (16.7%) | 0/18 (0.0%) | 4/18 (22.2%) | 4/18 (22.2%) |
| `test_id` | `out_of_bounds` | 0/9 / 0/9 | **9/9 / 9/9** | 0/18 (0.0%) | 2/18 (11.1%) | 8/18 (44.4%) | 9/18 (50.0%) | 9/18 (50.0%) |
| `test_id` | `illegal_action` | 9/9 / 9/9 | **9/9 / 9/9** | 9/17 (52.9%) | 9/17 (52.9%) | 8/17 (47.1%) | 8/17 (47.1%) | 9/17 (52.9%) |
| `test_id` | `goal_not_reached` | 2/8 / 2/8 | **2/8 / 2/8** | 0/17 (0.0%) | 2/17 (11.8%) | 4/17 (23.5%) | 9/17 (52.9%) | 10/17 (58.8%) |
| `test_ood` | `collision` | 1/9 / 0/9 | **3/9 / 0/9** | 0/18 (0.0%) | 0/18 (0.0%) | 1/18 (5.6%) | 3/18 (16.7%) | 3/18 (16.7%) |
| `test_ood` | `out_of_bounds` | 1/9 / 0/9 | **9/9 / 9/9** | 0/18 (0.0%) | 0/18 (0.0%) | 2/18 (11.1%) | 2/18 (11.1%) | 4/18 (22.2%) |
| `test_ood` | `illegal_action` | 9/9 / 7/9 | **9/9 / 9/9** | 3/17 (17.6%) | 3/17 (17.6%) | 6/17 (35.3%) | 6/17 (35.3%) | 12/17 (70.6%) |
| `test_ood` | `goal_not_reached` | 2/8 / 2/8 | **5/8 / 5/8** | 0/17 (0.0%) | 1/17 (5.9%) | 3/17 (17.6%) | 8/17 (47.1%) | 9/17 (52.9%) |

This stratification exposes a sharp asymmetry: `M3` ST-CoT masters **arithmetic/lexical** failures (`100%` localization on `out_of_bounds` and `illegal_action` on both `test_id` and `test_ood`, with `0/35` valid false-rejections), achieves moderate tracking on `goal_not_reached` (`2/8` ID, `5/8` OOD), and suffers near-total **obstacle collision blindness** (`0/9` localization on both `test_id` and `test_ood`; `0.0% ± 0.0` across all 3 seeds on `test_id`).

### 5.4 Stage 6.1 Tier-2 Systematic Extensions (`2×2` Super-Additivity, Cross-Architecture & Multi-Seed)

- **Formal `2×2` Factor Decomposition (`Flan-T5-small`, single `seed=405106`, axes = `ST-CoT Verify + State-Conditioned Repair` × `Multitask Sharing`)**:
  - `M0` (No ST-CoT+State / Per-Task): `dev=0.3169`, `test_id=0.3099`, `test_ood=0.2450` (`G=3.3%/5.0%/3.3%`).
  - `M1` (+ST-CoT+State / Per-Task): `dev=0.3868`, `test_id=0.3799`, `test_ood=0.3294` (`Verify F1` jumps to `0.8842/0.7754/0.8693`, yet `G` remains `3.3%/5.0%/3.3%`!).
  - `M2` (No ST-CoT+State / Multitask): `dev=0.3246`, `test_id=0.2844`, `test_ood=0.2385` (`G` drops to `1.7%/0.0%/0.0%`!).
  - `M3` (+ST-CoT+State + Multitask): `dev=0.6064`, `test_id=0.6012`, `test_ood=0.5302` (`G=45.0%/58.3%/45.0%`).
  - **Single-seed combination interaction** $\Delta(M_3-M_0) - [\Delta(M_1-M_0) + \Delta(M_2-M_0)]$ is **`+0.2120` (`dev`), `+0.2468` (`test_id`), and `+0.2072` (`test_ood`)** — a strongly super-additive single-seed joint effect across all three splits.
- **Cross-Architecture `M0 → M3` Frontier**: Every architecture leaps dramatically under `M3`: `BART-base` (139M) rises from `Score_dev 0.3072 → 0.6547` (reaching `1.0000` `test_ood` Verify F1, `71.4%` Loc), and `Flan-T5-base` (248M) rises from `0.2857 → 0.6924` (`60.0%` `test_id` G, `50.0%` `test_ood` Ctrl `E+` K2, at `2×` training time and `3×` VRAM).
- **3-Seed Sensitivity (`Flan-T5-small M3`, `seeds=405106/405107/405108`)**: Qualitative conclusions replicate cleanly while revealing honest variance on `test_id G` (`54.44% ± 9.77pp`, range `43.3%–61.7%`) and `test_ood Ctrl E+ K2` (`34.29% ± 7.56pp`, range `25.7%–40.0%`). Verify F1 is tight (`0.8004 ± 0.0081` ID, `0.8836 ± 0.0534` OOD), and collision localization is `0.0% ± 0.0` across all seeds on `test_id`.

### 5.5 Stage 6.2 Post-Diagnostic Exploration (Gate 1 Trained `Grid-Only`; Gate 2 Zero Retraining on Already-Seen Test Envs)

#### Innovation A — Frozen Stage 5 `Coords-M3 + CPAT` (4 `E+` Arms + 2 `S+` Arms)

| Split | Arm | E2E `K=1` Succ / Feas (N=60) | E2E `K=2` Succ / Feas (N=60) | `Δ vs G` (`K=2`, 95% CI) | `R1` Exact / Err-Prefix Rep | Ctrl Repair `K=1 → K=2` Succ/Feas (N=70) | K≤2 Actual / Standalone Wall (s) |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: |
| `dev` | `G` (shared) | 27 / 34 (45.0%) | — | `0.00pp` | — | — | 0.00 / 2.89 |
| `dev` | `arm0_greedy_E+` | 27 / 33 (45.0%) | 27 / 33 (45.0%) | +0.00pp [+0.00, +0.00] | 31/33 (93.9%) / 32/33 | 35/46 → 37/48 | 4.27 / 7.16 |
| `dev` | `arm2_wholepath_ban_E+` | 27 / 29 (45.0%) | 27 / 27 (45.0%) | +0.00pp [+0.00, +0.00] | 0/33 (0.0%) / 26/33 | 35/44 → 37/41 | 4.25 / 7.14 |
| `dev` | **`arm3_cpat_E+`** | **29 / 46 (48.3%)** | **31 / 45 (51.7%)** | **+6.67pp [+1.67, +13.33]** | **0/33 (0.0%) / 0/33** | **42/54 → 49/57** | **3.68 / 6.57** |
| `dev` | `arm5_splus_soft_tabu` | 29 / 36 (48.3%) | 29 / 36 (48.3%) | +3.33pp [+0.00, +8.33] | 27/33 (81.8%) / 29/33 | — | 14.96 / 17.85 |
| `test_id` | `G` (shared) | 35 / 40 (58.3%) | — | `0.00pp` | — | — | 0.00 / 2.77 |
| `test_id` | `arm0_greedy_E+` | 35 / 40 (58.3%) | 35 / 40 (58.3%) | +0.00pp [+0.00, +0.00] | 24/25 (96.0%) / 25/25 | 30/42 → 32/42 | 2.43 / 5.19 |
| `test_id` | `arm2_wholepath_ban_E+` | 35 / 37 (58.3%) | 35 / 35 (58.3%) | +0.00pp [+0.00, +0.00] | 0/25 (0.0%) / 20/25 | 30/40 → 32/34 | 3.09 / 5.86 |
| `test_id` | **`arm3_cpat_E+`** | **37 / 52 (61.7%)** | **39 / 50 (65.0%)** | **+6.67pp [+1.67, +13.33]** | **0/25 (0.0%) / 0/25** | **39/53 → 46/56** | **2.68 / 5.45** |
| `test_id` | `arm5_splus_soft_tabu` | 36 / 41 (60.0%) | 36 / 41 (60.0%) | +1.67pp [+0.00, +5.00] | 24/25 (96.0%) / 24/25 | — | 12.81 / 15.58 |
| `test_ood` | `G` (shared) | 27 / 34 (45.0%) | — | `0.00pp` | — | — | 0.00 / 3.00 |
| `test_ood` | `arm0_greedy_E+` | 30 / 35 (50.0%) | 30 / 35 (50.0%) | +5.00pp [+0.00, +11.67] | 27/33 (81.8%) / 30/33 | 19/40 → 28/42 | 3.32 / 6.32 |
| `test_ood` | `arm2_wholepath_ban_E+` | 30 / 32 (50.0%) | 30 / 30 (50.0%) | +5.00pp [+0.00, +11.67] | 0/33 (0.0%) / 25/33 | 20/39 → 29/36 | 4.08 / 7.08 |
| `test_ood` | **`arm3_cpat_E+`** | **35 / 54 (58.3%)** | **37 / 49 (61.7%)** | **+16.67pp [+8.33, +26.67]** | **0/33 (0.0%) / 0/33** | **25/51 → 43/59** | **3.50 / 6.50** |
| `test_ood` | `arm5_splus_soft_tabu` | 28 / 36 (46.7%) | 28 / 36 (46.7%) | +1.67pp [+0.00, +5.00] | 30/33 (90.9%) / 31/33 | — | 14.55 / 17.55 |

*(Full 7-row continuous tables including `arm1_grammar_E+` — identical to `arm0_greedy_E+` — and `arm4_splus_baseline` appear in `deliverables/final_tables.md` Table 6A.)*

- **Diagnostic Value Beyond Whole-Path Deduplication**: Both `WholePath-Ban` and `CPAT` eliminate exact-route repetition (`0.0%`), yet `WholePath-Ban` still repeats the failing prefix on `26/33` (`dev`), `20/25` (`test_id`), and `25/33` (`test_ood`) routes — solving `30/60` on `test_ood` (`+3` over `G`, tied with Greedy `E+`, i.e., `0` extra E2E rescues over greedy `E+`). `CPAT` eliminates error-prefix repetition (`0/33, 0/25, 0/33`), achieving its strongest gains on **Controlled Repair K=2**: `+17.14pp [+8.96, +26.76]` (`dev`), `+20.00pp [+10.77, +29.17]` (`test_id`), and `+21.43pp [+12.86, +30.00]` (`test_ood`, `28/70 → 43/70`; `+20.00pp [+11.11, +28.99]` vs. `WholePath-Ban` `29/70 → 43/70`). On E2E K=2, paired `Coords-M3 CPAT − WholePath-Ban` differences are strictly one-sided: **`dev` `+6.67pp [+1.67, +13.33]` (`+4/−0`, exact sign `p=0.1250`), `test_id` `+6.67pp [+1.67, +13.33]` (`+4/−0`, `p=0.1250`), and `test_ood` `+11.67pp [+5.00, +20.00]` (`+7/−0`, `p=0.0156`)** (single training seed `405106`, reused Stage 5 test environments, unadjusted multiple-comparison `p`-values).
- **Mandatory Statistical & Scope Limits**:
  1. **Heuristic Comparison Baseline (Not a Ceiling)**: An obstacle-blind Row-First Manhattan heuristic solves `36/60` (`dev`), `41/60` (`test_id`), and `39/60` (`test_ood`) — higher overall than BOTH neural `Coords-M3 + CPAT K=2` (`31`, `39`, `37`) AND `Grid-Only M3 + CPAT K=2` (`35`, `37`, `32`), though `Coords-M3 + CPAT` still solves `2/24`, `1/19`, and `2/21` environments where Row-First fails (so Row-First is a heuristic comparison baseline rather than a success-rate ceiling). CPAT is therefore a **local frozen-model repair improvement**, not general detour planning.
  2. **K1→K2 Feasibility Dip (`54→49/60` on `test_ood`)**: While Valid strictly rises (`35→37`, `0` valid regressions), `7` `feasible=True, valid=False` (`goal_not_reached`) K=1 routes fail with `out_of_bounds` in K=2 (`6` where the model extends its K=1 prefix after `EOS`-ban and `1` rewriting an earlier step, `p6v22_test_ood_generate_00050`), offset by `2` infeasible routes becoming feasible (`True→True=47`, `True→False=7`, `False→True=2`, `False→False=4`, net `-5`).
  3. **`S+ Soft-Tabu` Exploratory Weak Signal**: Gains over `S+` baseline are small (`+2/+1/+1` on Coords; `+1/+2/+0` on Grid, all CIs spanning 0) and confounded with 4-action grammar activation (no grammar-only `S+` arm).

#### Innovation B — `Grid-Only` 2D Serialization (Mechanistic Negative Result) & Combination

`Grid-Only M3` (matched `4,000` train / `3.0` epochs / identical 210-mask) trails `Coords-M3` across all three splits on `G` (`43.3% vs 45.0%` `dev`, `48.3% vs 58.3%` `test_id`, `41.7% vs 45.0%` `test_ood`), Verify F1 (`0.8389 / 0.7636 / 0.7967` vs. `0.8693 / 0.7917 / 0.8693`), Verify Loc (`20/35, 18/35, 19/35` vs. `21/35, 20/35, 23/35`, with `0/9` collision localization across all three Verify splits), and `Ctrl S+` (`23/70, 18/70, 7/70` vs. `28/70, 20/70, 12/70` at K1), while on `test_id Ctrl E+` it ties at K1 (`30/70` vs. `30/70`) and slightly leads at K2 (`33/70` vs. `32/70`; still trailing on `dev` `32/34` vs. `35/37` and `test_ood` `16/19` vs. `19/28`). Crucially, on the **exact same Stage 5 `G` collision failures** (`23 / 19 / 24`), `Coords-M3 S+` R1 detects `2/23, 0/19, 1/24` and `Grid-Only` detects **`2/23, 0/19, 0/24`** with **`0` parse errors** — meaning all `43` test-split collision misses parsed cleanly as `valid=True` (`0` parse errors). Finally, although `Grid-Only M3 + CPAT` beats its own `WholePath-Ban` arm on E2E K2 (`dev`: `+8/−0, p=0.0078`; `test_id`: `+7/−0, p=0.0156`; `test_ood`: `+4/−0, p=0.1250`) and led `Coords-M3 + CPAT` on `dev` (`35/60` vs. `31/60`, `+6.67pp [-6.67, +18.33]`), **that combination lead did not replicate on held-out test splits** (`test_id`: `37` vs. `39`, `-3.33pp [-13.33, +5.00]`; `test_ood`: `32` vs. `37`, `-8.33pp [-18.33, +1.67]`).

---

## 6. Ablation Studies and Error Analysis

### 6.1 Focused Ablations

1. **Candidate Action Numbering (Stage 5, `dev` Verify, N=70, Tier-1 #3)**: Comparing two separately trained, format-matched single-task Verify checkpoints (`pt_verify_stcot_indexed` vs. `pt_verify_stcot_indexed_plain`), numbered actions (`1:down 2:right`) vs. unnumbered (`down right`) yield Macro-F1 `0.8842 vs. 0.5489` (`+0.3353 [+0.2370, +0.4507]`), Localization Accuracy `22/35 (62.9%) vs. 8/35 (22.9%)` (`+40.00pp [+25.71, +57.14]`), and False-Accept drop `22/35 → 8/35` at a cost of only `+11.0` input tokens (`208.56 − 197.54`, exact `+11.01`).
2. **Same-Checkpoint 15% `coord_null` Main Ablation (Stage 5, `E+` vs. `E+_null`, K=1)**: Masking coordinates at test time identifies the marginal effect of explicit coordinates given all remaining feedback fields (`step`, `reason`, `failed_action`, candidate, grid), showing near-null incremental impact (`dev`: `35/70` vs. `34/70`, `+1.43pp [+0.00, +4.76]`; `test_id`: `30/70` vs. `29/70`, `+1.43pp [+0.00, +4.92]`; `test_ood`: `19/70` vs. `19/70`, `+0.00pp [-4.05, +4.17]`).
3. **Feedback Attribution Micro-Probe (Stage 6.2 Gate 1, `dev`, N=70, K=1)**: Comparing `real_state` (`35/70`, Feas `46`) vs. `uninformative_state` (`31/70`, Feas `43`, which still provides the `invalid` verdict) vs. a **step-upper-bound-constrained permutation** (`25/70`, Feas `39`, `step <= L+1`, `0` OOR, with `51/70` donor `failed_action` fields disagreeing with the receptor action at `step`): `Real − Uninformative = +5.71pp [-1.41, +12.90]` (CI spans 0), `Real − Step-Bound Shuffled = +14.29pp [+4.41, +23.61]`, and `Uninformative − Step-Bound Shuffled = +8.57pp [+1.47, +15.49]`.

### 6.2 Representative Full-Chain Failure & Rescue Case Studies

All cases below are deterministically selected (lexicographically first matching `sample_id`) and CPU re-executed in `deliverables/case_library.md`, covering all five official Project 6 failure archetypes plus flagship CPAT contrasts:

- **Case 1 — Collision False-Accept Across Both Serializations (`p6v22_test_id_generate_00001`)**: `start=[1,4]`, `goal=[2,1]`, obstacle at `[2,4]`. Candidate `down left left left` collides at step 1 (`[2,4]`). Both `Coords-M3 S+` R1 and `Grid-Only M3` cross-verifier emit the exact trace `0:1,4 1:2,4 2:2,3 3:2,2 4:2,1=G || valid`, early-stopping `S+` with zero repair triggered (BFS reference shortest path is `left down left left`, not generated by the model).
- **Case 2 — Wrong Failure Step & Reason Localization (`p6v22_test_ood_repair_00001`)**: `start=[3,3]`, `goal=[0,4]`, obstacle at `[2,3]`, double-error candidate `down up up left` (gold failure: step 3 `collision` at `[2,3]`). ST-CoT misses the obstacle at step 3 and blames `step=5 | reason=goal_not_reached`, misguiding repair into R1 `up×4, right` and K=2 `up×3, right` (both colliding with `[2,3]` at step 1).
- **Case 3 — Double-Error Partial Fix at `K=1` → Full Rescue at `K=2` (`p6v22_test_ood_repair_00034`)**: `start=[5,5]`, `goal=[5,0]`, `L*=5`. Double-error input `right left left left` fails at step 1 (`out_of_bounds` `[5,6]`). Round 1 `E+` repairs error #1 (`left left left left`), exposing error #2 (`step=5 goal_not_reached` at `[5,1]`); Round 2 finishes the optimal path `left left left left left` (`valid=True, len=5=L*`).
- **Case 4 & Case 5 — Repair Introducing a New Failure (`p6v22_test_ood_generate_00009` & `p6v22_test_ood_repair_00020`)**: In Case 4 (`test_ood` CPAT E2E), K=1 `down×4 right×4` is `feasible=True, valid=False` (`goal_not_reached` at `[5,4]`); banning `EOS` at that prefix in K=2 forbids terminating there, and the model chooses step-9 `down` (`out_of_bounds` `[6,4]`), illustrating the `54→49` Feasibility drop. In Case 5 (Stage 5 Ctrl `E+`), fixing step-1 `out_of_bounds` produces a step-7 obstacle `collision` at `[3,5]`.
- **Case 6 — Valid & Feasible but Non-Optimal Path (`p6v22_dev_repair_00060`)**: `start=[1,4]`, `goal=[5,4]`, `L*=4`. Input `left down down down down` stops at `[5,3]`. Greedy `E+` repeats verbatim; CPAT bans `EOS` (R1) and `out_of_bounds` `down` (R2), finding valid 6-step path `left down down down down right` (`overhead=+2`).
- **Case 7 — Flagship CPAT E2E Rescue vs. Greedy & WholePath-Ban (`p6v22_test_ood_generate_00006`)**: `start=[4,0]`, `goal=[5,2]`, obstacles `[0,0], [4,3], [5,0], [5,1]` (`RF-Fail` map). `G` and `Greedy E+` output `right right right` (crashes `[4,3]` step 3). `WholePath-Ban E+` appends `down` (`right right right down` → `right right right down down`), still crashing at `[4,3]` step 3. `CPAT E+` bans `prefix=('right','right'), action='right'` and immediately outputs optimal **`right right down`** (`L*=3`) in Round 1!
- **Case 8 — Flagship 2-Round Cumulative CPAT Rescue (`p6v22_test_ood_repair_00002`)**: `start=[3,2]` flanked by obstacles `[3,1]` and `[3,3]`, `goal=[4,5]`. Input `left right right` crashes `[3,1]`. Both `Greedy E+` and `WholePath-Ban` crash `[3,3]`. CPAT bans `()→'left'` (R1) and `()→'right'` (R2), escaping downward via optimal **`down right right right`** (`L*=4`).

---

## 7. Computational Efficiency and Quality–Cost Analysis

### 7.1 Complete Resource Measurements (`1× RTX 4060 Ti 8GB`, Separate CPU vs. GPU)

| Stage / Ledger | Actual GPU Train Steps | Actual GPU Infer Calls | Standalone GPU Train Steps / Infer Calls | Actual GPU In / Out Toks | Actual GPU Wall (s) / GPU-h | Standalone Wall (s) / GPU-h | Peak VRAM Act / Std (MiB) | CPU Exec Online / Offline |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `data_build` (CPU only) | 0 | 0 | 0 / 0 | 0 / 0 | 0.00s (CPU 3.52s) | 0.00s | — / — | 0 / 6,912 |
| `stage5_main` (`run_formal_v22/cost_ledger.jsonl`) | 14,100 | 6,534 | 14,100 / 7,734 | 9,762,243 / 812,038 | 1502.40s / 0.4173 | 1569.77s / 0.4360 | 4533/4896 / 4533/4896 | 2,732 / 7,311 |
| `stage61_appendix` (`tier2_stage6`) | 16,050 | 14,403 | 16,050 / 16,803 | 12,676,577 / 1,118,729 | 2615.99s / 0.7267 | 2744.46s / 0.7623 | 4778/5296 / 4778/5296 | 6,155 / 15,423 |
| `stage62_gate1_dev` (`dev` + Grid Train on `train`) | 3,000 | 2,432 | 3,000 / 2,552 | 3,705,999 / 225,065 | 417.23s / 0.1159 | 423.24s / 0.1176 | 1753/2338 / 1753/2338 | 2,172 / 2,345 |
| `stage62_gate2_all` (3 Splits, 0 Retrain) | 0 | 6,460 | 3,000 / 8,980 | 1,549,328 / 79,681 | 620.88s / 0.1725 | 931.79s / 0.2588 | unmeasured / 1753/2338 | 5,704 / 6,760 |
| **SUBTOTAL (Selected Final Ledgers)** | **33,150** | **29,829** | — | — | **5156.51s / 1.4324 GPU-h** (`7.16%` of 20h cap) | — | **4778 / 5296** | **16,763 / 38,751** |
| `stage5_phase_a_dev_infer` (Gate A `dev` infer; train once in `stage5_main`) | 0 | 2,023 | 0 / 2,383 | 290,983 / 11,589 | 97.40s / 0.0271 | 119.95s / 0.0333 | — / — | 986 / 2,175 |
| `stage5_phase_b_dev_infer` (Gate B `dev` infer; train once in `stage5_main`) | 0 | 2,981 | 0 / 3,461 | 455,645 / 28,583 | 221.91s / 0.0616 | 249.08s / 0.0692 | — / — | 1,359 / 3,101 |
| `stage5_pilots_decode` (4 Pilots `4×30`; 160 train steps in `stage5_main`) | 0 | 120 | — | — / 2,088 | 14.62s / 0.0041 | — | 1474/1478 / 1474/1478 | 0 / 0 |
| **TOTAL (All Accountable Formal GPU)** | **33,150** | **34,953** | — | — | **5490.44s / 1.5251 GPU-h** (`7.63%` of 20h cap) | — | **4778 / 5296** | **19,108 / 44,027** |

- **Accounting Precision**: While the five selected primary ledgers sum to `33,150` training steps, `29,829` inference calls, and `5,156.51s` (`1.4324 GPU-h`, `7.16%`), manual Stage 5 stage-gate execution (`--stop-after phase_a / phase_b / all`) reused trained weights (counting each checkpoint's training steps strictly once) yet re-ran actual GPU `dev` inference in Phase A (`2,023` calls, `97.40s`) and Phase B (`2,981` calls, `221.91s`), and the four Option A pilots executed `120` diagnostic `decode_pilot` calls (`14.62s`, while their `160` pilot training steps / `21.22s` resumed seamlessly into `stage5_main` with zero wasted gradient updates). Including all accountable formal GPU activity yields **`33,150` training steps, `34,953` inference calls, `5,490.44s`, and `1.5251 GPU-h` (`7.63%` of the 20h cap)**. Gate 2 Standalone separates `3,000` replayed Gate 1 Grid-Only training steps (`cache_hit=True`, `+0.338 ms` 3-decimal manifest rounding delta) from `8,980` inference calls (`6,460` actual + `2,520` shared-`G` cache hits). Gate 2's full ledger records `5,704` online and `6,760` logged offline executor calls (`4,480 eval_final + 900 eval_r1 + 990 eval_in [630 ctrl at pipeline.py:597 + 360 E2E at pipeline.py:801] + 210 eval [regen] + 180 eval_g`; CPU `wall_ms=0.0` indicates unmeasured latency, and post-hoc scoring/bootstrap CPU calls are unbilled). `forbid_online_executor()` explicitly wraps standalone `verify` (`src/p6_models/pipeline.py:248`), all `S`/`S+` verification & self-feedback/repair branches (`pipeline.py:345,431`, `run_stage6_innovations.py:537,637,650`), and `cross_verifier` (`run_stage6_innovations.py:1492`); only standard `G` generation (`pipeline.py:668`) is not wrapped in that context manager (`HFModelRunner` has zero executor imports and all `G`/`verify`/`S`/`S+`/`cross_verifier` branch records empirically log `executor_calls_online == 0`).

### 7.2 Efficiency Choices and Quality–Cost Pareto Frontier

1. **Single Shared 77M Multitask Model (`M3`) vs. 3 Per-Task Models (`M0`) & 248M Scaling**: Consolidating three checkpoints into one 77M `Flan-T5-small M3` cuts storage `3×` and matches `M0`'s training time (`181.4s` vs. `186.4s`, `1,595 MiB` allocated VRAM) while jumping `Score_dev` from `0.3169 → 0.6064`. Scaling `3.2×` to 248M `Flan-T5-base M3` doubles wall-time (`363.5s`) and triples VRAM (`4,778 MiB`) for modest incremental test gains (`+1.7pp` `test_id G`, `+8.3pp` `test_ood G`).
2. **Inference-Time CPAT vs. Representation Retraining (`Grid-Only`)**: On `test_ood` E2E, frozen `Coords-M3 + CPAT` delivers **`+16.67pp` over `G`** (`45.0% → 61.7%`) for only **`3.50s` (`0.0010 GPU-h`, `412` output tokens)** of incremental inference with zero retraining (Gate 2 per-call inference VRAM delta was not logged); Round 2 alone adds `+2` rescues for `25` calls / `195` output tokens / `1.637s`. By contrast, `Grid-Only M3` spends `188.8s` retraining and `+59%` longer input tokens (`261` vs. `165`) while trailing `Coords-M3` across all three splits on `G`, `Verify F1/Loc`, and `Ctrl S+` (tying `test_id Ctrl E+` K1 at `30/70` and slightly edging K2 at `33/70` vs. `32/70`).
3. **Executor-Guided (`E+`) vs. Self-Verification (`S+`) Token Cost**: Because ST-CoT self-verification generates **`28.67–31.83` output tokens per check**, incremental `Coords arm4_splus_baseline` inference costs **`3.66–5.35×` more wall-time** (`12.98s` `test_id`, `15.02s` `test_ood`, `15.65s` `dev` vs. `arm0_greedy_E+` `2.43s`, `3.32s`, `4.27s`) and **`5.11–6.15×` more output tokens** (`1,759–2,131` vs. `286–402`) than `arm0_greedy_E+`, while matching `arm0` on `dev` (`27/60`) and `test_id` (`35/60`) and trailing on `test_ood` (`27/60` vs. `30/60`, as well as trailing `E+` across all Controlled Repair splits due to collision blindness) — quantifying the exact token-cost penalty of neural self-verification when a fast symbolic checker exists.

---

## 8. Conclusion and Limitations

We built a contract-verified, environment-disjoint Generate–Verify–Repair benchmark on PPNL `6×6` single-goal grids and demonstrated two complementary results within **`1.5251 GPU-hours`** (`7.63%` of the 20h budget across all accountable formal runs): (1) combining **indexed ST-CoT + state-conditioned repair** (`+40.00pp` localization from action numbering across two separately trained Verify checkpoints) with **multitask training** yields a strong single-seed (`405106`) combination interaction (`+0.2072` to `+0.2468`) in a single 77M model (`M3`), recovering `40.0%` of double-error OOD plans at `K=2` with zero valid regressions; and (2) in post-diagnostic exploration (Gate 1 training `Grid-Only M3` strictly on `train` and evaluating on `dev`, commit `d18cdbb`; Gate 2 zero retraining on already-seen Stage 5 test environments, commit `8315579`), **CPAT** prefix-action tabu decoding eliminates greedy fixed-point collapse (`81.8%–96.0%` exact / `90.9%–100%` error-prefix repeat `→ 0.0%`), delivering `+17.14–21.43pp` Controlled Repair K2 gains over greedy `E+` (OOD `+21.43pp`), `+17.14–20.00pp` over `WholePath-Ban` (OOD `+20.00pp`), and `+11.67pp [+5.00, +20.00]` E2E OOD gains (`+7/−0`, `p=0.0156`) over `WholePath-Ban`, while `Grid-Only` 2D serialization provides a clean negative control showing that under this 77M model and frozen training recipe, rewriting obstacle format into a 2D ASCII grid does not resolve collision blindness.

**Limitations**: (i) Stage 6.2 Gate 2 CPAT and Grid-Only evaluations reuse already-seen Stage 5 test environments on a single training seed (`405106`) with unadjusted multiple comparisons; (ii) neural E2E planning (`Coords+CPAT` `31/39/37`; `Grid+CPAT` `35/37/32`) still trails the obstacle-blind Row-First Manhattan heuristic comparison baseline (`36/41/39`) overall, though `Coords+CPAT` still solves `2/24, 1/19, 2/21` environments where Row-First fails; (iii) `S+ Soft-Tabu` gains are weak (CIs span 0) and confounded with grammar activation; and (iv) scope is restricted to `6×6` single-goal grids (`7×7`/denser grids and larger/reasoning-tuned models remain future work).

---

## References

- Aghzal, M., Plaku, E., & Yao, Z. (2024). *Can Large Language Models be Good Path Planners? A Benchmark and Investigation on Spatial-Temporal Reasoning*. arXiv:2310.03249 (PPNL Benchmark).
- Chung, H. W., Hou, L., Longpre, S., et al. (2024). *Scaling Instruction-Finetuned Language Models* (Flan-T5). *Journal of Machine Learning Research*, 25(70), 1–53 (arXiv preprint arXiv:2210.11416, 2022).
- Huang, J., Chen, X., Mishra, S., et al. (2024). *Large Language Models Cannot Self-Correct Reasoning Yet*. ICLR 2024.
- Lewis, M., Liu, Y., Goyal, N., et al. (2020). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*. ACL 2020.
- Lu, X., West, P., Zellers, R., et al. (2021). *NeuroLogic Decoding: (Un)supervised Neural Text Generation with Predicate Logic Constraints*. NAACL 2021.
- Madaan, A., Tandon, N., Gupta, P., et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback*. NeurIPS 2023.
- Raffel, C., Shazeer, N., Roberts, A., et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). JMLR.
- Shinn, N., Cassano, F., Gopinath, A., et al. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS 2023.
- Wei, J., Wang, X., Schuurmans, D., et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. NeurIPS 2022.
- Willard, B. T., & Louf, R. (2023). *Efficient Guided Generation for Large Language Models*. arXiv:2307.09702.
- Yao, S., Zhao, J., Yu, D., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR 2023.
