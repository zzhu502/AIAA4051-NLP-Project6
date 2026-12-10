# AIAA 4051 Project 6 — Oral Presentation Script & Judge Q&A Guide

- **Poster Title:** *Counterfactual Prefix-Action Tabu Decoding for Generate–Verify–Repair Grid Path Planning with Small Encoder–Decoder Models*
- **Team & Roles (3-Speaker Relay, 2 Handoffs):**
  - **Speaker 1 (Zihong Zhu):** Hook, Problem Setup & CPAT Mechanism (`106 words`, ~48 s)
  - **Speaker 2 (Yiyang Cai):** Sealed-Test Results, Bootstrap & Same-Checkpoint Ablation (`105 words`, ~48 s)
  - **Speaker 3 (Kedao Feng):** Case Study Walkthrough, Verification Bottleneck & Efficiency Close (`116 words`, ~54 s)
- **Measured Spoken Length:** **327 words** (exact space-delimited count; ~2 min 15 sec net speech at 145 wpm + ~15 sec for pointer transitions and 2 handoffs $\approx$ **2 min 30 sec total**; confirm with one timed rehearsal).

---

## 1. Streamlined 4-Stop Pointer Route (Zero Back-and-Forth Jumping)

1. **`[0:00–0:48]` Speaker 1 → Top Band (`Fig. 1` + `Eq. 2`):** Open with the repetition-collapse hook, explain the unified `flan-t5-base` checkpoint, `sample_mean`, and CPAT prefix-action tabu vs. isolated zero-executor S panel.
2. **`[0:48–1:36]` Speaker 2 → Lower-Left (`Fig. 2`, `Table 1`, `Fig. 3`):** Deliver primary sealed-test E2E numbers (`76.7 / 75.0 / 63.3%`), OOD Controlled Repair `33 → 48/70`, and same-checkpoint ablation (`72/76 → 0/76`).
3. **`[1:36–2:12]` Speaker 3 → Mid-Right (`Fig. 5a` & `Fig. 5d`, glance at `Fig. 4`):** Walk through the complete 2-round detour rescue in Case (a), contrast the ST-CoT dual failure in Case (d), and note the `aug_4k` reorder point estimate (with cross-arm CI spanning zero).
4. **`[2:12–2:30]` Speaker 3 → Lower-Right (`Fig. 6a` & `§9`):** Close with `+4.5 ms/example` for `+12.78 pp`, `2.81×` end-to-end speedup over self-verification, and `7.15 GPU-h` total compute.

---

## 2. Verbatim 3-Speaker English Script (327 Words Total)

### Speaker 1 — Zihong Zhu `[0:00–0:48]` · *Hook, Setup & CPAT*
> **[Point to Fig. 1 across the top, then tap Eq. (2) in Section 3]**
>
> "A small language planner hits a wall, gets exact failure feedback, and outputs the same path verbatim. What should that feedback actually change?
>
> On 6×6 PPNL—under 250M parameters, 4,000 training examples, zero environment overlap, and zero mismatches against the official executor—we selected `flan-t5-base` on dev and unified Generate, Verify, and Repair into one checkpoint: 3× fewer total parameters than three separate base heads.
>
> We equalize per-example token loss via `sample_mean`, and propose **CPAT**: given a 1-based failed move at step $t$, a prefix trie blocks that action after prefix $a_{1:t-1}$—or `EOS` if goal is unreached—strictly isolated from a zero-executor self-verification panel. Yiyang will share our results."

### Speaker 2 — Yiyang Cai `[0:48–1:36]` · *Sealed-Test Results & Same-Checkpoint Proof*
> **[Step in, point to Fig. 2 & Table 1, then move straight down to Fig. 3]**
>
> "Thanks, Zihong. On single-shot sealed tests, per-task M0 `flan-t5-base` collapses to 0%, whereas our primary unified model with CPAT reaches **76.7%, 75.0%, and 63.3% End-to-End Success** across ID, OOD, and dense splits—88 to 97% feasibility, zero regressions, beating Row-First everywhere.
>
> All 18 within-arm clustered Bootstrap intervals are strictly positive, and on 70 double-error OOD controlled-repair tasks, Round 2 lifts success from **33 to 48**.
>
> Figure 3 proves why on identical weights: grammar masking adds zero points and whole-path banning adds at most 1.7, while CPAT cuts greedy Round-1 repetition from **72/76 to 0/76**, gaining **11.7 to 13.3 points** E2E. Kedao will walk through the grid."

### Speaker 3 — Kedao Feng `[1:36–2:30]` · *Case Walkthrough, Bottleneck & Efficiency*
> **[Point to Fig. 5(a), then Fig. 5(d), glance up to Fig. 4, finish at Fig. 6(a)]**
>
> "In Case (a), initial generation moves right and hits `[0,2]` at step 1. Round 1 bans initial `right`, clears `[0,2]`, and hits `[1,4]` at step 4. Round 2 adds that second prefix ban and finds the optimal 6-step detour.
>
> Conversely, zero-executor self-verification stalls because every checkpoint scores **0/9** on collision step localization—Case (d) prints colliding cell `2:3,4` yet still outputs `valid`. De-shortcutted `aug_4k` boosts dense reorder `10/25` to `20/25` (versus `1/25` to `8/25` standard), reaching **80.0% OOD and 71.7% dense** point estimates, with cross-arm CIs spanning zero.
>
> On the same checkpoint, CPAT adds **4.5 milliseconds per example** for **+12.8 points** average E2E, runs **2.81× faster** than self-verification, and our whole study used **7.15 GPU-hours**. Thank you!"

---

## 3. High-Frequency Judge & Professor Q&A Bank (10 Core Probes)

### Q1. Why do `E_grammar` (+0.00 pp) and `E_wholepath_ban` (+0–1.67 pp) fail while `E_cpat` jumps substantially on the exact same checkpoint?
> **Concise Answer:**
> "Because the core failure isn't invalid syntax—it's prefix-level repetition. Under greedy repair on our primary `std_sm` checkpoint, the model already emits legal 4-action tokens, so 4-action grammar masking changes nothing (`+0.00 pp`). Whole-path banning only forces the sequence to differ at the final token, so the model still repeats the colliding prefix and edits a trailing move *after* the crash. CPAT surgically bans the specific failed action $a_t$ immediately after prefix $a_{1:t-1}$ (or `EOS` for `goal_not_reached`), dropping greedy Round-1 verbatim repetition from `72/76` (`90.9–96.8%`) to `0/76` and lifting `std_sm` E2E by **+13.33, +11.67, and +13.33 pp** (and Controlled Repair $K=2$ by **+21.43, +15.71, +18.57 pp**). On shortcut-broken `aug_4k`, the dense E2E jump reaches `+31.67 pp`."

### Q2. Why does neural self-verification (S Panel) stall near Direct $G$ even though its Verify Macro-F1 reaches 72%–90%?
> **Concise Answer:**
> "We distinguish three metrics—detection, step localization, and false accepts. Across our three 4k M3 checkpoints, ST-CoT localizes `illegal_action` (`8–9/9`) and `out_of_bounds` (`5–9/9`, a local scalar range check) reliably, yet **all 8 evaluated checkpoints score 0/9 on collision step localization**, with `4–9/9` false accepts (even when `m3_std_stcot` detects `5/9` OOD collisions as invalid, it still localizes `0/9` steps). In Case (d), an independent Verify trace accurately prints the colliding cell `2:3,4` yet still fails to flag the collision—and also mislabels `5:1,5` as `=G` when the goal is `[0,4]`. While we did not run attention-map attribution, these traces strongly point to difficulty checking unordered obstacle-set membership $\in \mathcal{O}$."

### Q3. Isn't using a symbolic executor in the E Panel "cheating" or leaking the ground-truth answer?
> **Concise Answer:**
> "No—and we separate the two settings strictly. The symbolic executor never runs BFS, never reveals a shortest path, and never suggests a correct move; it is purely a deterministic forward dynamics simulator (an LLM-Modulo critic) reporting whether the model's proposed sequence collides, leaves the grid, or misses the goal. To answer RQ2 cleanly without conflation, the zero-executor S Panel runs inside a runtime guard (`forbid_online_executor()`) that raises an error on any online executor call, enforces empty hard bans, and uses pool `none`."

### Q4. How do you guarantee zero test leakage and strict compliance with the 4,000-example training budget?
> **Concise Answer:**
> "Four safeguards enforce zero leakage: (1) all splits are partitioned at the environment level by 64-hex `env_hash` with zero pairwise overlap (`637/60/60/60 + 150` dense); (2) automated AST auditing against the official PPNL executor confirms zero mismatches on 6,306 standard and 174 dense canonical plans; (3) all hyperparameter sweeps and stop-loss probes ran on `train_sub → inner_val`, while full-train runs used `eval_split=None` so `dev` was touched once for backbone selection; and (4) `test_dense` stayed physically unread until Step 5 atomic lock creation after SHA-256 checkpoint freezing. Every individual arm uses $\le 4{,}000$ records, and following TA guidance our strict 2k pair (`std_2k + aug_2k`) sums to exactly 4,000 raw / 3,988 unique records."

### Q5. Why did `sample_mean` outperform `token_mean` on closed-loop planning while scoring lower on Verify Macro-F1?
> **Concise Answer:**
> "It comes from target length asymmetry in the loss objective. ST-CoT verification targets average ~33 tokens versus ~6 tokens for Generate and Repair plans. Under standard `token_mean` cross-entropy, roughly 80% of the batch's token-level loss weight falls on Verify—boosting Verify Macro-F1 to `82–90%` (`0/35` valid FP) while costing `−5.0` to `−11.7 pp` on E2E planning and `−7.1` to `−8.6 pp` on Controlled Repair. Averaging cross-entropy per example (`sample_mean`, Eq. 1) gives each task instance equal loss weight (even though individual gradient norms still vary), consistently improving closed-loop navigation."

### Q6. Are your cross-arm gains (M3 vs. M0, and `aug_4k` vs. `std_sm`) statistically significant?
> **Concise Answer:**
> "We report statistical scope precisely using 2,000 `env_hash`-clustered Bootstrap resamples:
> 1. **Within-arm CPAT on `std_sm`:** All **18/18** pairwise comparisons (4 E2E + 2 Ctrl per split, excluding Row-First) have 95% CIs strictly $> 0$.
> 2. **`std_sm` vs. matched M0 `flan-t5-base`:** Significant ($95\%$ CI $> 0$) across all three splits on **all planning and repair metrics** (Direct $G$, Ctrl $K=2$, E2E), and on ID/OOD Verify F1; on dense Verify Macro-F1 the CI spans zero (`+9.76 [−2.80, +23.93]` pp).
> 3. **`aug_4k` vs. `std_sm`:** Cross-arm 95% CIs span zero at $N=60/70$ (e.g., `+8.33 [−6.67, +23.33]` pp on dense E2E), because `aug_4k` trades some `RF_valid` (`29 → 23/29`) for a large `RF_fail_reorder` gain (`8 → 20/25`, moving dense total `38 → 43/60`). Similarly, strict 2k dense Ctrl (`+12.86 [0.00, +25.40]` pp) touches zero. So we report `aug_4k` strictly as a mechanistically consistent point-estimate gain."

### Q7. What are your main residual errors, negative results, and limitations?
> **Concise Answer:**
> "Feasibility reaches `88.3–98.3%`, so most remaining E2E failures are safe routes stopping 1 cell short: our offline diagnostic `+1-step` bound (`dist=1`, never applied to primary metrics or S) lifts `std_sm` to `93.3% / 95.0% / 83.3%`. True multi-turn dense detours remain hard (`1/6` solved on `test_dense`), and single-seed $N=60/70$ limits cross-arm power. On `inner_val`, we also rigorously halted four negative probes before touching dev/test: `swap` collision augmentation (still `0/9` collision localization), Verify `vw=2.0` (degraded E2E), Min-Turn BFS (induced a Column-First mirror shortcut on `41/60`), and `bs=2` on 2k (collapsed to `0/60`)."

### Q8. How did you keep total compute to 7.15 GPU-h on one 8 GB GPU and achieve the latency results in Fig. 6?
> **Concise Answer:**
> "Five tracked choices in our single append-only ledger (`cost_ledger.jsonl`, 143,915 records): (1) unified 1-checkpoint consolidation (`3×` fewer total parameters than 3 separate M0 base heads); (2) native SM 8.9 `bf16` on our instructor-approved RTX 4060 Ti 8 GB (peak `4.80/5.60 GB` VRAM, 0 OOM, 0 skipped updates, under 9 min per 4k run); (3) `InitialGenCache` saving `16,260` redundant model calls (`0.3439 GPU-h`, actual `7.1514` vs. standalone-equivalent `7.4953 GPU-h`); (4) pure-stdlib CPU verification at `0.026 ms/call` vs. `349.1 ms/call` for a single ST-CoT verification call (`13,400×` faster); and (5) on the empirical 3-point frontier (`Direct G → E_greedy → aug_4k E_cpat`), adding CPAT to `std_sm E_greedy` costs only `+4.5 ms/example` (`134.6 → 139.1 ms`) while *reducing* mean calls (`1.84 → 1.81`) and running `2.81×` faster end-to-end than `S_soft` (`391.0 ms/ex`)."

### Q9. If the grid is fully specified and BFS solves it exactly, what scientific question does the language model answer?
> **Concise Answer:**
> "BFS serves as an exact ground-truth reference on this controlled grid—not a practical deployment rival. We use PPNL as a clean scientific testbed to measure whether a small autoregressive language model can actually *act* on localized failure feedback. Holding the model weights, symbolic executor, candidate pool, and 2-round repair budget strictly fixed, prefix-action tabu masking improves end-to-end success over greedy repair by **11.7 to 13.3 percentage points** (`+15.7 to +21.4 pp` on controlled repair), showing that decoding-level counterfactual constraints unlock latent planning capacity that prompt-level feedback alone fails to trigger."

### Q10. How much of your gain follows automatically from early stopping and retaining successful candidates in the candidate pool?
> **Concise Answer:**
> "Early stopping and the candidate pool guarantee **zero regressions** ($\mathcal{S}_0 \subseteq \mathcal{S}_1 \subseteq \mathcal{S}_2$ on the E panel), but they cannot create a new valid path on their own—a banned prefix can still lead to another failure. Figure 3 tests this directly with the **exact same weights, exact same `g_r1_r2` candidate pool, and exact same $K=2$ budget**: on `test_dense`, `E_greedy` solves only **30/60** (`50.0%`, just `+1` over Direct $G$'s `29/60`), whereas `E_cpat` solves **38/60** (`63.3%`, `+9` over Direct $G$). Those `+8` extra rescues come strictly from prefix-action masking, not from candidate retention."
