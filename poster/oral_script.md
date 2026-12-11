# AIAA 4051 Project 6 — 6–7 Minute Oral Presentation Script & Judge Q&A Guide

> **Matched Poster Asset:** `poster/poster.pdf` (Final Print Version, 56 × 86 cm, PowerPoint Export `2026-12-11 00:41`, `SHA-256: 07435154...`)
> **Poster Title:** *Counterfactual Prefix-Action Tabu Decoding: Generate–Verify–Repair Grid Path Planning with a Unified Small Language Model*
> **Session Budget:** **10 minutes total** = **6 min 15 sec – 6 min 45 sec presentation** + **3 min 15 sec – 3 min 45 sec Q&A**
> **Measured Spoken Length:** **893 English words** (exact count: `295 + 301 + 297`, balanced within ±3 words across all 3 speakers) → **6 min 09 sec – 6 min 36 sec** net speech at **135–145 wpm** + ~15 sec transitions & 2 handoffs ≈ **6 min 25 sec – 6 min 50 sec** (trimmed version without `[✂️ CUT]` blocks: **830 words**, saving ~30 sec).

---

## 1. Team Relay & Time Allocation (3 Speakers, 2 Handoffs)

| Speaker | Poster Zone | Target Time | Exact Words | Core Ownership |
| :--- | :--- | :---: | :---: | :--- |
| **Speaker 1 — Zihong Zhu** | Header, Abstract, **Sec 1**, **Sec 2** | `0:00 – 2:15` (~2m 15s) | **295** (`279` cut) | Repetition-collapse hook, 6×6 task & zero-leakage protocol, Unified GVR + `sample_mean` (Eq. 1) + CPAT hard prefix-trie ban (Eq. 2) + E/S isolation |
| **Speaker 2 — Yiyang Cai** | **Sec 3**, **Sec 4** | `2:15 – 4:30` (~2m 15s) | **301** (`283` cut) | Main test results (`76.7 / 75.0 / 63.3%` & `Aug-4k`), OOD `K=1→K=2`, Bootstrap, 4-arm decoding ablation (`72/76 → 0/76`), Loss Normalization, Latency (`+4.5 ms`, `2.81×` faster, `7.15 GPU-h`) |
| **Speaker 3 — Kedao Feng** | **Sec 5**, **Sec 6** | `4:30 – 6:45` (~2m 15s) | **297** (`268` cut) | Row-First shortcut (`>90%`), Collision Localization (`0/9` & 4 mitigations), `U R U U R` Collision Blind Spot trace, One-Step Completion (`40/51 = 78%`, `34/40 = 85%`), Conclusion & Q&A open |

### 6-Stop Continuous Pointer Route (Zero Back-and-Forth Jumping)
1. **`[0:00–1:00]` Speaker 1 · Top Banner → Left Top (`Sec 1`):** Open on the repetition-collapse hook, point to the *Grounded 6×6 Grid Path Planning Task* diagram (Start, Goal, Obstacles, Feasible / Successful / Optimal criteria), and state the zero-overlap split and 3 RQs.
2. **`[1:00–2:15]` Speaker 1 · Left Mid (`Sec 2`):** Trace the *Unified GVR & CPAT Closed-Loop Architecture* top branch (`Arm E`), tap the dashed *Strict Isolation Boundary* (`Arm S`), then point to **Eq. (1)** (`sample_mean`) and **Eq. (2)** (`CPAT Tabu Edge`) plus monotonicity ($\mathcal{S}_0 \subseteq \mathcal{S}_1 \subseteq \mathcal{S}_2$).
3. **`[2:15–3:20]` Speaker 2 · Left Bottom (`Sec 3`):** Sweep across *End-to-End Success Rate Across Test Splits* bar chart (Row-First → M0 collapse → Primary G → Primary + CPAT → Aug-4k + CPAT), then tap *Main Test Performance Comparison (%)* table (`Ctrl E K=1→K=2`, `E2E Feas`, and `Self-Ver S SR`).
4. **`[3:20–4:30]` Speaker 2 · Right Top (`Sec 4`):** Move to the top of the right column: left chart (*Decoding strategy ablation*), right chart (*Loss Normalization*), then straight down to the horizontal bars (*End-to-End Inference Latency*).
5. **`[4:30–6:15]` Speaker 3 · Right Mid (`Sec 5`):** Follow strict top-to-bottom visual flow inside Section 5 so judges' eyes never jump: top-left (*Row-First Shortcut Failure* grid) → top-right (*Collision Localization* bars) → middle pair (*Feasible but Failed* & *One-Step Completion* `40/51` and `34/40`) → bottom (*Collision Blind Spot* grid + `U R U U R` step table).
6. **`[6:15–6:45]` Speaker 3 · Right Bottom (`Sec 6`):** Rest pointer on *Conclusion & References*, deliver the crisp takeaway, and open the floor for Q&A (`~3 min 15 sec – 3 min 45 sec` remaining).

> **⏱️ Live Time-Safety Rule (`[✂️ CUT]` tags):** If any speaker runs 20–30 seconds behind at a handoff (`2:20` or `4:35`), skip the bracketed `[✂️ CUT: ...]` sentences in the remaining turns. Skipping all three `[✂️ CUT]` blocks trims **63 words (~30 seconds)** cleanly without dropping any required metric or core claim.

---

## 2. Verbatim 3-Speaker English Script (893 Words · ~6 min 25 sec – 6 min 50 sec)

### Speaker 1 — Zihong Zhu `[0:00 – 2:15]` · *Hook, Protocol & CPAT Mechanism* (`295 words`)

> **中文讲演提示：**
> - `[0:00–0:20]` 站在海报左侧，面向评委眼神交流，用“撞墙复读”的钩子开场；
> - `[0:20–0:55]` 指向 **Sec 1** 的 *Grounded 6×6 Grid Path Planning Task* 网格图，依次点出输入、动作序列与三条评价标准（Feasible / SR / Optimal），再带过哈希零重叠协议与三个 RQ；
> - `[0:55–2:10]` 手指顺下移至 **Sec 2** 架构图，先走上方蓝绿色 **Arm E** 闭环，再点虚线隔离边界和下方 **Control Arm S**，最后轻点下方卡片里的 **Eq. (1)** 与 **Eq. (2)**，自然交棒给 Yiyang。

"Good morning everyone. Imagine a small language planner on a 6-by-6 grid: it hits an obstacle, receives exact step-level feedback—and then repeats the exact same crashing path verbatim. Under a strict 250-million-parameter and 4,000-example budget, how do we make feedback actually drive reliable path repair?

**[Point to Sec 1 — *Grounded 6×6 Grid Path Planning Task* diagram]**
In Section 1, we study single-goal PPNL grid navigation. Given 0-based start, goal, and obstacle coordinates, the model predicts `up`, `down`, `left`, or `right` actions. We score **Feasibility** (safe moves), **Success** (reaching the goal), and **Optimality** (BFS shortest length). Grids are split strictly by layout hash with zero overlap across train, dev, ID single-error, OOD double-error, and a sealed Dense test set unlocked once at final evaluation. `[✂️ CUT: An automated AST audit against the official PPNL executor verified zero mismatches across all canonical plans.]` We examine three questions: escaping greedy repetition (**RQ1**), comparing symbolic feedback against isolated self-verification (**RQ2**), and generalizing to double-error and dense grids (**RQ3**).

**[Move down to Sec 2 — *Unified GVR & CPAT Closed-Loop Architecture* and Equations (1)–(2)]**
Section 2 shows our design. Selecting **Flan-T5-base** on dev alone over Flan-T5-small and BART-base, we unify Generation, coordinate-tracking Verification, and Repair into **one 248M checkpoint**—three times fewer parameters than separate per-task heads.

In **Equation (1)**, **sample-balanced loss** normalizes cross-entropy per example, stopping 33-token verification traces from drowning out 6-token action plans.

Finally, **Counterfactual Prefix-Action Tabu Decoding, or CPAT** (top loop and **Equation 2**), cures repetition at decoding time. When our 0.026-millisecond symbolic executor detects a first error at step $t$, a subword prefix trie hard-bans that failed action $a_t$ after prefix $a_{1:t-1}$—or bans `EOS` if stopped short. Accumulating bans over two rounds forces branching right at step $t$, while early stopping and candidate ranking guarantee **zero regressions**. Across the dashed boundary below, **Control Arm S** enforces zero online executor calls and only soft penalties to isolate RQ2 cleanly. Yiyang will now share our results."

---

### Speaker 2 — Yiyang Cai `[2:15 – 4:30]` · *Main Results, Ablations & Efficiency* (`301 words`)

> **中文讲演提示：**
> - `[2:15–3:20]` 接棒后指向左栏底部 **Sec 3**：先扫 *End-to-End Success Rate Across Test Splits* 柱状图（M0 坍缩 → Primary+CPAT 三集全面超越 Row-First → Aug-4k 在 OOD/Dense 进一步抬升），再点下方表格中的 `Ctrl E K=1 → K=2`、`E2E Feas` 与最右列 `Self-Ver S SR`；
> - `[3:20–4:30]` 移步右栏顶部 **Sec 4**：依次点左上 *Decoding strategy ablation*（同权重 `72/76 → 0/76` 复读清零）、右上 *Loss Normalization*（Token-mean 偏科 Verify vs Sample-mean 均衡规划）、最后点下方 *End-to-End Inference Latency*（`134.6 → 139.1 ms` 仅 `+4.5 ms`、比自校验快 `2.81×`、总算力 `7.15 GPU-h`），交棒给 Kedao。

"Thanks, Zihong. Moving to Section 3, our single-shot sealed tests show a sharp leap from isolated baselines to unified closed-loop repair.

**[Point to Sec 3 — *End-to-End Success Rate* bar chart, then *Main Test Performance Comparison* table]**
Per-task M0 Flan-T5-base and BART-base collapse to **0 percent**, and M0 Flan-T5-small reaches only **13.3, 6.7, and 8.3 percent**. Unifying all three tasks in one Flan-T5-base immediately lifts Direct Generation to **63.3, 61.7, and 48.3 percent**, with 100 percent BFS-optimal valid plans. Adding two-round **CPAT** lifts our primary standard model to **76.7 percent ID, 75.0 percent OOD, and 63.3 percent Dense**—with **88 to 97 percent feasibility**, zero regressions, and wins over Row-First on every split.

In the table, Round 2 lifts 70 double-error OOD controlled-repair tasks from **47.1 to 68.6 percent**—15 extra rescues—and all 18 within-arm clustered Bootstrap intervals are strictly positive. De-shortcutted **Aug-4k** reaches **80.0 percent OOD** and **71.7 percent Dense** point estimates, though cross-arm confidence intervals span zero at $N=60$. `[✂️ CUT: Meanwhile, in the rightmost column, zero-executor self-verification stalls within 1.7 points of Direct Generation across all three splits.]`

**[Move to top of right column, Sec 4 — *Decoding strategy ablation*, *Loss Normalization*, and *Latency*]**
Section 4 proves why on **identical frozen weights**. Top left: greedy repair repeats failed paths verbatim on **72 of 76** cases (`91–97%`). Grammar masking adds **zero points** because repeated paths are already legal; whole-path banning adds at most **1.7 points** by changing only a trailing move after the crash. **CPAT** cuts Round-1 repetition to **zero**, gaining **11.7 to 13.3 points** end-to-end.

Top right: token-mean loss lifts verification F1 to 82–90 percent at the expense of **5 to 11.7 points** in planning, validating Equation (1).

Bottom: CPAT adds just **4.5 milliseconds per example** (`134.6` to `139.1 ms`) while *reducing* average calls via early stops, running **2.81 times faster** than neural self-verification (`391 ms`). Total project compute was **7.15 GPU-hours** of 20 on one 8 GB RTX 4060 Ti (`4.8 GB` peak VRAM, zero OOMs). Kedao will now analyze our error mechanisms."

---

### Speaker 3 — Kedao Feng `[4:30 – 6:45]` · *Error Analysis, Case Studies & Conclusion* (`297 words`)

> **中文讲演提示：**
> - `[4:30–6:15]` 在右栏中部 **Sec 5** 严格从上到下讲清三大误差机理：
>   1. 左上 *Row-First Shortcut Failure*（超 90% 走 Row-First 撞墙，Aug-4k 把 Dense reorder 救援从 `1/25` 抬到 `20/25`）；
>   2. 右上 *Collision Localization*（Illegal `8–9/9`、OOB `5–9/9`，但全 8 个模型 Collision 都是 `0/9`，带过四种缓解对比）；
>   3. 中间两图 *Feasible but Failed* & *One-Step Completion*（`40/51 = 78%` 可行未达标、`34/40 = 85%` 仅差一步，诊断上限 `93.3 / 95.0 / 83.3%`）；
>   4. 底部 *Collision Blind Spot* 网格+表格（沿 `U R U U R` 指出 Step 2 算对 `(3,4)` 却漏检障碍、Step 5 错认 `(1,5)` 为目标并判 `Valid`）；
> - `[6:15–6:45]` 指向 **Sec 6** *Conclusion & References* 收束核心结论，微笑开启 Q&A。

"Thanks, Yiyang. Section 5 diagnoses **why** small language planners still fail, revealing three structural mechanisms.

**[Point to Sec 5 top-left — *Row-First Shortcut Failure* grid]**
First, over **90 percent** of standard generations follow a memorized **Row-First shortcut**—moving vertically straight into obstacles. Training with randomized shortest paths and stratified data in **Aug-4k** breaks this shortcut, lifting Dense reorder rescues from **1 of 25** under standard direct generation to **20 of 25** with CPAT.

**[Point to Sec 5 top-right — *Collision Localization* bar chart]**
Second, the top-right chart pinpoints why self-verification stalls. Across all eight checkpoints, ST-CoT localizes **illegal actions at 8 to 9 of 9** and **out-of-bounds at 5 to 9 of 9**—local token or range checks—yet **every checkpoint scores zero of 9 on obstacle collisions**. `[✂️ CUT: Three neural remedies—ST-CoT, swap-based augmentation, and 2x verification upweighting—all stayed at zero of 9 on internal validation, whereas symbolic execution immediately unlocks 9 to 15 of 18 collision repairs.]`

**[Point to Sec 5 middle — *Feasible but Failed* and *One-Step Completion* charts]**
Third, what remains once CPAT clears safety errors? Across all 180 test tasks on our primary model, **40 of 51 failures—78 percent—are completely feasible**, and **34 of those 40—85 percent—stop just one step short**. CPAT bans repeated premature `EOS` and protects closer paths in the candidate pool, while diagnostic one-step completion jumps to **93.3, 95.0, and 83.3 percent**, isolating terminal step counting as the main frontier.

**[Point to Sec 5 bottom — *Collision Blind Spot* grid and `U R U U R` step table]**
The bottom trace shows the collision blind spot directly: on `up, right, up, up, right`, the verifier tracks Step 2 accurately to obstacle **`(3,4)`** yet misses the set lookup, drifts to `(1,5)`, mistakes it for goal `(0,4)`, and outputs **`Valid`**, whereas the executor catches **`Collision at step 2`**.

**[Rest pointer on Sec 6 — *Conclusion & References*]**
To conclude in Section 6: sample-balanced multitask learning and **CPAT** lift one 248M model from zero-percent collapse to **76.7, 75.0, and 63.3 percent** end-to-end success with zero regressions and 4.5-millisecond overhead, while the `0/9` collision blind spot shows why lightweight symbolic verification remains decisive. Thank you—we welcome your questions!"

---

## 3. High-Frequency Judge & Professor Q&A Bank (12 Core Probes)

> **Usage for 3–4 min Q&A Window:** Start with the **⚡ 30-Second Answer** so the panel gets a crisp, complete response immediately (allowing 3–5 questions in 3.5 minutes). Use **🔍 Deep Evidence** only if a judge follows up for exact statistics, code hooks, or edge cases.

### Q1. Why do `Grammar constraints` (+0.0 pp) and `Whole-path ban` (+0–1.7 pp) fail while `CPAT` jumps by +11.7–13.3 pp on identical weights?
- **⚡ 30-Second Answer:** "Because the failure isn't syntax—it's prefix-level repetition. Under greedy repair on our frozen Primary checkpoint, the model repeats its own crashing plan verbatim on **72 of 76** failed generations (`91–97%`), and those plans already use legal four-action tokens, so grammar masking changes nothing (`+0.0 pp`). Whole-path banning only forbids the complete string, so the model repeats the colliding prefix and edits a trailing move *after* the crash. CPAT surgically bans the failed action $a_t$ right after prefix $a_{1:t-1}$ (or `EOS` when short of the goal), cutting Round-1 repetition to **0/76**."
- **🔍 Deep Evidence:** Same-checkpoint Controlled Repair $K=2$ leaps by **`+21.43` (ID), `+15.71` (OOD), and `+18.57 pp` (Dense)** (`80.0 / 68.6 / 74.3%` vs `58.6 / 52.9 / 55.7%`). On shortcut-broken `Aug-4k`, CPAT adds **`+31.67 pp`** on Dense E2E (`40.0 → 71.7%`). Zero `cpat_infeasible` exceptions occurred across all Step 5 evaluations.

### Q2. Why does neural self-verification (Arm S) stall near Direct G despite reaching 72–90% Verify Macro-F1?
- **⚡ 30-Second Answer:** "Macro-F1 hides an asymmetric blind spot across error types. ST-CoT localizes `illegal_action` (`8–9/9`) and `out_of_bounds` (`5–9/9`, a local scalar check) well, but **every single one of our 8 checkpoints scores `0/9` on obstacle-collision localization** with `4–9/9` false accepts. Because real Direct G failures are predominantly obstacle collisions, Arm S falsely accepts them and early-stops instead of repairing. As our bottom-right `U R U U R` case shows, the verifier accurately computes colliding cell `(3,4)` yet fails to check unordered set membership $\in \mathcal{O}$."
- **🔍 Deep Evidence:** Even `m3_std_stcot` (`89.9%` OOD Macro-F1, `0/35` valid FP) detects `5/9` OOD collisions as invalid yet still localizes **`0/9`** steps. In `p6_test_id_verify_00036`, it outputs `0:4,3 1:3,3 2:3,4 3:2,4 4:1,4 5:1,5=G || valid` despite `[3,4]` being explicitly listed in `Obstacles`.

### Q3. Did you actually try fixing neural collision detection before concluding symbolic feedback is needed?
- **⚡ 30-Second Answer:** "Yes—we tested three neural interventions before settling on symbolic execution: (1) explicit coordinate-tracking ST-CoT, (2) `swap`-based collision data augmentation targeting realistic adjacent-move crashes, and (3) `2×` verification loss upweighting (`vw=2.0`). On `inner_val`, both `swap` augmentation and `vw=2.0` remained at **`0/9`** collision localization (and `19/19` false accepts on natural Direct G collisions under `swap`), while `vw=2.0` degraded E2E planning (`46 → 44/60`), so both were stopped before touching dev or test."
- **🔍 Deep Evidence:** Full stop-loss table is recorded in Report Appendix C (`15` `inner_val` probes). By contrast, once the `0.026 ms` symbolic executor passes exact collision coordinates to CPAT, the exact same repair head solves **`15/18` (ID), `9/18` (OOD), and `13/18` (Dense)** controlled collision tasks.

### Q4. Isn't using a symbolic executor in Arm E "cheating" or leaking the shortest path?
- **⚡ 30-Second Answer:** "Not at all—the executor never runs BFS, never computes a shortest path, and never recommends an action. It is strictly a deterministic forward dynamics simulator (an LLM-Modulo critic) that checks whether the model's proposed move hits a wall, leaves the grid, or stops short. Moreover, to evaluate intrinsic self-correction cleanly without any conflation (RQ2), Control Arm S runs inside a runtime guard (`forbid_online_executor()`) that raises an exception on any online executor call, forces empty hard bans, and disables candidate pooling."
- **🔍 Deep Evidence:** Verified automatically by our offline unit test `test_pipeline_shared_g_s_zero_executor_and_e_pool` (`20/20` tests passing).

### Q5. Why did `sample_mean` beat `token_mean` on planning while scoring lower on Verify Macro-F1?
- **⚡ 30-Second Answer:** "Because of target-length asymmetry across the three tasks. ST-CoT verification outputs average **~33 tokens**, whereas Generate and Repair action sequences average only **~6 tokens**. Under standard `token_mean` cross-entropy, roughly **80%** of batch token loss weight concentrates on Verification—pushing Verify F1 up to `82–90%` (`0/35` FP) while costing **`−5.0` to `−11.7 pp`** on E2E planning and **`−7.1` to `−8.6 pp`** on Controlled Repair. Normalizing loss per example (`sample_mean`, Eq. 1) balances all three tasks and maximizes closed-loop navigation."
- **🔍 Deep Evidence:** Single-factor ablation (`m3_std_sample_mean` vs `m3_std_stcot`, identical data/prompts/LR/seed) confirms statistical significance on ID E2E (`+11.67 [+5.00, +20.00] pp`) and ID Ctrl $K=2$ (`+8.57 [+1.41, +16.46] pp`).

### Q6. Explain the "Feasible but Failed" and "One-Step Completion (85%)" chart—are you claiming 93–95% as your main metric?
- **⚡ 30-Second Answer:** "No—our headline metrics are strictly **`76.7 / 75.0 / 63.3%`** without any post-processing. The one-step bar chart is a purely offline diagnostic measuring *how close* residual failures get. Across all 180 test tasks on Primary + CPAT, only **11** plans remain infeasible; **40 of 51 failures (78%)** are completely safe routes that stop short, and **34 of those 40 (85%)** terminate exactly **1 Manhattan step** from the goal. That proves CPAT solves safety almost completely and localizes the remaining gap to terminal-state step counting."
- **🔍 Deep Evidence:** Split-by-split `dist=1` feasible near-misses on Primary `E_cpat`: `10/12` (ID: `46 → 56/60 = 93.3%`), `12/13` (OOD: `45 → 57/60 = 95.0%`), and `12/15` (Dense: `38 → 50/60 = 83.3%`). Never applied to primary metrics or Arm S.

### Q7. How much of CPAT's gain comes just from early stopping and candidate-pool retention?
- **⚡ 30-Second Answer:** "Early stopping and candidate ranking guarantee monotonicity (**zero regressions**: $\mathcal{S}_0 \subseteq \mathcal{S}_1 \subseteq \mathcal{S}_2$), but they cannot invent a valid path if the model keeps repeating the same crashing route. Section 4 tests this cleanly with the **exact same weights, exact same `g_r1_r2` candidate pool, and exact same $K=2$ budget**: on Dense grids, `Greedy repair` solves only **30/60 (`50.0%`)**—just `+1` over Direct G's `29/60`—while `CPAT` solves **38/60 (`63.3%`)**. Those `+8` extra rescues come 100% from prefix-action masking."
- **🔍 Deep Evidence:** Same controlled hold-out across ID (`38 → 46/60`, `+8`) and OOD (`38 → 45/60`, `+7` over greedy's `38/60`).

### Q8. Are your gains statistically significant—especially `Aug-4k` over `Primary (Std)`?
- **⚡ 30-Second Answer:** "We distinguish statistical certainty carefully using 2,000 `env_hash`-clustered Bootstrap resamples: (1) all **18/18 within-arm CPAT gains** on Primary are strictly significant ($95\%$ CI $> 0$); (2) Primary significantly beats matched M0 `flan-t5-base` across all splits on all planning and repair metrics; (3) however, **cross-arm CIs between `Aug-4k` and `Primary` span zero** at $N=60/70$ (e.g., `+8.33 [−6.67, +23.33] pp` on Dense E2E), because `Aug-4k` trades some `RF_valid` (`29 → 23/29`) for big `RF_fail_reorder` gains (`8 → 20/25`). So we report `Aug-4k` strictly as a mechanistically consistent point-estimate gain."
- **🔍 Deep Evidence:** Strict 2k paired budget (`m3_std_2k` + `m3_aug_noswap_2k`, summing to exactly `4,000` raw / `3,988` unique records per TA guidance) replicates the Dense reorder mechanism (`13/25` vs `4/25`, Ctrl $K=2$ `+12.86 [0.00, +25.40] pp`), while showing 2k steps underfit diverse random targets compared to 4k.

### Q9. How do you guarantee zero data leakage and strict compliance with the 4,000-example budget?
- **⚡ 30-Second Answer:** "Four hard guardrails: (1) all splits partition by 64-hex layout `env_hash` with **zero pairwise overlap** (`637` train / `60` dev / `60` ID / `60` OOD + `150` Dense); (2) all tuning and stop-loss probes ran strictly on `train_sub → inner_val`, while full-train runs used `eval_split=None` so `dev` was touched once for backbone selection; (3) `test_dense` stayed physically unread until atomic `O_CREAT|O_EXCL` lock creation after SHA-256 checkpoint freezing; and (4) every arm uses $\le 4{,}000$ records (plus our strict 2k pair summing to `4,000` raw / `3,988` unique)."
- **🔍 Deep Evidence:** Automated Layer-2 AST audit against pinned upstream `executor-point-sg.py` (commit `5fd0376f`, SHA-256 `37546262...`) verified **0 mismatches** across `6,306` standard + `174` dense canonical plans.

### Q10. Why did M0 `flan-t5-base` and `bart-base` collapse to 0% on Direct Generation?
- **⚡ 30-Second Answer:** "Under per-task fine-tuning, the Generate head sees only **1,200 examples** in isolation over 3 epochs (`900` optimizer steps at `bs=4`, `lr=1e-4`), which caused both larger base backbones to collapse onto a single mode-averaged sequence (`up up up up right right right`). Unifying Generate, Verify, and Repair in one checkpoint gives the exact same `flan-t5-base` architecture **4,000 spatially grounded examples** (`3,000` steps) with explicit coordinate supervision, immediately unlocking `63.3 / 61.7 / 48.3%` Direct G."
- **🔍 Deep Evidence:** We also caught and fixed a hidden `facebook/bart-base` default (`no_repeat_ngram_size=3`) that blocked legal repeated actions like `down down down down` by overriding it to `0` across all inference and pilot decoding.

### Q11. How did you keep total compute to 7.15 GPU-hours and achieve the latency numbers in Section 4?
- **⚡ 30-Second Answer:** "Five engineering choices tracked in our 143,915-record append-only ledger (`cost_ledger.jsonl`): (1) 1-checkpoint consolidation (`3×` fewer parameters than 3 M0 heads); (2) native SM 8.9 `bf16` on our instructor-approved RTX 4060 Ti 8GB (`4.80 GB` peak allocated VRAM, 0 OOM, 0 skipped updates, <9 min per 4k training); (3) `InitialGenCache` saving `16,260` redundant model calls (`0.344 GPU-h`, actual `7.1514` vs standalone-equivalent `7.4953 GPU-h`); (4) `0.026 ms` pure-stdlib CPU checks vs `349.1 ms` ST-CoT (`13,400×` faster); and (5) Round-1 early stopping under CPAT reducing mean calls (`1.84 → 1.81`) at only `+4.5 ms/example`."
- **🔍 Deep Evidence:** Update-40 zero-side-effect pilot callbacks verified throughput (`4.17–6.76` steps/s), memory margins, and zero silent truncation (`max 244 ≤ 384` input, `71 ≤ 128` target tokens) before committing full runs.

### Q12. If BFS solves a 6×6 grid exactly, what is the broader scientific takeaway of this work?
- **⚡ 30-Second Answer:** "BFS is an exact oracle for controlled measurement, not a deployment competitor. PPNL gives us a clean laboratory to ask whether a small autoregressive planner can actually *use* localized error feedback. Holding model weights, symbolic feedback, candidate pool, and repair budget strictly constant, prefix-action tabu masking unlocks **+11.7 to +13.3 pp** E2E (`+15.7 to +21.4 pp` controlled repair) that prompt-level feedback alone misses—suggesting that for broader agentic, code-repair, or tool-use settings where exact search is unavailable, enforcing *counterfactual prefix constraints* at decoding time is far more effective than repeating textual critique."
- **🔍 Deep Evidence:** Our negative probes also provide general lessons for small-model planning—for instance, Min-Turn BFS (`m3_aug_minturn_4k`) silently swapped a Row-First shortcut for a Column-First mirror shortcut (`41/60` exact Col-First matches, `0/21` `CF_fail` solved), underscoring why stratum-level diagnostics are essential.

---

## 4. Quick Pre-Presentation Rehearsal Checklist (10-Minute Slot)

- [ ] **Timed dry run #1:** Aim for **6:25 – 6:50** total (`Zihong ≤ 2:15`, `Yiyang ≤ 2:15`, `Kedao ≤ 2:15`), leaving **3:10 – 3:35** for Q&A.
- [ ] **Pointer rehearsal:** Verify zero crossed arms during the two handoffs (Zihong stands left, Yiyang steps to center-left → center-right at `3:20`, Kedao stands right).
- [ ] **Number recall anchor (5 numbers every speaker should know cold):**
  1. Primary E2E CPAT: **`76.7% / 75.0% / 63.3%`** (`96.7 / 96.7 / 88.3%` Feas, `0` regressions)
  2. Repetition collapse cured: **`72/76 → 0/76`** (`Grammar = +0.0 pp`, `Whole-path ≤ +1.7 pp`, `CPAT = +11.7–13.3 pp`)
  3. Collision blind spot: **`0/9`** across all 8 checkpoints (`Illegal 8–9/9`, `OOB 5–9/9`)
  4. One-step frontier: **`40/51 (78%)`** feasible failures, **`34/40 (85%)`** one step short (`→ 93.3 / 95.0 / 83.3%` diagnostic)
  5. Efficiency: **`+4.5 ms/ex`** (`134.6 → 139.1 ms`), **`2.81×`** faster than self-verify (`391.0 ms`), **`7.15 / 20 GPU-h`**
