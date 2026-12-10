# AIAA 4051 Project 6 — Oral Presentation Script & Judge Q&A Guide

- **Poster Title:** *Counterfactual Prefix-Action Tabu Decoding for Generate–Verify–Repair Grid Path Planning with Small Encoder–Decoder Models*
- **Presenters:** Zihong Zhu · Yiyang Cai · Kedao Feng (HKUST-GZ, AI Thrust)
- **Target Duration:** **2 min 35 sec** (~385 spoken words at a clear, unhurried academic pace of ~150 words/min; fits comfortably inside the 2–3 minute window).
- **Rubric Alignment (100 pts):** Participation (10) · Base Content (60: Background 20 / Solution 20 / Experiments 20) · Advanced Content (30: Baselines & Ablations 10 / Theory 10 / Case Studies 10).

---

## 1. Visual Pointer Flow (At-a-Glance Route Across the 56 cm × 86 cm Poster)

1. **`[0:00–0:25]` Top Banner & 4 KPI Badges → Section 2 (Top-Left):** Hook with the core failure modes & zero-leakage protocol.
2. **`[0:25–1:05]` Section 1 (Full-Width Fig. 1) → Section 3 (Mid-Left, Eqs. 1–2):** Explain unified multitask `Flan-T5-base`, `sample_mean`, and CPAT prefix-action tabu decoding.
3. **`[1:05–1:45]` Section 4 (Lower-Left, Fig. 2 & Table 1) → Section 5 (Bottom-Left, Fig. 3):** Present headline sealed-test results, 18/18 significant Bootstrap gains, and same-checkpoint ablation (`90.9–96.8% → 0%` repetition).
4. **`[1:45–2:15]` Section 6 (Top-Right, Fig. 4 & Bottlenecks) → Section 7 (Mid-Right, Fig. 5):** Highlight shortcut-breaking (`20/25` dense reorder), the `0/9` collision lookup bottleneck, and walk through 2 concrete $6\times 6$ case traces.
5. **`[2:15–2:35]` Section 8 (Lower-Right, Fig. 6) → Section 9 (Bottom-Right):** Close with Pareto efficiency (`7.15 GPU-h`, `2.81×` faster than self-verification) and key takeaways.

*(Optional 3-Speaker Split: Speaker 1 delivers Parts 1–2 `[0:00–1:05]`, Speaker 2 delivers Part 3 `[1:05–1:45]`, Speaker 3 delivers Parts 4–5 `[1:45–2:35]`.)*

---

## 2. Verbatim 2.5-Minute English Presentation Script

### `[0:00–0:25]` Hook, Motivation & Zero-Leakage Setup *(~65 words)*
> **[Gesture to Top Banner & 4 KPI Badges, then point to Section 2 (Top-Left)]**
>
> "Good afternoon! We investigate Generate–Verify–Repair grid path planning with sub-250M encoder–decoder models under a strict 4,000-example budget on the PPNL 6×6 benchmark.
>
> Small sequence-to-sequence planners fail in three specific ways: they memorize Row-First shortcuts, they repeat invalid plans verbatim up to 97% of the time during greedy repair, and neural self-verifiers miss obstacle collisions.
>
> To study this rigorously, we built an environment-isolated benchmark with zero overlap across 637 train, 60 dev, 60 ID, 60 double-error OOD, and 150 sealed dense environments, verified with zero AST mismatches against the official PPNL executor. On dev alone, `flan-t5-base` won formal selection over `flan-t5-small` and `bart-base`."

### `[0:25–1:05]` Unified Architecture, `sample_mean`, & CPAT Theory *(~100 words)*
> **[Sweep horizontally across Section 1 (Fig. 1), then point to Section 3 Eqs. (1)–(2)]**
>
> "Rather than training three separate per-task checkpoints, we unify Generate, Indexed State-Tracking Chain-of-Thought Verify, and Coordinate-Grounded Repair into one 247.6M `flan-t5-base` checkpoint—cutting parameters by 3×.
>
> Two design choices make this work. First, in Equation 1, `sample_mean` loss prevents 33-token verification traces from drowning 6-token planning gradients. Second, to eliminate repetition collapse without changing weights, we propose **Counterfactual Prefix-Action Tabu—CPAT**—shown in Equation 2.
>
> Given a symbolic failure at step $t$, CPAT compiles an exact prefix-level tabu edge—banning action $a_t$ after prefix $a_{1:t-1}$, or banning `EOS` for `goal_not_reached`—inside a SentencePiece prefix trie over up to two rounds. Valid early stopping and candidate-pool protection guarantee zero regressions. Crucially, we strictly isolate our symbolic E Panel from a zero-executor S Panel using `forbid_online_executor()`."

### `[1:05–1:45]` Sealed-Test Results & Same-Checkpoint Ablation *(~100 words)*
> **[Point to Section 4 (Fig. 2, Table 1, Teal Bootstrap Card), then move down to Section 5 (Fig. 3)]**
>
> "On the single-shot sealed test sets, per-task M0 `flan-t5-base` collapses to 0%, whereas our primary unified model with CPAT reaches **76.7%, 75.0%, and 63.3% End-to-End Success** across `test_id`, `test_ood`, and sealed `test_dense`, with **88 to 97% feasibility** and **zero regressions**—beating the Row-First heuristic on every split. All 18 within-arm clustered Bootstrap confidence intervals are strictly above zero, and Round 2 rescues 15 additional double-error OOD plans.
>
> Figure 3 proves why CPAT works on the exact same weights: 4-action grammar masking adds zero gain, and whole-path banning adds at most 1.7 points because the model still repeats the colliding prefix. Only prefix-step CPAT cuts Round-1 verbatim repetition from **91–97% down to 0%**."

### `[1:45–2:15]` De-Shortcutting, Mechanistic Bottlenecks & Case Studies *(~80 words)*
> **[Shift to Right Column: Section 6 (Fig. 4 & Red/Blue Cards), then Section 7 (Fig. 5)]**
>
> "Figure 4 exposes Row-First memorization: standard training solves only 1 of 25 dense reorder tasks directly. Breaking this shortcut with random-BFS stratified training (`aug_noswap_4k`) plus CPAT reaches **80.0% OOD** and **71.7% dense E2E**, solving **20 of 25** dense reorder cases.
>
> Meanwhile, our isolated S Panel stalls near Direct Generation because every checkpoint scores **0 out of 9** on collision localization. As shown in Case (d) of Figure 5, ST-CoT computes the exact colliding coordinate `2:3,4` yet fails unordered obstacle-set membership lookup. In contrast, Cases (a) through (c) show CPAT solving true detours, double-error OOD plans, and 10-obstacle dense corridors in two rounds."

### `[2:15–2:35]` Computational Efficiency & Closing Takeaway *(~45 words)*
> **[Point to Section 8 (Fig. 6 & Ledger Card), finish at Section 9]**
>
> "Finally, Figure 6 shows our Pareto dominance: CPAT adds just **4.5 milliseconds per example** over greedy repair, runs **2.81× faster** than neural self-verification, and our entire project completed in **7.15 actual GPU-hours** on a single 8 GB RTX 4060 Ti with zero OOMs.
>
> Thank you—we welcome your questions!"

---

## 3. High-Frequency Judge & Professor Q&A Bank (8 Core Probes)

### Q1. Why do `E_grammar` (+0.00 pp) and `E_wholepath_ban` (+0–1.67 pp) fail while `E_cpat` jumps +11.7 to +31.7 pp on the exact same checkpoint?
> **Concise Answer:**
> "Because the failure mode isn't invalid syntax—it's **prefix-level exact-repetition collapse**. Under greedy repair, the model already emits legal 4-action tokens, so grammar masking changes nothing (`+0.00 pp`). Under whole-path banning, the model only has to diverge at the very last token, so it repeats the entire colliding prefix and tweaks a trailing step *after* the crash already happened. CPAT surgically bans the specific failing action $a_t$ immediately after prefix $a_{1:t-1}$ (or `EOS` for `goal_not_reached`), forcing counterfactual branching at or before the failure point and cutting Round-1 repetition from 90.9–96.8% to **0%**."

### Q2. Why does neural self-verification (S Panel) stall near Direct $G$ even though its Verify Macro-F1 reaches 72%–90%?
> **Concise Answer:**
> "Our failure-type disaggregation pinpoints an **obstacle-set membership bottleneck**. ST-CoT achieves 8–9/9 localization on `illegal_action` and up to 9/9 on `out_of_bounds`, because checking whether $r$ or $c$ leaves $[0,5]$ is a simple local scalar comparison. However, **all 8 checkpoints score 0/9 on `collision` localization** with 4–9/9 false accepts. As Case (d) shows, the model tracks the exact colliding coordinate `2:3,4` accurately, yet fails to cross-attend and verify exact tuple membership against the unordered obstacle list in the prompt. Because failed initial generations mostly collide, the self-verifier falsely accepts them and early-stops before repair can run."

### Q3. Isn't using a symbolic executor in the E Panel "cheating" or leaking the ground-truth answer?
> **Concise Answer:**
> "Not at all—and we strictly distinguish the two paradigms. Our symbolic executor never runs BFS, never reveals a shortest path, and never suggests a correct move; it is purely a deterministic forward dynamics simulator (an LLM-Modulo critic) that checks whether the model's proposed actions hit a wall or reach the goal. To answer RQ2 cleanly without conflation, we strictly isolate the zero-executor S Panel inside a runtime guard `forbid_online_executor()` that raises an exception on any online executor call, enforces empty hard bans, and never uses candidate pools or offline post-processing."

### Q4. How do you guarantee zero test leakage and strict compliance with the 4,000-example training budget?
> **Concise Answer:**
> "Three safeguards enforce zero leakage: (1) all splits are partitioned by 64-character `env_hash` with strictly zero pairwise environment overlap (`637/60/60/60 + 150` dense); (2) all tuning and stop-loss probes run exclusively on `train_sub → inner_val`, while full `train` runs use `eval_split=None` so `dev` is touched once for primary selection; and (3) `test_dense` remains physically unread until Step 5 atomic creation of `sealed_test_opened.lock` (`O_CREAT|O_EXCL`) after locking all 8 checkpoints by SHA-256 hash. For data budget, every single arm uses $\le 4{,}000$ records, and following TA guidance we also evaluated a strict 2k pair (`m3_std_2k` + `m3_aug_noswap_2k`) summing to exactly 4,000 raw / 3,988 unique records."

### Q5. Why did `sample_mean` outperform `token_mean` on closed-loop planning while scoring lower on Verify Macro-F1?
> **Concise Answer:**
> "It's a clean gradient-allocation trade-off caused by target length asymmetry. ST-CoT verification outputs average ~33 tokens versus ~6 tokens for Generate and Repair plans. Under standard `token_mean` cross-entropy, roughly 80% of the batch's token-level gradient goes to Verify—boosting Verify F1 to 82–90% (`0/35` valid FP) at the direct cost of −5.0 to −11.7 pp on End-to-End planning and −7.1 to −8.6 pp on Controlled Repair. Normalizing loss per example via `sample_mean` gives every task instance equal optimization weight, maximizing closed-loop navigation."

### Q6. Are the `m3_aug_noswap_4k` improvements over `m3_std_sample_mean` statistically significant?
> **Concise Answer:**
> "We are very careful about statistical discipline here. All **18 within-arm CPAT comparisons** for `m3_std_sample_mean` have 95% `env_hash`-clustered Bootstrap CIs strictly above zero (`B=2,000`), as do the gains over matched M0 baselines. Between `aug_noswap_4k` and `std_sample_mean`, however, cross-arm 95% CIs span zero at $N=60/70$—for example, `+8.33 [-6.67, +23.33]` pp on `test_dense` E2E. Therefore, we report the 80.0% OOD and 71.7% dense peaks strictly as **mechanistically consistent effect-size gains**, strongly corroborated by breaking Row-First imitation (`56/60 → 13/60` on dense) and solving `20/25` vs. `8/25` `RF_fail_reorder` tasks."

### Q7. What are the remaining failure modes and limitations of your approach?
> **Concise Answer:**
> "Two main frontiers remain. First, although CPAT raises E2E feasibility to 88.3–98.3%, most residual errors are feasible `goal_not_reached` plans stopping just 1 cell short: our offline diagnostic `+1-step` bound (`dist=1`) reaches **93.3% / 95.0% / 83.3%**, showing that 1-step terminal distance counting is the dominant remaining gap. Second, true multi-turn detours (`RF_fail_detour`) on dense grids remain hard (`1/6` solved on `test_dense`), and single-seed $N=60/70$ evaluation limits cross-arm statistical power. Future work could add explicit 2D positional encodings or lightweight symbolic lookup heads to resolve obstacle-set blindness without an external executor."

### Q8. How did you keep total compute to 7.15 GPU-hours on a single 8 GB GPU and make CPAT 2.81× faster than self-verification?
> **Concise Answer:**
> "Five deliberate efficiency choices—all tracked in a single append-only ledger (`cost_ledger.jsonl`, 143,915 records): (1) unified single-checkpoint consolidation (`3×` smaller than M0); (2) native SM 8.9 `bf16` on our instructor-approved RTX 4060 Ti 8GB (peak 4.80/5.60 GB VRAM, 0 OOM, 0 skipped updates, under 9 min per 4k run); (3) `InitialGenCache` sharing initial $G$ across all 7 decoding arms, saving **16,260 calls** (`0.3439 GPU-h`); (4) pure-stdlib CPU verification taking `0.026 ms/call` vs. `349.1 ms/call` for autoregressive ST-CoT (`13,400×` faster); and (5) CPAT's prefix trie adding only `+4.5 ms/ex` over greedy while *reducing* mean calls (`1.84 → 1.81`) through earlier Round-1 valid stops."
