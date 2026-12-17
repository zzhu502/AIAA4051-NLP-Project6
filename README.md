# AIAA 4051 NLP Project 6 — Decoupled 2D-Grounded Generate–Verify–Repair (GVR) for Grid Path Planning

> **Course:** AIAA 4051 Natural Language Processing · HKUST (Guangzhou)
> **Authors:** Zihong Zhu (`50026640`) · Yiyang Cai (`50026949`) · Kedao Feng (`50026030`) *(Equal contribution: 33.3% each)*
> **Frozen Evaluation Anchor:** Production commit `e73a533` (tag `gate4-eval-frozen`, `code_manifest_sha256`: `8c638ceb6125...`; current HEAD preserves **100% AST identity** on all 9 production files & byte-identical `configs/v3.json`, verified by `reproduce.py --audit-all --strict`)
> **Quality & Efficiency:** `45/45` offline pytest PASS (`0` lines `> 120` chars repo-wide) · Cumulative Compute: **`~8.56 / 20.0 GPU-h`** (`7.15h` Stage-1 prototype + `1.41h` Stage-2 decoupled architecture & 16-job sealed eval across `84` ledger entries on instructor-approved `1× RTX 4060 Ti 8GB`, native `bf16`) · Gate 4 Peak VRAM: **`1.35 GiB` alloc / `1.78 GiB` res**

---

## 1. Project Overview & Two-Stage Engineering Progression

This repository implements a compact **Generate–Verify–Repair (GVR)** framework (`~333M` total parameters, zero hardcoded map-physics rules in neural decoding) for **PPNL Single-Goal Grid Path Planning**. All final Stage-2 checkpoints are trained from fresh pinned HuggingFace backbones under `≤ 4,000` Stage-2 training examples (`3,920` formal / `4,000` 27-run union), `≤ 3.0` epochs, and `≤ 20.0 GPU-h` cumulative project compute (including the full `7.15 GPU-h` Stage-1 prototype):

1. **Stage 1 — Core Infrastructure & Unified Multitask Prototype (`7.15 GPU-h`, preserved in Git branch `rebuild-main` / tag `stage1-unified`):**
   Established the five foundational systems primitives reused throughout the project (strict 1-based executor with upstream AST parity, `forbid_online_executor()` zero-leakage guard, subword prefix-trie CPAT decoding, cluster-Bootstrap evaluator, and single append-only compute ledger) and studied single-checkpoint multitask Seq2Seq (`Flan-T5-base` + ST-CoT). Structural training-set audits and `dev` diagnostics revealed `17.7%` D4 layout symmetry (`656 → 540`), `49.9%` delayed-collision prefix lock-in, ST-CoT latency/shortcut bottlenecks (`391 ms/ex`), and `7×7` numeric extrapolation collapse (`|d|=6`).
2. **Stage 2 — Decoupled 2D-Grounded GVR, Ablation & Frozen Sealed Evaluation (`1.41 GPU-h`):**
   Consolidated the codebase into 8 clean modules (`v3/` + `run_v3.py`) with strict D4-canonical environment isolation (`0` overlap across all 6 splits), decoupling planning and verification into:
   - **`SpatialPlanner` (`google-t5/t5-base`, `~223M`, `dev`-selected over `Flan-T5-base` and `BART-base`):** Digit-free unary spatial displacement (**`alpha_unary`**, `max_length=512`, `2,600 G + 400 R`) eliminating unseen-digit collapse on `7×7`.
   - **`GroundedSurvivalVerifier` (Encoder-Only `google-t5/t5-base`, `~110M`, `10.4–10.7 ms/ex`):** `9×9` wall-framed canvas (`W O B S G |`) + learned **`3×3` Shift-Attention (2D-NTM)** (`F.unfold + torch.bmm`, zero hardcoded `MOVES`) + FP32-locked **Factorized Survival-Hazard (`3L+2`)** + **Step-to-Cell grounding supervision (`cell_lambda=1.0`)**, trained on `920` pure 4-edit single-error V samples (`0` Swap invalid, dev-calibrated `T=1.0000`).
   - **Multi-Scale Adaptive CPAT + Reciprocal Planning (`v3_multiscale`):** Adaptive `Global / Step-k / Rewind` branching, `no_backtrack` on repair candidates, and zero-online-executor **Arm S** strictly enforced by `forbid_online_executor()`.

See [docs/architecture_evolution.md](docs/architecture_evolution.md) for the complete technical progression, disclosures, and error analysis.

---

## 2. Official Gate 4 Sealed Evaluation Results (`16/16 ok`, Independently Audited)

All 9 checkpoints were frozen in [artifacts/v3/freeze_manifest.json](artifacts/v3/freeze_manifest.json) prior to a single atomic `O_CREAT|O_EXCL` unlock ([sealed_test_opened.lock](artifacts/v3/sealed_test_opened.lock)). All rates in `%`; `Valid FR` = Valid False Reject Rate; `Inv FA` = Invalid False Accept Rate.

| System (`search_protocol`) | Split | Direct G (SR / Feas / Opt) | Arm E (SR / Opt / Reg / ms) | **Arm S Zero-Exec** (SR / Opt / Orc / Reg / ms) | **Verify** (F1 / Valid FR / Inv FA / Joint / ms) | Ctrl Repair (SR / Feas / Opt) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`primary_full`** (`v3_multiscale`) | **`test_id`** | **`81.7` / `81.7` / `81.7`** | **`98.3`** / `90.0` / `0` / `111.9` | **`98.3`** / `90.0` / `98.3` / `0` / `132.8` | **`100.0`** / `0.0` / `0.0` / **`100.0`** / `10.4` | **`98.3`** / `98.3` / `96.7` |
| **`primary_full`** (`v3_multiscale`) | **`test_ood`** | `76.7` / `76.7` / `76.7` | **`96.7`** / `83.3` / `0` / `140.5` | **`96.7`** / `83.3` / `96.7` / `0` / `160.2` | **`100.0`** / `0.0` / `0.0` / **`100.0`** / `10.6` | **`98.3`** / `98.3` / `96.7` |
| **`primary_full`** (`v3_multiscale`) | **`test_dense`** | `56.7` / `56.7` / `56.7` | **`85.0`** / `80.0` / `0` / `227.7` | **`85.0`** / `80.0` / `85.0` / `0` / `264.3` | **`100.0`** / `0.0` / `0.0` / **`100.0`** / `10.6` | **`86.7`** / `88.3` / `86.7` |
| **`primary_full`** (`v3_multiscale`) | **`test_7x7`** | **`80.0` / `81.7` / `80.0`** | **`100.0`** / `90.0` / `0` / `108.8` | **`100.0`** / `90.0` / `100.0` / `0` / `124.0` | **`100.0`** / `0.0` / `0.0` / **`100.0`** / `10.7` | **`100.0`** / `100.0` / `100.0` |
| `primary_ablation` (`cell_lambda=0`) | `test_id` | `81.7` / `81.7` / `81.7` | `98.3` / `90.0` / `0` / `114.4` | `81.7` / `81.7` / `95.0` / `0` / `502.7` | `58.3` / `0.0` / `72.5` / `27.5` / `10.5` | `98.3` / `98.3` / `96.7` |
| `primary_ablation` (`cell_lambda=0`) | `test_ood` | `76.7` / `76.7` / `76.7` | `96.7` / `83.3` / `0` / `139.3` | `73.3` / `71.7` / `96.7` / `2` / `522.1` | `61.9` / `0.0` / `67.5` / `27.5` / `10.5` | `98.3` / `98.3` / `96.7` |
| `primary_ablation` (`cell_lambda=0`) | `test_dense` | `56.7` / `56.7` / `56.7` | `85.0` / `80.0` / `0` / `225.5` | `56.7` / `56.7` / `71.7` / `0` / `498.4` | `58.3` / `0.0` / `72.5` / `27.5` / `10.4` | `86.7` / `88.3` / `86.7` |
| `primary_ablation` (`cell_lambda=0`) | `test_7x7` | `80.0` / `81.7` / `80.0` | `100.0` / `90.0` / `0` / `113.0` | `80.0` / `80.0` / `95.0` / `0` / `544.7` | `60.1` / `0.0` / `70.0` / `30.0` / `10.6` | `100.0` / `100.0` / `100.0` |
| `e1_t5_base` (`legacy_e1`) | `test_id` | `61.7` / `61.7` / `61.7` | `86.7` / `83.3` / `0` / `134.0` | `61.7` / `61.7` / `61.7` / `0` / `212.4` | `58.3` / `0.0` / `72.5` / `27.5` / `7.3` | `93.3` / `95.0` / `93.3` |
| `e1_t5_base` (`legacy_e1`) | `test_ood` | `63.3` / `63.3` / `63.3` | `91.7` / `76.7` / `0` / `133.8` | `63.3` / `63.3` / `63.3` / `0` / `214.1` | `60.9` / `2.5` / `67.5` / `27.5` / `7.2` | `95.0` / `96.7` / `95.0` |
| `e1_t5_base` (`legacy_e1`) | `test_dense` | `36.7` / `36.7` / `36.7` | `75.0` / `68.3` / `0` / `176.5` | `36.7` / `36.7` / `36.7` / `0` / `202.1` | `58.3` / `0.0` / `72.5` / `27.5` / `7.6` | `76.7` / `86.7` / `71.7` |
| `e1_t5_base` (`legacy_e1`) | `test_7x7` | `66.7` / `71.7` / `66.7` | `86.7` / `80.0` / `0` / `127.6` | `66.7` / `66.7` / `66.7` / `0` / `217.1` | `60.1` / `0.0` / `70.0` / `30.0` / `7.7` | `85.0` / `96.7` / `85.0` |
| `e1_flan_t5_base` (`legacy_e1`) | `test_id` | `58.3` / `58.3` / `58.3` | `88.3` / `86.7` / `0` / `136.1` | `58.3` / `58.3` / `58.3` / `0` / `231.7` | `58.3` / `0.0` / `72.5` / `27.5` / `8.5` | `95.0` / `96.7` / `95.0` |
| `e1_flan_t5_base` (`legacy_e1`) | `test_ood` | `63.3` / `63.3` / `63.3` | `91.7` / `76.7` / `0` / `149.1` | `63.3` / `63.3` / `63.3` / `0` / `236.9` | `61.9` / `0.0` / `67.5` / `27.5` / `8.4` | `96.7` / `100.0` / `95.0` |
| `e1_bart_base` (`legacy_e1`) | `test_id` | `58.3` / `58.3` / `58.3` | `81.7` / `80.0` / `0` / `58.4` | `58.3` / `58.3` / `58.3` / `0` / `91.0` | `58.3` / `0.0` / `72.5` / `27.5` / `3.7` | `91.7` / `98.3` / `91.7` |
| `e1_bart_base` (`legacy_e1`) | `test_ood` | `63.3` / `63.3` / `63.3` | `78.3` / `73.3` / `0` / `67.7` | `63.3` / `63.3` / `63.3` / `0` / `98.3` | `60.1` / `0.0` / `70.0` / `25.0` / `3.3` | `91.7` / `98.3` / `91.7` |

- **Statistical Significance (`Arm S`, D4-Clustered Paired Bootstrap `n=60`, `seed=42`, exact McNemar `p < 0.002`, max exact `0.001953`):**
  - `Full − Ablation`: `ID +16.67pp [+8.33, +26.67]` *(frozen)* · `OOD +23.33pp [+13.33, +33.33]` · `Dense +28.33pp [+16.67, +40.00]` · `7×7 +20.00pp [+10.00, +31.67]`.
  - `Full − E1 T5`: `ID +36.67pp [+25.00, +48.33]` · `OOD +33.33pp [+21.67, +45.00]` · `Dense +48.33pp [+35.00, +61.67]` · `7×7 +33.33pp [+23.33, +45.00]`.
- **Key Highlights:** Zero-executor `Arm S` rescues `51` failed tasks (`177/240 → 228/240`, `0` regressions, `0` selection loss), cuts latency `3.04×` vs ungrounded ablation (`170.3 ms` vs `517.0 ms`), solves **`5/5` unseen `|d|=6` tasks** and **`31/31` new `row/col=6` tasks** zero-shot on `7×7`, and cleanly separates `228/228` valid candidates (`P ≥ 0.9995`, min `0.999539`) from `248/248` invalid candidates (`P ≤ 8.4e-5`), including **`104/104` real same-displacement collisions**. Separate executor-guided controlled repair (`Arm E`) solves `59/60` double-error OOD plans (`98.3%`).

---

## 3. Setup, Weight Download & One-Command Reproduction

> **Model Checkpoints (`checkpoint.pt`):** Because individual `.pt` checkpoints are `313–945 MB` (above GitHub's `100 MB` Git blob limit), all **9 frozen Gate 4 checkpoints** + `SHA256SUMS.txt` are hosted on **GitHub Releases** ([`v3.0-gate4-weights`](https://github.com/zzhu502/AIAA4051-NLP-Project6/releases/tag/v3.0-gate4-weights)) and downloaded/SHA-256-verified with one command below.

```bash
# 0. Install Python dependencies (Python >= 3.10)
pip install -r requirements.txt

# 1. Run full offline regression suite (45/45 PASS in ~7s, zero GPU, zero weights needed)
pytest tests_v3 -v

# 2. Download frozen checkpoints from GitHub Release (auto-verifies SHA-256 against freeze_manifest.json)
python reproduce.py --download-weights primary   # 2 Primary Full checkpoints (~1.27 GB, for live demos)
# python reproduce.py --download-weights all     # All 9 frozen checkpoints (~5.18 GB, for 9/9 strict audit)

# 3. Pure-CPU complete read-only Gate 4 audit (~2s, zero GPU, zero disk writes):
#    Verifies e73a533 AST identity, lock & checkpoint SHA-256, dev primary selection,
#    27-run Stage-2 4,000-union registry, 15/15 zero D4 overlap, recursive <1e-12 re-scoring
#    of all 16 frozen jobs (5,120 predictions), 8 Bootstraps, 104 same-disp collisions,
#    12 residual failures, and the 84-entry compute ledger (add --strict to require 9/9 local weights).
python reproduce.py --audit-all

# 4. Pure-CPU single-case trace inspector (<0.2s, zero GPU, zero weights needed):
python reproduce.py --trace --run-id sealed_primary_full_test_ood --sample-id test_ood_r_015 --arm ctrl_repair

# 5. Live interpretable inference walkthrough on real frozen weights (CPU or GPU, ~10s on CPU):
#    Verifies checkpoint SHA-256 -> displays alpha_unary prompt -> Direct G -> 2D-NTM cell trace -> Arm S repair
#    and asserts 100% action-for-action match against frozen predictions.jsonl.
python reproduce.py --demo-case test_7x7
```

---

## 4. Clean Repository Layout & Code Map

```text
NLP_Project6/
├── README.md                        # Project overview, official Gate 4 scoreboard & verification commands
├── requirements.txt                 # Python minimum version bounds (mirrors pyproject.toml)
├── pyproject.toml                   # Package & pytest configuration
├── reproduce.py                     # 1-command weight fetcher, read-only full audit, case tracer & live demo
├── run_v3.py                        # Declarative CLI for data build, pilot, training, dev eval, & test-once
├── v3/                              # Core 8-module package (PEP8 <= 120 chars, Chinese comments, AST === e73a533)
│   ├── grid.py                      # 1-based strict executor, forbid_online_executor(), D4 hash, upstream AST parity
│   ├── data.py                      # D4 split, 4k union registry, non-degenerate 2-err builder, O_CREAT|O_EXCL lock
│   ├── prompts.py                   # alpha_unary digit-free spatial frame & 9x9 W O B S G | canvas + span checks
│   ├── model.py                     # SpatialPlanner + Encoder-Only 2D-NTM GroundedSurvivalVerifier (3L+2)
│   ├── cpat.py                      # Stateless prefix-trie Multi-Scale CPAT (hard ban, soft tabu, no_backtrack)
│   ├── engine.py                    # bf16 exact-GA trainer, T>=1 calibration, isolated Arm E & Arm S pipelines
│   └── eval.py                      # sample_id scorer, anti-shortcut & ECE metrics, D4 Bootstrap, ComputeLedger
├── configs/v3.json                  # Declarative experiment configuration & pinned HuggingFace revisions
├── tests_v3/                        # 45 modular behavioral offline tests (0 lines > 120 chars, zero sealed contact)
├── artifacts/v3/                    # Frozen manifests, cost_ledger.jsonl, data splits & 16 sealed summaries/preds
│                                    # (9 frozen checkpoint.pt files hosted on GitHub Release v3.0-gate4-weights)
├── docs/architecture_evolution.md   # Technical progression, audit disclosures, & residual error analysis
├── report/                          # Final 13-page course report (10-page main body + 3-page refs/appendix)
└── poster/                          # Final 56x86cm course poster (LaTeX + pure-vector TikZ + poster.pdf)
```

### Formal Frozen Systems vs. Exploratory Runs Index

`artifacts/v3/runs/` preserves full audit provenance for all `74` Stage-2 runs; the **5 formal frozen systems (`9` checkpoints, `16` sealed evaluation jobs)** reported in the main tables are pinned exclusively in [artifacts/v3/freeze_manifest.json](artifacts/v3/freeze_manifest.json):

| Frozen System Tag | Role | Planner Checkpoint (`configs/v3.json`) | Verifier Checkpoint (`configs/v3.json`) | Sealed Runs (`artifacts/v3/runs/`) |
| :--- | :--- | :--- | :--- | :--- |
| **`primary_full`** | Proposed System | `p_alpha_unary_400r` (`e3_alpha_unary_400r`) | `e4_v2_ntm` (`e4_v2_survival_full`, $\lambda_{\text{cell}}=1$) | `sealed_primary_full_{test_id,test_ood,test_dense,test_7x7}` |
| `primary_ablation` | Single-Factor Ablation | `p_alpha_unary_400r` *(identical)* | `abl_v_no_ground` (`ablation_no_grounding`, $\lambda_{\text{cell}}=0$) | `sealed_primary_ablation_{test_id,test_ood,test_dense,test_7x7}` |
| `e1_t5_base` | Dev-Selected Baseline | `e1_p_t5` (`e1_t5_base`) | `e1_v_t5` (`e1_t5_linear`) | `sealed_e1_t5_base_{test_id,test_ood,test_dense,test_7x7}` |
| `e1_flan_t5_base` | Matched Baseline | `e1_p_flan` (`e1_flan_t5_base`) | `e1_v_flan` (`e1_flan_linear`) | `sealed_e1_flan_t5_base_{test_id,test_ood}` |
| `e1_bart_base` | Matched Baseline | `e1_p_bart` (`e1_bart_base`) | `e1_v_bart` (`e1_bart_linear`) | `sealed_e1_bart_base_{test_id,test_ood}` |

*(All other `e2_*`, `e3_*`, `e4_*`, `e5_*`, `oof_*`, and `abl_p_no_ground` directories are Stage-2 `dev`/OOF exploratory runs retained strictly for provenance.)*

### Paper-to-Code Traceability Map

| Method / Metric / Contract | Exact Implementation |
| :--- | :--- |
| Strict 1-based executor & `forbid_online_executor()` | [v3/grid.py](v3/grid.py) (`execute`, `forbid_online_executor`, `audit_upstream_parity`) |
| D4 8-symmetry canonicalization & `O_CREAT\|O_EXCL` atomic lock | [v3/grid.py](v3/grid.py) (`compute_d4_canonical_env_hash`), [v3/data.py](v3/data.py) (`acquire_sealed_test_lock`) |
| `4,000` cross-run union guard & reference-relative 2-error filter | [v3/data.py](v3/data.py) (`audit_and_register_training_run`, `propose_double_error`) |
| Digit-free `alpha_unary` (`512` limit) & `9×9` canvas spans | [v3/prompts.py](v3/prompts.py) (`render_alpha_unary`, `render_beta_canvas`, `encode_prompt_with_spans`) |
| Learned 2D-NTM `3×3` Shift-Attention & Survival-Hazard `3L+2` | [v3/model.py](v3/model.py) (`GroundedSurvivalVerifier.forward`, `factorized_survival_log_probs`) |
| Exact chunk-denominator GA & Step-to-Cell loss (`cell_lambda`) | [v3/model.py](v3/model.py) (`compute_verifier_chunk_denominators`, `compute_loss`), [v3/engine.py](v3/engine.py) (`run_training_loop`) |
| Stateless Multi-Scale CPAT, `no_backtrack`, & Arm E/S isolation | [v3/cpat.py](v3/cpat.py) (`StatelessCPATLogitsProcessor`, `plan_branch_prefixes`), [v3/engine.py](v3/engine.py) (`run_arm_e_one`, `run_arm_s_one`) |
| D4-clustered Bootstrap & cumulative `8.56 / 20.0 GPU-h` ledger | [v3/eval.py](v3/eval.py) (`cluster_paired_bootstrap`, `ComputeLedger`) |
