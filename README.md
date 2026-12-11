# AIAA 4051 NLP Project 6 — Counterfactual Prefix-Action Tabu (CPAT) Decoding for Small-LM Grid Path Planning

> **Standalone Single-Track Release (`rebuild-main`, anchored at sealed freeze `266b5245f7cb`)** · **Private Team Repository**
> **Authors:** Zihong Zhu (`50026640`, `zzhu502@connect.hkust-gz.edu.cn`) · Yiyang Cai (`50026949`, `ycai514@connect.hkust-gz.edu.cn`) · Kedao Feng (`50026030`, `kfeng005@connect.hkust-gz.edu.cn`) — AI Thrust, Information Hub, HKUST (Guangzhou) *(Equal contribution: 33.3% each)*
> **Regression Suite:** `20 passed, 0 failed, 0 skipped` · **Total Accountable GPU Spend:** `7.1514 actual GPU-h` (`7.4953 standalone-equiv GPU-h`, `35.8%` of 20 GPU-h cap on 1× RTX 4060 Ti 8GB; Peak VRAM `4.80 / 5.60 GB`, `0` OOM)

This repository contains the complete refactored single-track source code (`src/p6_core/` pure-stdlib + `src/p6_models/`), audited frozen datasets, complete per-sample sealed-test prediction logs, compressed full compute ledger, final deliverables (LaTeX Report PDF, 56×86 cm Print Poster PDF & editable PowerPoint PPTX, 6–7 min Oral Script + 12-question Q&A guide), and all **14 formal trained model checkpoints** (hosted in Release [`v2.0-rebuild-weights`](https://github.com/zzhu502/AIAA4051-NLP-Project6/releases/tag/v2.0-rebuild-weights)).

---

## 1. Headline Sealed-Test Results (`flan-t5-base`, 247.6M, `<= 4,000` Train Examples)

Primary backbone selected formally on `dev` alone (`Score_dev = 0.288268` vs `flan-t5-small` `0.282442` and `bart-base` `0.277497`), evaluated once across zero-overlap `test_id` (`60` envs), `test_ood` (`60` double-error envs), and sealed high-obstacle `test_dense` (`150` envs):

| Model / Decoding Arm | `test_id` E2E SR / Feas | `test_ood` E2E SR / Feas | `test_dense` E2E SR / Feas | Ctrl Repair `K=2` SR (ID / OOD / Dense) |
| :--- | :---: | :---: | :---: | :---: |
| `m3_std_sample_mean` — Direct `G` | `63.33%` / `66.67%` | `61.67%` / `63.33%` | `48.33%` / `48.33%` | — |
| `m3_std_sample_mean` — `E_greedy` | `63.33%` / `68.33%` | `63.33%` / `65.00%` | `50.00%` / `50.00%` | `58.57%` / `52.86%` / `55.71%` |
| `m3_std_sample_mean` — `S_s_greedy` (0 online exec) | `65.00%` / `68.33%` | `63.33%` / `65.00%` | `48.33%` / `48.33%` | `22.86%` / `21.43%` / `35.71%` |
| **`m3_std_sample_mean` — `E_cpat` (Primary Std)** | **`76.67%` / `96.67%`** | **`75.00%` / `96.67%`** | **`63.33%` / `88.33%`** | **`80.00%` / `68.57%` / `74.29%`** |
| **`m3_aug_noswap_4k` — `E_cpat` (Shortcut-Breaking)** | **`75.00%` / `95.00%`** | **`80.00%` / `98.33%`** | **`71.67%` / `93.33%`** | **`70.00%` / `65.71%` / `78.57%`** |

- Eliminates Round-1 exact-repetition collapse (`90.9%–96.8% -> 0%`), achieves `0` regressions on `K=1 -> K=2` transitions, and yields statistically significant `env_hash`-clustered paired Bootstrap gains (`95%` CI strictly `> 0`) across all `18/18` within-arm comparisons.
- Inference latency: `E_cpat` runs at `139.1 ms/example` (`+4.5 ms` over `E_greedy`, `2.81x` faster than self-verification).

---

## 2. Quick Start & Restoring Model Weights / Ledger

> **Private Repository Access**: Authenticate via GitHub CLI (`gh auth login`, recommended) or export `GITHUB_TOKEN` before downloading Release assets.

```bash
gh auth login
gh repo clone zzhu502/AIAA4051-NLP-Project6
cd AIAA4051-NLP-Project6
```

### Restore Compressed Ledger & Trained Model Checkpoints (`v2.0-rebuild-weights`)

Because GitHub enforces a `100 MB` single-file Git limit, `artifacts/runs/cost_ledger.jsonl` (`89 MB` raw) is stored in Git as `artifacts/runs/cost_ledger.jsonl.gz` (`2.9 MB`), and all **14 formal trained `final_model/` checkpoints** (`~9.83 GiB` total) are hosted in Release [`v2.0-rebuild-weights`](https://github.com/zzhu502/AIAA4051-NLP-Project6/releases/tag/v2.0-rebuild-weights) across 7 `< 2 GiB` archives with `SHA256SUMS.txt`:

```bash
# Pure offline (0 network): restore artifacts/runs/cost_ledger.jsonl from .gz
bash scripts/download_weights.sh ledger

# Recommended (~3.70 GiB): restore the 4 flagship M3 checkpoints + cost ledger
bash scripts/download_weights.sh core

# All 5 M3 multitask checkpoints (~4.62 GiB) + cost ledger
bash scripts/download_weights.sh m3

# All 9 M0 per-task baseline checkpoints (~5.21 GiB) + cost ledger
bash scripts/download_weights.sh m0

# Full (~9.83 GiB): restore ALL 14 formal trained checkpoints + cost ledger
bash scripts/download_weights.sh all

# Review Only (~2 MB): download standalone Report/Poster/PPTX/Tables bundle
bash scripts/download_weights.sh review
```

### Release Weight Inventory (`v2.0-rebuild-weights`, 14/14 Formal Models)

| Release Asset | Models Included (Checkpoint Hash Prefix) | Size |
| :--- | :--- | :---: |
| `weights_01_m3_primary_std.zip` | **`m3_std_sample_mean`** (`ff449ffc8bc3`, Primary) + `m3_std_stcot` (`212bd39d10db`) | `~1.85 GiB` |
| `weights_02_m3_aug_and_2k_part1.zip` | **`m3_aug_noswap_4k`** (`9c0e981020b0`, Best OOD/Dense) + `m3_aug_noswap_2k` (`ee2497e76d1e`) | `~1.85 GiB` |
| `weights_03_m3_std_2k.zip` | `m3_std_2k` (`b0ab5e913e0e`, 2k Budget Ablation) | `~0.92 GiB` |
| `weights_04_m0_flan_t5_base_part1.zip` | `dev/m0_flan_t5_base` `train_generate` + `train_verify` (2 models) | `~1.85 GiB` |
| `weights_05_m0_flan_t5_base_part2.zip` | `dev/m0_flan_t5_base` `train_repair` (1 model) | `~0.92 GiB` |
| `weights_06_m0_bart_base.zip` | `dev/m0_bart_base` `train_generate` + `train_verify` + `train_repair` (3 models) | `~1.57 GiB` |
| `weights_07_m0_flan_t5_small.zip` | `dev/m0_flan_t5_small` `train_generate` + `train_verify` + `train_repair` (3 models) | `~0.87 GiB` |
| `NLP_Project6_Review_Bundle_v2.zip` | Standalone Report PDF, Poster PDF & PPTX, Oral Script, and Exported Summary Tables | `~2 MB` |
| `SHA256SUMS.txt` | Exact SHA-256 verification checksums for all 8 Release archives | `< 1 KB` |

---

## 3. Repository Structure

```text
AIAA4051-NLP-Project6/
├── report/                             # Camera-ready NeurIPS-style report (main.pdf, main.tex, figures/, .sty, .bib)
├── poster/                             # 56x86 cm print poster (poster.pdf, poster.tex, poster.pptx, build_pptx.py, figures/, oral_script.md)
├── configs/experiments.json            # Full hyperparameter grid, 3 M0 baselines, and M3 multitask/ablation specs
├── prompts/                            # Whitelist-enforced public prompt templates (grid.txt, tasks.json)
├── src/
│   ├── p6_core/                        # 100% Python stdlib core (executor, data, parser, scorer, ledger)
│   └── p6_models/                      # Prompts, CPAT subword-trie decoding, GVR pipeline, unified Trainer
├── scripts/                            # build_data.py, build_aug_data.py, run.py, diagnose.py, export_tables.py, download_weights.sh
├── tests/                              # 20 offline contract, decoding, parity, and lock-integrity tests
├── artifacts/
│   ├── data/                           # Audited zero-overlap splits (standard, standard_2k, aug_noswap_2k, aug_noswap_4k + parity audits)
│   └── runs/
│       ├── reports/                    # Exported master tables & JSON bundles (final_full_8arms, final_standard_6arms)
│       ├── test_once/                  # Frozen sealed-test predictions & eval_manifest.json (8 arms × 3 splits)
│       ├── dev/ & final_train/         # Dev primary selection outputs & training manifests (weights in Release)
│       ├── freeze_manifest.json        # Cryptographic Step 5 lock manifest (git commit 266b5245f7cb)
│       ├── primary_selection.json      # Unrounded dev model selection audit
│       ├── sealed_test_opened.lock     # One-shot Step 5 seal audit record
│       └── cost_ledger.jsonl.gz        # Complete 143,915-record dual compute ledger (decompress via download_weights.sh ledger)
├── 项目要求/ & 数据与接口约定/           # Official AIAA 4051 project specification & evaluation rubric PDFs
└── AGENTS.md                           # Workspace architecture, hardware disclosure, and reproducibility guardrails
```

> **Quick Result Trace (Table → Raw JSON → Per-Sample Trace):** To verify e.g. Primary `test_dense` `E_cpat` (`38/60 = 63.33%`), look up key `m3_std_sample_mean:test_dense` in `artifacts/runs/test_once/eval_manifest.json` → open `eval_summary.json` (`scores.end_to_end.E_cpat`) → inspect per-sample rounds in `pred_e2e_E_cpat.jsonl` (e.g., `p6_test_dense_generate_00007`).

---

## 4. Pure-CPU Verification & Reproducibility (No GPU Required)

```bash
# 1. Install package in editable mode (Python 3.11+)
pip install -e .

# 2. Run offline regression suite (20/20 passed)
pytest -v

# 3. Restore compressed compute ledger and regenerate master tables purely on CPU
bash scripts/download_weights.sh ledger
python3 scripts/export_tables.py \
  --eval-manifest artifacts/runs/test_once/eval_manifest.json \
  --strict \
  --dataset-dir artifacts/data/standard \
  --lock-path artifacts/runs/sealed_test_opened.lock \
  --ledger-path artifacts/runs/cost_ledger.jsonl \
  --primary-selection artifacts/runs/primary_selection.json \
  --out-dir artifacts/runs/reports/recheck_8arms
```

---

## 5. Reproducibility Anchors

- **Frozen Experiment Commit:** Branch `rebuild-main`, commit `266b5245f7cbf286ee6c321c7ee8788d987dea39`
- **Pinned Upstream PPNL Commit:** `5fd0376fc50ae9860bc986085165ebac5675fd44` (`executor-point-sg.py` SHA-256 `37546262...`)
- **Hardware Disclosure (Instructor-Approved):** Single `NVIDIA GeForce RTX 4060 Ti 8GB` (Compute Capability `8.9`, native `bf16`), `torch 2.15.0+cu132`, `transformers 5.24.1`, `datasets 5.2.0`.
