# Project 6 — Evaluation & Compute Summary

## 1. Standalone Compute Ledger (Actual vs Standalone-Equivalent)

| Device Bucket | Actual Wall (s) | Actual GPU-h | Standalone Wall (s) | Standalone GPU-h | Model Calls (Act / Equiv) | Online Exec Calls | Peak VRAM Alloc / Res (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cpu` | 18.98 | - | 18.98 | - | 0 / 0 | 48373 | - / - |
| `gpu_4060ti` | 25744.89 | 7.1514 | 26983.19 | 7.4953 | 168196 / 184456 | 0 | 4799.4 / 5600.0 |

### Phase Breakdown (Actual Spend)

| Phase | Wall (s) | Wall (h) | Model Calls | Input Tokens | Output Tokens |
|---|---:|---:|---:|---:|---:|
| `data_build` | 17.13 | 0.0048 | 0 | 0 | 0 |
| `eval` | 9233.14 | 2.5648 | 60116 | 10518963 | 821747 |
| `eval_offline` | 0.58 | 0.0002 | 0 | 0 | 0 |
| `pilot` | 21.70 | 0.0060 | 120 | 51796 | 3058 |
| `pilot_decode` | 6.44 | 0.0018 | 12 | 1296 | 639 |
| `train` | 3493.85 | 0.9705 | 22238 | 12705888 | 1042248 |
| `tune` | 12991.04 | 3.6086 | 85710 | 44592428 | 3461915 |

## 2. Formal `dev` Primary Model Selection (Unrounded)

- Winner: **`flan_t5_base`** (`google/flan-t5-base`), `Score_dev = 0.28826777` (display `0.288268`)

| Model | Params | G SR | Verify Macro-F1 | Ctrl E K=1 SR | Score_dev (Raw) |
|---|---:|---:|---:|---:|---:|
| `flan_t5_base` | 247,577,856 | 1.67% | 61.96% | 22.86% | 0.28826777 |
| `flan_t5_small` | 76,961,152 | 5.00% | 55.45% | 24.29% | 0.28244157 |
| `bart_base` | 139,420,416 | 1.67% | 57.30% | 24.29% | 0.27749677 |

## 2b. Sealed Manifest Completeness Audit

- Status: `completed` | Verified cells: `24/24` | Dense unseal: `completed` | Skipped splits: `none`

## 3. Master Results (Pre-Registered Primary Arms Only, with `RF_fail` & Collision Localization)

| Run (`exp_id`) | Split | Commit | G SR (N) | G Feas | G Opt | RF_reorder | RF_detour | Ver F1 (N) | Ver Loc | Coll Loc | Primary E Ctrl K2 (arm/pool) | Primary E E2E SR / Feas / Opt (arm/pool) | Primary S E2E SR (arm) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `m0_flan_t5_base` | `test_id` | `266b524` | 0.00% (60) | 5.00% | 0.00% | 0/10 | 0/9 | 62.55% (70) | 5.71% | 0/9 | 22.86% `E_greedy/none` | 0.00% / 5.00% / 0.00% `E_greedy/none` | 0.00% `S_s_greedy` |
| `m0_flan_t5_base` | `test_ood` | `266b524` | 0.00% (60) | 5.00% | 0.00% | 0/16 | 0/5 | 58.78% (70) | 2.86% | 0/9 | 12.86% `E_greedy/none` | 0.00% / 5.00% / 0.00% `E_greedy/none` | 0.00% `S_s_greedy` |
| `m0_flan_t5_base` | `test_dense` | `266b524` | 0.00% (60) | 1.67% | 0.00% | 0/25 | 0/6 | 63.99% (70) | 11.43% | 0/9 | 12.86% `E_greedy/none` | 0.00% / 1.67% / 0.00% `E_greedy/none` | 0.00% `S_s_greedy` |
| `m0_flan_t5_small` | `test_id` | `266b524` | 13.33% (60) | 26.67% | 13.33% | 0/10 | 0/9 | 55.06% (70) | 8.57% | 0/9 | 27.14% `E_greedy/none` | 13.33% / 26.67% / 13.33% `E_greedy/none` | 13.33% `S_s_greedy` |
| `m0_flan_t5_small` | `test_ood` | `266b524` | 5.00% (60) | 21.67% | 5.00% | 0/16 | 0/5 | 56.91% (70) | 11.43% | 0/9 | 14.29% `E_greedy/none` | 6.67% / 28.33% / 6.67% `E_greedy/none` | 5.00% `S_s_greedy` |
| `m0_flan_t5_small` | `test_dense` | `266b524` | 8.33% (60) | 13.33% | 8.33% | 0/25 | 0/6 | 61.55% (70) | 5.71% | 0/9 | 12.86% `E_greedy/none` | 8.33% / 15.00% / 8.33% `E_greedy/none` | 8.33% `S_s_greedy` |
| `m0_bart_base` | `test_id` | `266b524` | 0.00% (60) | 5.00% | 0.00% | 0/10 | 0/9 | 55.45% (70) | 5.71% | 0/9 | 14.29% `E_greedy/none` | 0.00% / 5.00% / 0.00% `E_greedy/none` | 0.00% `S_s_greedy` |
| `m0_bart_base` | `test_ood` | `266b524` | 0.00% (60) | 5.00% | 0.00% | 0/16 | 0/5 | 57.30% (70) | 11.43% | 0/9 | 11.43% `E_greedy/none` | 0.00% / 5.00% / 0.00% `E_greedy/none` | 0.00% `S_s_greedy` |
| `m0_bart_base` | `test_dense` | `266b524` | 0.00% (60) | 1.67% | 0.00% | 0/25 | 0/6 | 53.62% (70) | 8.57% | 0/9 | 17.14% `E_greedy/none` | 0.00% / 1.67% / 0.00% `E_greedy/none` | 0.00% `S_s_greedy` |
| `m3_std_sample_mean` | `test_id` | `266b524` | 63.33% (60) | 66.67% | 63.33% | 0/10 | 0/9 | 72.47% (70) | 42.86% | 0/9 | 80.00% `E_cpat/r1_r2` | 76.67% / 96.67% / 76.67% `E_cpat/g_r1_r2` | 65.00% `S_s_soft_tabu` |
| `m3_std_sample_mean` | `test_ood` | `266b524` | 61.67% (60) | 63.33% | 61.67% | 0/16 | 0/5 | 76.19% (70) | 51.43% | 0/9 | 68.57% `E_cpat/r1_r2` | 75.00% / 96.67% / 75.00% `E_cpat/g_r1_r2` | 63.33% `S_s_soft_tabu` |
| `m3_std_sample_mean` | `test_dense` | `266b524` | 48.33% (60) | 48.33% | 48.33% | 1/25 | 0/6 | 73.75% (70) | 60.00% | 0/9 | 74.29% `E_cpat/r1_r2` | 63.33% / 88.33% / 63.33% `E_cpat/g_r1_r2` | 48.33% `S_s_soft_tabu` |
| `m3_std_stcot` | `test_id` | `266b524` | 60.00% (60) | 65.00% | 60.00% | 0/10 | 0/9 | 82.34% (70) | 60.00% | 0/9 | 71.43% `E_cpat/r1_r2` | 65.00% / 95.00% / 65.00% `E_cpat/g_r1_r2` | 60.00% `S_s_soft_tabu` |
| `m3_std_stcot` | `test_ood` | `266b524` | 56.67% (60) | 61.67% | 56.67% | 0/16 | 0/5 | 89.90% (70) | 65.71% | 0/9 | 61.43% `E_cpat/r1_r2` | 70.00% / 96.67% / 68.33% `E_cpat/g_r1_r2` | 56.67% `S_s_soft_tabu` |
| `m3_std_stcot` | `test_dense` | `266b524` | 45.00% (60) | 46.67% | 45.00% | 0/25 | 0/6 | 81.81% (70) | 57.14% | 0/9 | 67.14% `E_cpat/r1_r2` | 58.33% / 88.33% / 58.33% `E_cpat/g_r1_r2` | 45.00% `S_s_soft_tabu` |
| `m3_std_2k` | `test_id` | `266b524` | 36.67% (60) | 58.33% | 36.67% | 0/10 | 0/9 | 62.67% (70) | 28.57% | 0/9 | 54.29% `E_cpat/r1_r2` | 43.33% / 90.00% / 43.33% `E_cpat/g_r1_r2` | 36.67% `S_s_soft_tabu` |
| `m3_std_2k` | `test_ood` | `266b524` | 28.33% (60) | 55.00% | 28.33% | 0/16 | 0/5 | 63.08% (70) | 25.71% | 0/9 | 47.14% `E_cpat/r1_r2` | 45.00% / 95.00% / 45.00% `E_cpat/g_r1_r2` | 28.33% `S_s_soft_tabu` |
| `m3_std_2k` | `test_dense` | `266b524` | 21.67% (60) | 33.33% | 21.67% | 0/25 | 0/6 | 65.50% (70) | 34.29% | 0/9 | 50.00% `E_cpat/r1_r2` | 48.33% / 91.67% / 48.33% `E_cpat/g_r1_r2` | 21.67% `S_s_soft_tabu` |
| `m3_aug_noswap_2k` | `test_id` | `266b524` | 25.00% (60) | 56.67% | 25.00% | 2/10 | 0/9 | 61.15% (70) | 28.57% | 0/9 | 64.29% `E_cpat/r1_r2` | 46.67% / 90.00% / 46.67% `E_cpat/g_r1_r2` | 25.00% `S_s_soft_tabu` |
| `m3_aug_noswap_2k` | `test_ood` | `266b524` | 13.33% (60) | 38.33% | 13.33% | 2/16 | 0/5 | 59.06% (70) | 25.71% | 0/9 | 37.14% `E_cpat/r1_r2` | 38.33% / 93.33% / 38.33% `E_cpat/g_r1_r2` | 13.33% `S_s_soft_tabu` |
| `m3_aug_noswap_2k` | `test_dense` | `266b524` | 21.67% (60) | 31.67% | 21.67% | 5/25 | 0/6 | 60.36% (70) | 28.57% | 0/9 | 62.86% `E_cpat/r1_r2` | 48.33% / 81.67% / 48.33% `E_cpat/g_r1_r2` | 21.67% `S_s_soft_tabu` |
| `m3_aug_noswap_4k` | `test_id` | `266b524` | 70.00% (60) | 73.33% | 70.00% | 7/10 | 0/9 | 74.19% (70) | 48.57% | 0/9 | 70.00% `E_cpat/r1_r2` | 75.00% / 95.00% / 75.00% `E_cpat/g_r1_r2` | 68.33% `S_s_soft_tabu` |
| `m3_aug_noswap_4k` | `test_ood` | `266b524` | 55.00% (60) | 60.00% | 55.00% | 8/16 | 0/5 | 76.36% (70) | 51.43% | 0/9 | 65.71% `E_cpat/r1_r2` | 80.00% / 98.33% / 80.00% `E_cpat/g_r1_r2` | 55.00% `S_s_soft_tabu` |
| `m3_aug_noswap_4k` | `test_dense` | `266b524` | 40.00% (60) | 41.67% | 40.00% | 10/25 | 0/6 | 75.33% (70) | 54.29% | 0/9 | 78.57% `E_cpat/r1_r2` | 71.67% / 93.33% / 71.67% `E_cpat/g_r1_r2` | 40.00% `S_s_soft_tabu` |

## 3b. Full Decoding-Arm Ablation (All E and S Arms)

| Run (`exp_id`) | Split | Arm | Ctrl Pool | Ctrl K1 | Ctrl K2 | Ctrl Feas | E2E Pool | E2E SR | E2E Feas | E2E Opt |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| `m0_flan_t5_base` | `test_id` | `E_greedy` | `none` | 22.86% | 22.86% | 51.43% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_flan_t5_base` | `test_id` | `S_s_greedy` | `none` | 15.71% | 15.71% | 45.71% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_flan_t5_base` | `test_ood` | `E_greedy` | `none` | 5.71% | 12.86% | 52.86% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_flan_t5_base` | `test_ood` | `S_s_greedy` | `none` | 2.86% | 2.86% | 42.86% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_flan_t5_base` | `test_dense` | `E_greedy` | `none` | 12.86% | 12.86% | 38.57% | `none` | 0.00% | 1.67% | 0.00% |
| `m0_flan_t5_base` | `test_dense` | `S_s_greedy` | `none` | 8.57% | 8.57% | 38.57% | `none` | 0.00% | 1.67% | 0.00% |
| `m0_flan_t5_small` | `test_id` | `E_greedy` | `none` | 27.14% | 27.14% | 57.14% | `none` | 13.33% | 26.67% | 13.33% |
| `m0_flan_t5_small` | `test_id` | `S_s_greedy` | `none` | 15.71% | 15.71% | 42.86% | `none` | 13.33% | 26.67% | 13.33% |
| `m0_flan_t5_small` | `test_ood` | `E_greedy` | `none` | 7.14% | 14.29% | 51.43% | `none` | 6.67% | 28.33% | 6.67% |
| `m0_flan_t5_small` | `test_ood` | `S_s_greedy` | `none` | 2.86% | 2.86% | 44.29% | `none` | 5.00% | 21.67% | 5.00% |
| `m0_flan_t5_small` | `test_dense` | `E_greedy` | `none` | 12.86% | 12.86% | 41.43% | `none` | 8.33% | 15.00% | 8.33% |
| `m0_flan_t5_small` | `test_dense` | `S_s_greedy` | `none` | 8.57% | 8.57% | 41.43% | `none` | 8.33% | 13.33% | 8.33% |
| `m0_bart_base` | `test_id` | `E_greedy` | `none` | 14.29% | 14.29% | 54.29% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_bart_base` | `test_id` | `S_s_greedy` | `none` | 8.57% | 8.57% | 41.43% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_bart_base` | `test_ood` | `E_greedy` | `none` | 7.14% | 11.43% | 52.86% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_bart_base` | `test_ood` | `S_s_greedy` | `none` | 2.86% | 2.86% | 44.29% | `none` | 0.00% | 5.00% | 0.00% |
| `m0_bart_base` | `test_dense` | `E_greedy` | `none` | 17.14% | 17.14% | 44.29% | `none` | 0.00% | 1.67% | 0.00% |
| `m0_bart_base` | `test_dense` | `S_s_greedy` | `none` | 8.57% | 8.57% | 41.43% | `none` | 0.00% | 1.67% | 0.00% |
| `m3_std_sample_mean` | `test_id` | `E_cpat` | `r1_r2` | 64.29% | 80.00% | 95.71% | `g_r1_r2` | 76.67% | 96.67% | 76.67% |
| `m3_std_sample_mean` | `test_id` | `E_grammar` | `r1_r2` | 55.71% | 58.57% | 72.86% | `g_r1_r2` | 63.33% | 68.33% | 63.33% |
| `m3_std_sample_mean` | `test_id` | `E_greedy` | `r1_r2` | 55.71% | 58.57% | 72.86% | `g_r1_r2` | 63.33% | 68.33% | 63.33% |
| `m3_std_sample_mean` | `test_id` | `E_wholepath_ban` | `r1_r2` | 55.71% | 64.29% | 72.86% | `g_r1_r2` | 65.00% | 68.33% | 65.00% |
| `m3_std_sample_mean` | `test_id` | `S_s_grammar` | `none` | 21.43% | 22.86% | 52.86% | `none` | 65.00% | 68.33% | 65.00% |
| `m3_std_sample_mean` | `test_id` | `S_s_greedy` | `none` | 21.43% | 22.86% | 52.86% | `none` | 65.00% | 68.33% | 65.00% |
| `m3_std_sample_mean` | `test_id` | `S_s_soft_tabu` | `none` | 21.43% | 24.29% | 54.29% | `none` | 65.00% | 68.33% | 65.00% |
| `m3_std_sample_mean` | `test_ood` | `E_cpat` | `r1_r2` | 47.14% | 68.57% | 94.29% | `g_r1_r2` | 75.00% | 96.67% | 75.00% |
| `m3_std_sample_mean` | `test_ood` | `E_grammar` | `r1_r2` | 40.00% | 52.86% | 70.00% | `g_r1_r2` | 63.33% | 65.00% | 63.33% |
| `m3_std_sample_mean` | `test_ood` | `E_greedy` | `r1_r2` | 40.00% | 52.86% | 70.00% | `g_r1_r2` | 63.33% | 65.00% | 63.33% |
| `m3_std_sample_mean` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 40.00% | 57.14% | 70.00% | `g_r1_r2` | 63.33% | 65.00% | 63.33% |
| `m3_std_sample_mean` | `test_ood` | `S_s_grammar` | `none` | 18.57% | 21.43% | 57.14% | `none` | 63.33% | 65.00% | 63.33% |
| `m3_std_sample_mean` | `test_ood` | `S_s_greedy` | `none` | 18.57% | 21.43% | 57.14% | `none` | 63.33% | 65.00% | 63.33% |
| `m3_std_sample_mean` | `test_ood` | `S_s_soft_tabu` | `none` | 18.57% | 20.00% | 57.14% | `none` | 63.33% | 65.00% | 63.33% |
| `m3_std_sample_mean` | `test_dense` | `E_cpat` | `r1_r2` | 68.57% | 74.29% | 92.86% | `g_r1_r2` | 63.33% | 88.33% | 63.33% |
| `m3_std_sample_mean` | `test_dense` | `E_grammar` | `r1_r2` | 55.71% | 55.71% | 65.71% | `g_r1_r2` | 50.00% | 50.00% | 50.00% |
| `m3_std_sample_mean` | `test_dense` | `E_greedy` | `r1_r2` | 55.71% | 55.71% | 65.71% | `g_r1_r2` | 50.00% | 50.00% | 50.00% |
| `m3_std_sample_mean` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 55.71% | 57.14% | 65.71% | `g_r1_r2` | 50.00% | 50.00% | 50.00% |
| `m3_std_sample_mean` | `test_dense` | `S_s_grammar` | `none` | 35.71% | 35.71% | 58.57% | `none` | 48.33% | 48.33% | 48.33% |
| `m3_std_sample_mean` | `test_dense` | `S_s_greedy` | `none` | 35.71% | 35.71% | 58.57% | `none` | 48.33% | 48.33% | 48.33% |
| `m3_std_sample_mean` | `test_dense` | `S_s_soft_tabu` | `none` | 35.71% | 35.71% | 61.43% | `none` | 48.33% | 48.33% | 48.33% |
| `m3_std_stcot` | `test_id` | `E_cpat` | `r1_r2` | 58.57% | 71.43% | 92.86% | `g_r1_r2` | 65.00% | 95.00% | 65.00% |
| `m3_std_stcot` | `test_id` | `E_grammar` | `r1_r2` | 50.00% | 50.00% | 68.57% | `g_r1_r2` | 60.00% | 65.00% | 60.00% |
| `m3_std_stcot` | `test_id` | `E_greedy` | `r1_r2` | 50.00% | 50.00% | 68.57% | `g_r1_r2` | 60.00% | 65.00% | 60.00% |
| `m3_std_stcot` | `test_id` | `E_wholepath_ban` | `r1_r2` | 51.43% | 55.71% | 68.57% | `g_r1_r2` | 60.00% | 65.00% | 60.00% |
| `m3_std_stcot` | `test_id` | `S_s_grammar` | `none` | 31.43% | 31.43% | 54.29% | `none` | 60.00% | 65.00% | 60.00% |
| `m3_std_stcot` | `test_id` | `S_s_greedy` | `none` | 31.43% | 31.43% | 54.29% | `none` | 60.00% | 65.00% | 60.00% |
| `m3_std_stcot` | `test_id` | `S_s_soft_tabu` | `none` | 32.86% | 32.86% | 54.29% | `none` | 60.00% | 65.00% | 60.00% |
| `m3_std_stcot` | `test_ood` | `E_cpat` | `r1_r2` | 38.57% | 61.43% | 94.29% | `g_r1_r2` | 70.00% | 96.67% | 68.33% |
| `m3_std_stcot` | `test_ood` | `E_grammar` | `r1_r2` | 30.00% | 37.14% | 65.71% | `g_r1_r2` | 58.33% | 63.33% | 58.33% |
| `m3_std_stcot` | `test_ood` | `E_greedy` | `r1_r2` | 30.00% | 37.14% | 65.71% | `g_r1_r2` | 58.33% | 63.33% | 58.33% |
| `m3_std_stcot` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 31.43% | 45.71% | 64.29% | `g_r1_r2` | 58.33% | 63.33% | 58.33% |
| `m3_std_stcot` | `test_ood` | `S_s_grammar` | `none` | 20.00% | 25.71% | 61.43% | `none` | 56.67% | 61.67% | 56.67% |
| `m3_std_stcot` | `test_ood` | `S_s_greedy` | `none` | 20.00% | 25.71% | 61.43% | `none` | 56.67% | 61.67% | 56.67% |
| `m3_std_stcot` | `test_ood` | `S_s_soft_tabu` | `none` | 24.29% | 31.43% | 62.86% | `none` | 56.67% | 60.00% | 56.67% |
| `m3_std_stcot` | `test_dense` | `E_cpat` | `r1_r2` | 57.14% | 67.14% | 90.00% | `g_r1_r2` | 58.33% | 88.33% | 58.33% |
| `m3_std_stcot` | `test_dense` | `E_grammar` | `r1_r2` | 51.43% | 51.43% | 65.71% | `g_r1_r2` | 45.00% | 46.67% | 45.00% |
| `m3_std_stcot` | `test_dense` | `E_greedy` | `r1_r2` | 51.43% | 51.43% | 65.71% | `g_r1_r2` | 45.00% | 46.67% | 45.00% |
| `m3_std_stcot` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 52.86% | 57.14% | 67.14% | `g_r1_r2` | 46.67% | 46.67% | 46.67% |
| `m3_std_stcot` | `test_dense` | `S_s_grammar` | `none` | 42.86% | 42.86% | 64.29% | `none` | 45.00% | 46.67% | 45.00% |
| `m3_std_stcot` | `test_dense` | `S_s_greedy` | `none` | 42.86% | 42.86% | 64.29% | `none` | 45.00% | 46.67% | 45.00% |
| `m3_std_stcot` | `test_dense` | `S_s_soft_tabu` | `none` | 42.86% | 42.86% | 64.29% | `none` | 45.00% | 46.67% | 45.00% |
| `m3_std_2k` | `test_id` | `E_cpat` | `r1_r2` | 48.57% | 54.29% | 84.29% | `g_r1_r2` | 43.33% | 90.00% | 43.33% |
| `m3_std_2k` | `test_id` | `E_grammar` | `r1_r2` | 34.29% | 34.29% | 57.14% | `g_r1_r2` | 38.33% | 60.00% | 38.33% |
| `m3_std_2k` | `test_id` | `E_greedy` | `r1_r2` | 34.29% | 34.29% | 57.14% | `g_r1_r2` | 38.33% | 60.00% | 38.33% |
| `m3_std_2k` | `test_id` | `E_wholepath_ban` | `r1_r2` | 38.57% | 38.57% | 54.29% | `g_r1_r2` | 40.00% | 60.00% | 40.00% |
| `m3_std_2k` | `test_id` | `S_s_grammar` | `none` | 11.43% | 11.43% | 41.43% | `none` | 36.67% | 58.33% | 36.67% |
| `m3_std_2k` | `test_id` | `S_s_greedy` | `none` | 11.43% | 11.43% | 41.43% | `none` | 36.67% | 58.33% | 36.67% |
| `m3_std_2k` | `test_id` | `S_s_soft_tabu` | `none` | 12.86% | 14.29% | 45.71% | `none` | 36.67% | 58.33% | 36.67% |
| `m3_std_2k` | `test_ood` | `E_cpat` | `r1_r2` | 21.43% | 47.14% | 91.43% | `g_r1_r2` | 45.00% | 95.00% | 45.00% |
| `m3_std_2k` | `test_ood` | `E_grammar` | `r1_r2` | 15.71% | 18.57% | 54.29% | `g_r1_r2` | 31.67% | 58.33% | 31.67% |
| `m3_std_2k` | `test_ood` | `E_greedy` | `r1_r2` | 15.71% | 18.57% | 54.29% | `g_r1_r2` | 31.67% | 58.33% | 31.67% |
| `m3_std_2k` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 17.14% | 25.71% | 52.86% | `g_r1_r2` | 35.00% | 58.33% | 35.00% |
| `m3_std_2k` | `test_ood` | `S_s_grammar` | `none` | 10.00% | 10.00% | 45.71% | `none` | 28.33% | 55.00% | 28.33% |
| `m3_std_2k` | `test_ood` | `S_s_greedy` | `none` | 10.00% | 10.00% | 45.71% | `none` | 28.33% | 55.00% | 28.33% |
| `m3_std_2k` | `test_ood` | `S_s_soft_tabu` | `none` | 11.43% | 12.86% | 48.57% | `none` | 28.33% | 55.00% | 28.33% |
| `m3_std_2k` | `test_dense` | `E_cpat` | `r1_r2` | 37.14% | 50.00% | 78.57% | `g_r1_r2` | 48.33% | 91.67% | 48.33% |
| `m3_std_2k` | `test_dense` | `E_grammar` | `r1_r2` | 28.57% | 28.57% | 47.14% | `g_r1_r2` | 25.00% | 36.67% | 25.00% |
| `m3_std_2k` | `test_dense` | `E_greedy` | `r1_r2` | 28.57% | 28.57% | 47.14% | `g_r1_r2` | 25.00% | 36.67% | 25.00% |
| `m3_std_2k` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 31.43% | 32.86% | 47.14% | `g_r1_r2` | 26.67% | 36.67% | 26.67% |
| `m3_std_2k` | `test_dense` | `S_s_grammar` | `none` | 14.29% | 14.29% | 42.86% | `none` | 21.67% | 33.33% | 21.67% |
| `m3_std_2k` | `test_dense` | `S_s_greedy` | `none` | 14.29% | 14.29% | 42.86% | `none` | 21.67% | 33.33% | 21.67% |
| `m3_std_2k` | `test_dense` | `S_s_soft_tabu` | `none` | 14.29% | 14.29% | 44.29% | `none` | 21.67% | 33.33% | 21.67% |
| `m3_aug_noswap_2k` | `test_id` | `E_cpat` | `r1_r2` | 42.86% | 64.29% | 94.29% | `g_r1_r2` | 46.67% | 90.00% | 46.67% |
| `m3_aug_noswap_2k` | `test_id` | `E_grammar` | `r1_r2` | 27.14% | 27.14% | 65.71% | `g_r1_r2` | 31.67% | 63.33% | 31.67% |
| `m3_aug_noswap_2k` | `test_id` | `E_greedy` | `r1_r2` | 27.14% | 27.14% | 65.71% | `g_r1_r2` | 31.67% | 63.33% | 31.67% |
| `m3_aug_noswap_2k` | `test_id` | `E_wholepath_ban` | `r1_r2` | 31.43% | 41.43% | 64.29% | `g_r1_r2` | 33.33% | 65.00% | 33.33% |
| `m3_aug_noswap_2k` | `test_id` | `S_s_grammar` | `none` | 15.71% | 15.71% | 41.43% | `none` | 25.00% | 56.67% | 25.00% |
| `m3_aug_noswap_2k` | `test_id` | `S_s_greedy` | `none` | 15.71% | 15.71% | 41.43% | `none` | 25.00% | 56.67% | 25.00% |
| `m3_aug_noswap_2k` | `test_id` | `S_s_soft_tabu` | `none` | 15.71% | 14.29% | 40.00% | `none` | 25.00% | 56.67% | 25.00% |
| `m3_aug_noswap_2k` | `test_ood` | `E_cpat` | `r1_r2` | 11.43% | 37.14% | 91.43% | `g_r1_r2` | 38.33% | 93.33% | 38.33% |
| `m3_aug_noswap_2k` | `test_ood` | `E_grammar` | `r1_r2` | 8.57% | 8.57% | 54.29% | `g_r1_r2` | 18.33% | 51.67% | 18.33% |
| `m3_aug_noswap_2k` | `test_ood` | `E_greedy` | `r1_r2` | 8.57% | 8.57% | 54.29% | `g_r1_r2` | 18.33% | 51.67% | 18.33% |
| `m3_aug_noswap_2k` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 10.00% | 21.43% | 52.86% | `g_r1_r2` | 18.33% | 53.33% | 18.33% |
| `m3_aug_noswap_2k` | `test_ood` | `S_s_grammar` | `none` | 2.86% | 2.86% | 40.00% | `none` | 13.33% | 38.33% | 13.33% |
| `m3_aug_noswap_2k` | `test_ood` | `S_s_greedy` | `none` | 2.86% | 2.86% | 40.00% | `none` | 13.33% | 38.33% | 13.33% |
| `m3_aug_noswap_2k` | `test_ood` | `S_s_soft_tabu` | `none` | 2.86% | 2.86% | 40.00% | `none` | 13.33% | 38.33% | 13.33% |
| `m3_aug_noswap_2k` | `test_dense` | `E_cpat` | `r1_r2` | 45.71% | 62.86% | 94.29% | `g_r1_r2` | 48.33% | 81.67% | 48.33% |
| `m3_aug_noswap_2k` | `test_dense` | `E_grammar` | `r1_r2` | 31.43% | 31.43% | 62.86% | `g_r1_r2` | 21.67% | 33.33% | 21.67% |
| `m3_aug_noswap_2k` | `test_dense` | `E_greedy` | `r1_r2` | 31.43% | 31.43% | 62.86% | `g_r1_r2` | 21.67% | 33.33% | 21.67% |
| `m3_aug_noswap_2k` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 38.57% | 42.86% | 58.57% | `g_r1_r2` | 23.33% | 33.33% | 23.33% |
| `m3_aug_noswap_2k` | `test_dense` | `S_s_grammar` | `none` | 10.00% | 10.00% | 40.00% | `none` | 21.67% | 31.67% | 21.67% |
| `m3_aug_noswap_2k` | `test_dense` | `S_s_greedy` | `none` | 10.00% | 10.00% | 40.00% | `none` | 21.67% | 31.67% | 21.67% |
| `m3_aug_noswap_2k` | `test_dense` | `S_s_soft_tabu` | `none` | 10.00% | 10.00% | 38.57% | `none` | 21.67% | 31.67% | 21.67% |
| `m3_aug_noswap_4k` | `test_id` | `E_cpat` | `r1_r2` | 54.29% | 70.00% | 92.86% | `g_r1_r2` | 75.00% | 95.00% | 75.00% |
| `m3_aug_noswap_4k` | `test_id` | `E_grammar` | `r1_r2` | 50.00% | 52.86% | 77.14% | `g_r1_r2` | 70.00% | 73.33% | 70.00% |
| `m3_aug_noswap_4k` | `test_id` | `E_greedy` | `r1_r2` | 50.00% | 52.86% | 77.14% | `g_r1_r2` | 70.00% | 73.33% | 70.00% |
| `m3_aug_noswap_4k` | `test_id` | `E_wholepath_ban` | `r1_r2` | 51.43% | 58.57% | 75.71% | `g_r1_r2` | 70.00% | 73.33% | 70.00% |
| `m3_aug_noswap_4k` | `test_id` | `S_s_grammar` | `none` | 27.14% | 28.57% | 55.71% | `none` | 70.00% | 73.33% | 70.00% |
| `m3_aug_noswap_4k` | `test_id` | `S_s_greedy` | `none` | 27.14% | 28.57% | 55.71% | `none` | 70.00% | 73.33% | 70.00% |
| `m3_aug_noswap_4k` | `test_id` | `S_s_soft_tabu` | `none` | 28.57% | 31.43% | 58.57% | `none` | 68.33% | 73.33% | 68.33% |
| `m3_aug_noswap_4k` | `test_ood` | `E_cpat` | `r1_r2` | 38.57% | 65.71% | 94.29% | `g_r1_r2` | 80.00% | 98.33% | 80.00% |
| `m3_aug_noswap_4k` | `test_ood` | `E_grammar` | `r1_r2` | 32.86% | 42.86% | 70.00% | `g_r1_r2` | 55.00% | 60.00% | 55.00% |
| `m3_aug_noswap_4k` | `test_ood` | `E_greedy` | `r1_r2` | 32.86% | 42.86% | 70.00% | `g_r1_r2` | 55.00% | 60.00% | 55.00% |
| `m3_aug_noswap_4k` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 35.71% | 51.43% | 70.00% | `g_r1_r2` | 56.67% | 60.00% | 56.67% |
| `m3_aug_noswap_4k` | `test_ood` | `S_s_grammar` | `none` | 20.00% | 22.86% | 57.14% | `none` | 55.00% | 60.00% | 55.00% |
| `m3_aug_noswap_4k` | `test_ood` | `S_s_greedy` | `none` | 20.00% | 22.86% | 57.14% | `none` | 55.00% | 60.00% | 55.00% |
| `m3_aug_noswap_4k` | `test_ood` | `S_s_soft_tabu` | `none` | 20.00% | 22.86% | 57.14% | `none` | 55.00% | 60.00% | 55.00% |
| `m3_aug_noswap_4k` | `test_dense` | `E_cpat` | `r1_r2` | 60.00% | 78.57% | 92.86% | `g_r1_r2` | 71.67% | 93.33% | 71.67% |
| `m3_aug_noswap_4k` | `test_dense` | `E_grammar` | `r1_r2` | 47.14% | 48.57% | 62.86% | `g_r1_r2` | 40.00% | 41.67% | 40.00% |
| `m3_aug_noswap_4k` | `test_dense` | `E_greedy` | `r1_r2` | 47.14% | 48.57% | 62.86% | `g_r1_r2` | 40.00% | 41.67% | 40.00% |
| `m3_aug_noswap_4k` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 48.57% | 58.57% | 64.29% | `g_r1_r2` | 41.67% | 43.33% | 41.67% |
| `m3_aug_noswap_4k` | `test_dense` | `S_s_grammar` | `none` | 32.86% | 34.29% | 58.57% | `none` | 40.00% | 41.67% | 40.00% |
| `m3_aug_noswap_4k` | `test_dense` | `S_s_greedy` | `none` | 32.86% | 34.29% | 58.57% | `none` | 40.00% | 41.67% | 40.00% |
| `m3_aug_noswap_4k` | `test_dense` | `S_s_soft_tabu` | `none` | 35.71% | 37.14% | 61.43% | `none` | 40.00% | 41.67% | 40.00% |

## 3c. Offline 1-Step Goal-Completion Counterfactual Bound (Symbolic Post-Processing Diagnostic Only)

> Note: Deterministic offline upper bound adding 1 symbolic step ONLY when a returned feasible route ends at Manhattan distance 1 from the goal. Excluded from primary metrics and NEVER applied to the zero-executor S panel; optimality is not inferred.

| Run (`exp_id`) | Split | Direct G Raw | Direct G +1-Step Bound (`dist=1`) | Primary E E2E Arm | E2E Raw | E2E +1-Step Bound (`dist=1`) |
|---|---|---:|---:|---|---:|---:|
| `m0_flan_t5_base` | `test_id` | 0/60 | 1/60 (+1) | `E_greedy` | 0/60 | 1/60 (+1) |
| `m0_flan_t5_base` | `test_ood` | 0/60 | 0/60 (+0) | `E_greedy` | 0/60 | 0/60 (+0) |
| `m0_flan_t5_base` | `test_dense` | 0/60 | 0/60 (+0) | `E_greedy` | 0/60 | 0/60 (+0) |
| `m0_flan_t5_small` | `test_id` | 8/60 | 11/60 (+3) | `E_greedy` | 8/60 | 11/60 (+3) |
| `m0_flan_t5_small` | `test_ood` | 3/60 | 9/60 (+6) | `E_greedy` | 4/60 | 11/60 (+7) |
| `m0_flan_t5_small` | `test_dense` | 5/60 | 5/60 (+0) | `E_greedy` | 5/60 | 5/60 (+0) |
| `m0_bart_base` | `test_id` | 0/60 | 1/60 (+1) | `E_greedy` | 0/60 | 1/60 (+1) |
| `m0_bart_base` | `test_ood` | 0/60 | 0/60 (+0) | `E_greedy` | 0/60 | 0/60 (+0) |
| `m0_bart_base` | `test_dense` | 0/60 | 0/60 (+0) | `E_greedy` | 0/60 | 0/60 (+0) |
| `m3_std_sample_mean` | `test_id` | 38/60 | 40/60 (+2) | `E_cpat` | 46/60 | 56/60 (+10) |
| `m3_std_sample_mean` | `test_ood` | 37/60 | 38/60 (+1) | `E_cpat` | 45/60 | 57/60 (+12) |
| `m3_std_sample_mean` | `test_dense` | 29/60 | 29/60 (+0) | `E_cpat` | 38/60 | 50/60 (+12) |
| `m3_std_stcot` | `test_id` | 36/60 | 39/60 (+3) | `E_cpat` | 39/60 | 55/60 (+16) |
| `m3_std_stcot` | `test_ood` | 34/60 | 37/60 (+3) | `E_cpat` | 42/60 | 56/60 (+14) |
| `m3_std_stcot` | `test_dense` | 27/60 | 28/60 (+1) | `E_cpat` | 35/60 | 48/60 (+13) |
| `m3_std_2k` | `test_id` | 22/60 | 34/60 (+12) | `E_cpat` | 26/60 | 49/60 (+23) |
| `m3_std_2k` | `test_ood` | 17/60 | 27/60 (+10) | `E_cpat` | 27/60 | 48/60 (+21) |
| `m3_std_2k` | `test_dense` | 13/60 | 17/60 (+4) | `E_cpat` | 29/60 | 42/60 (+13) |
| `m3_aug_noswap_2k` | `test_id` | 15/60 | 27/60 (+12) | `E_cpat` | 28/60 | 48/60 (+20) |
| `m3_aug_noswap_2k` | `test_ood` | 8/60 | 18/60 (+10) | `E_cpat` | 23/60 | 47/60 (+24) |
| `m3_aug_noswap_2k` | `test_dense` | 13/60 | 19/60 (+6) | `E_cpat` | 29/60 | 42/60 (+13) |
| `m3_aug_noswap_4k` | `test_id` | 42/60 | 44/60 (+2) | `E_cpat` | 45/60 | 56/60 (+11) |
| `m3_aug_noswap_4k` | `test_ood` | 33/60 | 36/60 (+3) | `E_cpat` | 48/60 | 57/60 (+9) |
| `m3_aug_noswap_4k` | `test_dense` | 24/60 | 25/60 (+1) | `E_cpat` | 43/60 | 49/60 (+6) |

## 3d. Pre-Registered Paired Cluster Bootstrap 95% CIs (`env_hash`, Macro-F1 Recomputed per Resample)

| Split | Group | Comparison | Metric | Point Diff (A - B) | 95% CI | N Samples | N Envs | Resamples |
|---|---|---|---|---:|---|---:|---:|---:|
| `test_dense` | `within_arm` | m3_std_sample_mean: E_cpat vs Direct G (E2E SR) | `E2E SR` | +15.00 pp | [+6.67, +25.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_sample_mean: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +23.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_sample_mean: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +23.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_sample_mean: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +15.00 pp | [+6.67, +25.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_sample_mean: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +18.57 pp | [+9.86, +28.57] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_std_sample_mean: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +18.57 pp | [+9.86, +28.57] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_std_stcot: E_cpat vs Direct G (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_stcot: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_stcot: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_stcot: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_stcot: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +15.71 pp | [+7.89, +24.00] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_std_stcot: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +15.71 pp | [+7.89, +24.00] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_std_2k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +26.67 pp | [+16.67, +38.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_2k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +23.33 pp | [+13.33, +35.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_2k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +23.33 pp | [+13.33, +35.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_2k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +26.67 pp | [+16.67, +38.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_std_2k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +21.43 pp | [+12.33, +32.20] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_std_2k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +21.43 pp | [+12.33, +32.20] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_2k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +26.67 pp | [+15.00, +38.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +26.67 pp | [+15.00, +38.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +26.67 pp | [+15.00, +38.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_2k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +26.67 pp | [+15.00, +38.33] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +31.43 pp | [+20.83, +43.06] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +31.43 pp | [+20.83, +43.06] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_4k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +31.67 pp | [+20.00, +45.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +31.67 pp | [+20.00, +45.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +31.67 pp | [+20.00, +45.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_4k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +31.67 pp | [+20.00, +45.00] pp | 60 | 60 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +30.00 pp | [+18.57, +41.33] pp | 70 | 52 | 2000 |
| `test_dense` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +30.00 pp | [+18.57, +41.33] pp | 70 | 52 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Direct G SR` | +48.33 pp | [+35.00, +60.00] pp | 60 | 60 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Verify Macro-F1` | +9.76 pp | [-2.80, +23.93] pp | 70 | 55 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Primary E Ctrl K2 (E_cpat vs E_greedy)` | +61.43 pp | [+49.23, +73.91] pp | 70 | 52 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Primary E E2E (E_cpat vs E_greedy)` | +63.33 pp | [+51.67, +75.00] pp | 60 | 60 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Direct G SR` | +3.33 pp | [-3.33, +10.00] pp | 60 | 60 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Verify Macro-F1` | -8.06 pp | [-17.17, +1.47] pp | 70 | 55 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | +7.14 pp | [-2.99, +17.19] pp | 70 | 52 | 2000 |
| `test_dense` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Primary E E2E (E_cpat vs E_cpat)` | +5.00 pp | [-1.67, +13.33] pp | 60 | 60 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Direct G SR` | +0.00 pp | [-15.00, +15.00] pp | 60 | 60 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Verify Macro-F1` | -5.14 pp | [-14.72, +3.66] pp | 70 | 55 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | +12.86 pp | [+0.00, +25.40] pp | 70 | 52 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Primary E E2E (E_cpat vs E_cpat)` | +0.00 pp | [-16.67, +16.67] pp | 60 | 60 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Direct G SR` | -8.33 pp | [-25.00, +8.33] pp | 60 | 60 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Verify Macro-F1` | +1.58 pp | [-6.25, +8.68] pp | 70 | 55 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | +4.29 pp | [-9.33, +17.19] pp | 70 | 52 | 2000 |
| `test_dense` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Primary E E2E (E_cpat vs E_cpat)` | +8.33 pp | [-6.67, +23.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_sample_mean: E_cpat vs Direct G (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_sample_mean: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_sample_mean: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_sample_mean: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +11.67 pp | [+5.00, +20.00] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_sample_mean: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +21.43 pp | [+11.69, +31.15] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_std_sample_mean: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +21.43 pp | [+11.69, +31.15] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_std_stcot: E_cpat vs Direct G (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +10.00] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_stcot: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +10.00] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_stcot: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +10.00] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_stcot: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +10.00] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_stcot: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +21.43 pp | [+12.28, +30.65] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_std_stcot: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +21.43 pp | [+12.28, +30.65] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_std_2k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +6.67 pp | [+1.67, +13.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_2k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +11.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_2k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +11.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_2k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +6.67 pp | [+1.67, +13.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_std_2k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +20.00 pp | [+11.29, +29.23] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_std_2k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +20.00 pp | [+11.29, +29.23] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_2k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +21.67 pp | [+11.67, +33.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +15.00 pp | [+6.67, +23.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +15.00 pp | [+6.67, +23.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_2k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +21.67 pp | [+11.67, +33.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +37.14 pp | [+25.81, +48.53] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +37.14 pp | [+25.81, +48.53] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_4k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +11.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +11.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +5.00 pp | [+0.00, +11.67] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_4k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +6.67 pp | [+1.67, +13.33] pp | 60 | 60 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +17.14 pp | [+9.09, +27.12] pp | 70 | 40 | 2000 |
| `test_id` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +17.14 pp | [+9.09, +27.12] pp | 70 | 40 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Direct G SR` | +63.33 pp | [+50.00, +75.00] pp | 60 | 60 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Verify Macro-F1` | +9.92 pp | [+2.58, +19.56] pp | 70 | 43 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Primary E Ctrl K2 (E_cpat vs E_greedy)` | +57.14 pp | [+45.45, +68.42] pp | 70 | 40 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Primary E E2E (E_cpat vs E_greedy)` | +76.67 pp | [+65.00, +86.67] pp | 60 | 60 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Direct G SR` | +3.33 pp | [-3.33, +10.00] pp | 60 | 60 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Verify Macro-F1` | -9.87 pp | [-17.91, -1.70] pp | 70 | 43 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | +8.57 pp | [+1.41, +16.46] pp | 70 | 40 | 2000 |
| `test_id` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Primary E E2E (E_cpat vs E_cpat)` | +11.67 pp | [+5.00, +20.00] pp | 60 | 60 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Direct G SR` | -11.67 pp | [-25.00, +1.67] pp | 60 | 60 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Verify Macro-F1` | -1.52 pp | [-8.57, +4.48] pp | 70 | 43 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | +10.00 pp | [-1.41, +22.41] pp | 70 | 40 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Primary E E2E (E_cpat vs E_cpat)` | +3.33 pp | [-15.00, +20.00] pp | 60 | 60 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Direct G SR` | +6.67 pp | [-5.00, +18.33] pp | 60 | 60 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Verify Macro-F1` | +1.73 pp | [+0.00, +5.14] pp | 70 | 43 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | -10.00 pp | [-19.48, +0.00] pp | 70 | 40 | 2000 |
| `test_id` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Primary E E2E (E_cpat vs E_cpat)` | -1.67 pp | [-13.33, +11.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_sample_mean: E_cpat vs Direct G (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_sample_mean: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +11.67 pp | [+3.33, +20.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_sample_mean: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +11.67 pp | [+3.33, +20.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_sample_mean: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +11.67 pp | [+3.33, +20.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_sample_mean: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +15.71 pp | [+6.78, +25.33] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_std_sample_mean: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +15.71 pp | [+6.78, +25.33] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_std_stcot: E_cpat vs Direct G (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_stcot: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +11.67 pp | [+3.33, +20.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_stcot: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +11.67 pp | [+3.33, +20.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_stcot: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_stcot: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +24.29 pp | [+13.89, +35.21] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_std_stcot: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +24.29 pp | [+13.89, +35.21] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_std_2k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +16.67 pp | [+8.33, +26.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_2k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_2k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +13.33 pp | [+5.00, +21.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_2k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +16.67 pp | [+8.33, +26.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_std_2k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +28.57 pp | [+20.25, +37.33] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_std_2k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +28.57 pp | [+20.25, +37.33] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_2k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +25.00 pp | [+15.00, +36.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +20.00 pp | [+10.00, +30.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +20.00 pp | [+10.00, +30.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_2k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +25.00 pp | [+15.00, +36.67] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +28.57 pp | [+16.67, +40.00] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_2k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +28.57 pp | [+16.67, +40.00] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_4k: E_cpat vs Direct G (E2E SR) | `E2E SR` | +25.00 pp | [+15.00, +35.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_grammar (E2E SR) | `E2E SR` | +25.00 pp | [+15.00, +35.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_greedy (E2E SR) | `E2E SR` | +25.00 pp | [+15.00, +35.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_4k: E_cpat vs S_s_soft_tabu (E2E SR) | `E2E SR` | +25.00 pp | [+15.00, +35.00] pp | 60 | 60 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_grammar (Ctrl K2 SR) | `Ctrl K2 SR` | +22.86 pp | [+12.50, +33.33] pp | 70 | 42 | 2000 |
| `test_ood` | `within_arm` | m3_aug_noswap_4k: E_cpat vs E_greedy (Ctrl K2 SR) | `Ctrl K2 SR` | +22.86 pp | [+12.50, +33.33] pp | 70 | 42 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Direct G SR` | +61.67 pp | [+48.33, +73.33] pp | 60 | 60 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Verify Macro-F1` | +17.41 pp | [+7.41, +29.57] pp | 70 | 43 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Primary E Ctrl K2 (E_cpat vs E_greedy)` | +55.71 pp | [+39.44, +69.86] pp | 70 | 42 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m0_flan_t5_base | `Primary E E2E (E_cpat vs E_greedy)` | +75.00 pp | [+63.33, +85.00] pp | 60 | 60 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Direct G SR` | +5.00 pp | [-3.33, +13.33] pp | 60 | 60 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Verify Macro-F1` | -13.71 pp | [-22.94, -5.62] pp | 70 | 43 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | +7.14 pp | [-1.47, +16.18] pp | 70 | 42 | 2000 |
| `test_ood` | `cross_arm` | m3_std_sample_mean vs m3_std_stcot (loss ablation) | `Primary E E2E (E_cpat vs E_cpat)` | +5.00 pp | [+0.00, +11.67] pp | 60 | 60 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Direct G SR` | -15.00 pp | [-30.00, +0.00] pp | 60 | 60 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Verify Macro-F1` | -4.01 pp | [-10.95, +2.00] pp | 70 | 43 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | -10.00 pp | [-20.59, +0.00] pp | 70 | 42 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_2k vs m3_std_2k (strict 2k pair) | `Primary E E2E (E_cpat vs E_cpat)` | -6.67 pp | [-23.33, +10.00] pp | 60 | 60 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Direct G SR` | -6.67 pp | [-21.67, +8.33] pp | 60 | 60 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Verify Macro-F1` | +0.17 pp | [-4.67, +5.26] pp | 70 | 43 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Primary E Ctrl K2 (E_cpat vs E_cpat)` | -2.86 pp | [-15.15, +8.97] pp | 70 | 42 | 2000 |
| `test_ood` | `cross_arm` | m3_aug_noswap_4k vs m3_std_sample_mean (4k aug) | `Primary E E2E (E_cpat vs E_cpat)` | +5.00 pp | [-8.33, +18.33] pp | 60 | 60 | 2000 |

## 4. Controlled Repair Round-1 → Round-2 Marginal Gains

| Run | Split | Arm | Pool | N | K=1 SR | K=2 SR | Rescued | Regressed | Feasible |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `m0_flan_t5_base` | `test_id` | `E_greedy` | `none` | 70 | 22.86% | 22.86% | 0 | 0 | 51.43% |
| `m0_flan_t5_base` | `test_id` | `S_s_greedy` | `none` | 70 | 15.71% | 15.71% | 0 | 0 | 45.71% |
| `m0_flan_t5_base` | `test_ood` | `E_greedy` | `none` | 70 | 5.71% | 12.86% | 5 | 0 | 52.86% |
| `m0_flan_t5_base` | `test_ood` | `S_s_greedy` | `none` | 70 | 2.86% | 2.86% | 0 | 0 | 42.86% |
| `m0_flan_t5_base` | `test_dense` | `E_greedy` | `none` | 70 | 12.86% | 12.86% | 0 | 0 | 38.57% |
| `m0_flan_t5_base` | `test_dense` | `S_s_greedy` | `none` | 70 | 8.57% | 8.57% | 0 | 0 | 38.57% |
| `m0_flan_t5_small` | `test_id` | `E_greedy` | `none` | 70 | 27.14% | 27.14% | 0 | 0 | 57.14% |
| `m0_flan_t5_small` | `test_id` | `S_s_greedy` | `none` | 70 | 15.71% | 15.71% | 0 | 0 | 42.86% |
| `m0_flan_t5_small` | `test_ood` | `E_greedy` | `none` | 70 | 7.14% | 14.29% | 5 | 0 | 51.43% |
| `m0_flan_t5_small` | `test_ood` | `S_s_greedy` | `none` | 70 | 2.86% | 2.86% | 0 | 0 | 44.29% |
| `m0_flan_t5_small` | `test_dense` | `E_greedy` | `none` | 70 | 12.86% | 12.86% | 0 | 0 | 41.43% |
| `m0_flan_t5_small` | `test_dense` | `S_s_greedy` | `none` | 70 | 8.57% | 8.57% | 0 | 0 | 41.43% |
| `m0_bart_base` | `test_id` | `E_greedy` | `none` | 70 | 14.29% | 14.29% | 0 | 0 | 54.29% |
| `m0_bart_base` | `test_id` | `S_s_greedy` | `none` | 70 | 8.57% | 8.57% | 0 | 0 | 41.43% |
| `m0_bart_base` | `test_ood` | `E_greedy` | `none` | 70 | 7.14% | 11.43% | 3 | 0 | 52.86% |
| `m0_bart_base` | `test_ood` | `S_s_greedy` | `none` | 70 | 2.86% | 2.86% | 0 | 0 | 44.29% |
| `m0_bart_base` | `test_dense` | `E_greedy` | `none` | 70 | 17.14% | 17.14% | 0 | 0 | 44.29% |
| `m0_bart_base` | `test_dense` | `S_s_greedy` | `none` | 70 | 8.57% | 8.57% | 0 | 0 | 41.43% |
| `m3_std_sample_mean` | `test_id` | `E_cpat` | `r1_r2` | 70 | 64.29% | 80.00% | 11 | 0 | 95.71% |
| `m3_std_sample_mean` | `test_id` | `E_grammar` | `r1_r2` | 70 | 55.71% | 58.57% | 2 | 0 | 72.86% |
| `m3_std_sample_mean` | `test_id` | `E_greedy` | `r1_r2` | 70 | 55.71% | 58.57% | 2 | 0 | 72.86% |
| `m3_std_sample_mean` | `test_id` | `E_wholepath_ban` | `r1_r2` | 70 | 55.71% | 64.29% | 6 | 0 | 72.86% |
| `m3_std_sample_mean` | `test_id` | `S_s_grammar` | `none` | 70 | 21.43% | 22.86% | 1 | 0 | 52.86% |
| `m3_std_sample_mean` | `test_id` | `S_s_greedy` | `none` | 70 | 21.43% | 22.86% | 1 | 0 | 52.86% |
| `m3_std_sample_mean` | `test_id` | `S_s_soft_tabu` | `none` | 70 | 21.43% | 24.29% | 2 | 0 | 54.29% |
| `m3_std_sample_mean` | `test_ood` | `E_cpat` | `r1_r2` | 70 | 47.14% | 68.57% | 15 | 0 | 94.29% |
| `m3_std_sample_mean` | `test_ood` | `E_grammar` | `r1_r2` | 70 | 40.00% | 52.86% | 9 | 0 | 70.00% |
| `m3_std_sample_mean` | `test_ood` | `E_greedy` | `r1_r2` | 70 | 40.00% | 52.86% | 9 | 0 | 70.00% |
| `m3_std_sample_mean` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 70 | 40.00% | 57.14% | 12 | 0 | 70.00% |
| `m3_std_sample_mean` | `test_ood` | `S_s_grammar` | `none` | 70 | 18.57% | 21.43% | 2 | 0 | 57.14% |
| `m3_std_sample_mean` | `test_ood` | `S_s_greedy` | `none` | 70 | 18.57% | 21.43% | 2 | 0 | 57.14% |
| `m3_std_sample_mean` | `test_ood` | `S_s_soft_tabu` | `none` | 70 | 18.57% | 20.00% | 1 | 0 | 57.14% |
| `m3_std_sample_mean` | `test_dense` | `E_cpat` | `r1_r2` | 70 | 68.57% | 74.29% | 4 | 0 | 92.86% |
| `m3_std_sample_mean` | `test_dense` | `E_grammar` | `r1_r2` | 70 | 55.71% | 55.71% | 0 | 0 | 65.71% |
| `m3_std_sample_mean` | `test_dense` | `E_greedy` | `r1_r2` | 70 | 55.71% | 55.71% | 0 | 0 | 65.71% |
| `m3_std_sample_mean` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 70 | 55.71% | 57.14% | 1 | 0 | 65.71% |
| `m3_std_sample_mean` | `test_dense` | `S_s_grammar` | `none` | 70 | 35.71% | 35.71% | 0 | 0 | 58.57% |
| `m3_std_sample_mean` | `test_dense` | `S_s_greedy` | `none` | 70 | 35.71% | 35.71% | 0 | 0 | 58.57% |
| `m3_std_sample_mean` | `test_dense` | `S_s_soft_tabu` | `none` | 70 | 35.71% | 35.71% | 0 | 0 | 61.43% |
| `m3_std_stcot` | `test_id` | `E_cpat` | `r1_r2` | 70 | 58.57% | 71.43% | 9 | 0 | 92.86% |
| `m3_std_stcot` | `test_id` | `E_grammar` | `r1_r2` | 70 | 50.00% | 50.00% | 0 | 0 | 68.57% |
| `m3_std_stcot` | `test_id` | `E_greedy` | `r1_r2` | 70 | 50.00% | 50.00% | 0 | 0 | 68.57% |
| `m3_std_stcot` | `test_id` | `E_wholepath_ban` | `r1_r2` | 70 | 51.43% | 55.71% | 3 | 0 | 68.57% |
| `m3_std_stcot` | `test_id` | `S_s_grammar` | `none` | 70 | 31.43% | 31.43% | 0 | 0 | 54.29% |
| `m3_std_stcot` | `test_id` | `S_s_greedy` | `none` | 70 | 31.43% | 31.43% | 0 | 0 | 54.29% |
| `m3_std_stcot` | `test_id` | `S_s_soft_tabu` | `none` | 70 | 32.86% | 32.86% | 0 | 0 | 54.29% |
| `m3_std_stcot` | `test_ood` | `E_cpat` | `r1_r2` | 70 | 38.57% | 61.43% | 16 | 0 | 94.29% |
| `m3_std_stcot` | `test_ood` | `E_grammar` | `r1_r2` | 70 | 30.00% | 37.14% | 5 | 0 | 65.71% |
| `m3_std_stcot` | `test_ood` | `E_greedy` | `r1_r2` | 70 | 30.00% | 37.14% | 5 | 0 | 65.71% |
| `m3_std_stcot` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 70 | 31.43% | 45.71% | 10 | 0 | 64.29% |
| `m3_std_stcot` | `test_ood` | `S_s_grammar` | `none` | 70 | 20.00% | 25.71% | 4 | 0 | 61.43% |
| `m3_std_stcot` | `test_ood` | `S_s_greedy` | `none` | 70 | 20.00% | 25.71% | 4 | 0 | 61.43% |
| `m3_std_stcot` | `test_ood` | `S_s_soft_tabu` | `none` | 70 | 24.29% | 31.43% | 5 | 0 | 62.86% |
| `m3_std_stcot` | `test_dense` | `E_cpat` | `r1_r2` | 70 | 57.14% | 67.14% | 7 | 0 | 90.00% |
| `m3_std_stcot` | `test_dense` | `E_grammar` | `r1_r2` | 70 | 51.43% | 51.43% | 0 | 0 | 65.71% |
| `m3_std_stcot` | `test_dense` | `E_greedy` | `r1_r2` | 70 | 51.43% | 51.43% | 0 | 0 | 65.71% |
| `m3_std_stcot` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 70 | 52.86% | 57.14% | 3 | 0 | 67.14% |
| `m3_std_stcot` | `test_dense` | `S_s_grammar` | `none` | 70 | 42.86% | 42.86% | 0 | 0 | 64.29% |
| `m3_std_stcot` | `test_dense` | `S_s_greedy` | `none` | 70 | 42.86% | 42.86% | 0 | 0 | 64.29% |
| `m3_std_stcot` | `test_dense` | `S_s_soft_tabu` | `none` | 70 | 42.86% | 42.86% | 0 | 0 | 64.29% |
| `m3_std_2k` | `test_id` | `E_cpat` | `r1_r2` | 70 | 48.57% | 54.29% | 4 | 0 | 84.29% |
| `m3_std_2k` | `test_id` | `E_grammar` | `r1_r2` | 70 | 34.29% | 34.29% | 0 | 0 | 57.14% |
| `m3_std_2k` | `test_id` | `E_greedy` | `r1_r2` | 70 | 34.29% | 34.29% | 0 | 0 | 57.14% |
| `m3_std_2k` | `test_id` | `E_wholepath_ban` | `r1_r2` | 70 | 38.57% | 38.57% | 0 | 0 | 54.29% |
| `m3_std_2k` | `test_id` | `S_s_grammar` | `none` | 70 | 11.43% | 11.43% | 0 | 0 | 41.43% |
| `m3_std_2k` | `test_id` | `S_s_greedy` | `none` | 70 | 11.43% | 11.43% | 0 | 0 | 41.43% |
| `m3_std_2k` | `test_id` | `S_s_soft_tabu` | `none` | 70 | 12.86% | 14.29% | 1 | 0 | 45.71% |
| `m3_std_2k` | `test_ood` | `E_cpat` | `r1_r2` | 70 | 21.43% | 47.14% | 18 | 0 | 91.43% |
| `m3_std_2k` | `test_ood` | `E_grammar` | `r1_r2` | 70 | 15.71% | 18.57% | 2 | 0 | 54.29% |
| `m3_std_2k` | `test_ood` | `E_greedy` | `r1_r2` | 70 | 15.71% | 18.57% | 2 | 0 | 54.29% |
| `m3_std_2k` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 70 | 17.14% | 25.71% | 6 | 0 | 52.86% |
| `m3_std_2k` | `test_ood` | `S_s_grammar` | `none` | 70 | 10.00% | 10.00% | 0 | 0 | 45.71% |
| `m3_std_2k` | `test_ood` | `S_s_greedy` | `none` | 70 | 10.00% | 10.00% | 0 | 0 | 45.71% |
| `m3_std_2k` | `test_ood` | `S_s_soft_tabu` | `none` | 70 | 11.43% | 12.86% | 1 | 0 | 48.57% |
| `m3_std_2k` | `test_dense` | `E_cpat` | `r1_r2` | 70 | 37.14% | 50.00% | 9 | 0 | 78.57% |
| `m3_std_2k` | `test_dense` | `E_grammar` | `r1_r2` | 70 | 28.57% | 28.57% | 0 | 0 | 47.14% |
| `m3_std_2k` | `test_dense` | `E_greedy` | `r1_r2` | 70 | 28.57% | 28.57% | 0 | 0 | 47.14% |
| `m3_std_2k` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 70 | 31.43% | 32.86% | 1 | 0 | 47.14% |
| `m3_std_2k` | `test_dense` | `S_s_grammar` | `none` | 70 | 14.29% | 14.29% | 0 | 0 | 42.86% |
| `m3_std_2k` | `test_dense` | `S_s_greedy` | `none` | 70 | 14.29% | 14.29% | 0 | 0 | 42.86% |
| `m3_std_2k` | `test_dense` | `S_s_soft_tabu` | `none` | 70 | 14.29% | 14.29% | 0 | 0 | 44.29% |
| `m3_aug_noswap_2k` | `test_id` | `E_cpat` | `r1_r2` | 70 | 42.86% | 64.29% | 15 | 0 | 94.29% |
| `m3_aug_noswap_2k` | `test_id` | `E_grammar` | `r1_r2` | 70 | 27.14% | 27.14% | 0 | 0 | 65.71% |
| `m3_aug_noswap_2k` | `test_id` | `E_greedy` | `r1_r2` | 70 | 27.14% | 27.14% | 0 | 0 | 65.71% |
| `m3_aug_noswap_2k` | `test_id` | `E_wholepath_ban` | `r1_r2` | 70 | 31.43% | 41.43% | 7 | 0 | 64.29% |
| `m3_aug_noswap_2k` | `test_id` | `S_s_grammar` | `none` | 70 | 15.71% | 15.71% | 0 | 0 | 41.43% |
| `m3_aug_noswap_2k` | `test_id` | `S_s_greedy` | `none` | 70 | 15.71% | 15.71% | 0 | 0 | 41.43% |
| `m3_aug_noswap_2k` | `test_id` | `S_s_soft_tabu` | `none` | 70 | 15.71% | 14.29% | 0 | 1 | 40.00% |
| `m3_aug_noswap_2k` | `test_ood` | `E_cpat` | `r1_r2` | 70 | 11.43% | 37.14% | 18 | 0 | 91.43% |
| `m3_aug_noswap_2k` | `test_ood` | `E_grammar` | `r1_r2` | 70 | 8.57% | 8.57% | 0 | 0 | 54.29% |
| `m3_aug_noswap_2k` | `test_ood` | `E_greedy` | `r1_r2` | 70 | 8.57% | 8.57% | 0 | 0 | 54.29% |
| `m3_aug_noswap_2k` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 70 | 10.00% | 21.43% | 8 | 0 | 52.86% |
| `m3_aug_noswap_2k` | `test_ood` | `S_s_grammar` | `none` | 70 | 2.86% | 2.86% | 0 | 0 | 40.00% |
| `m3_aug_noswap_2k` | `test_ood` | `S_s_greedy` | `none` | 70 | 2.86% | 2.86% | 0 | 0 | 40.00% |
| `m3_aug_noswap_2k` | `test_ood` | `S_s_soft_tabu` | `none` | 70 | 2.86% | 2.86% | 0 | 0 | 40.00% |
| `m3_aug_noswap_2k` | `test_dense` | `E_cpat` | `r1_r2` | 70 | 45.71% | 62.86% | 12 | 0 | 94.29% |
| `m3_aug_noswap_2k` | `test_dense` | `E_grammar` | `r1_r2` | 70 | 31.43% | 31.43% | 0 | 0 | 62.86% |
| `m3_aug_noswap_2k` | `test_dense` | `E_greedy` | `r1_r2` | 70 | 31.43% | 31.43% | 0 | 0 | 62.86% |
| `m3_aug_noswap_2k` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 70 | 38.57% | 42.86% | 3 | 0 | 58.57% |
| `m3_aug_noswap_2k` | `test_dense` | `S_s_grammar` | `none` | 70 | 10.00% | 10.00% | 0 | 0 | 40.00% |
| `m3_aug_noswap_2k` | `test_dense` | `S_s_greedy` | `none` | 70 | 10.00% | 10.00% | 0 | 0 | 40.00% |
| `m3_aug_noswap_2k` | `test_dense` | `S_s_soft_tabu` | `none` | 70 | 10.00% | 10.00% | 0 | 0 | 38.57% |
| `m3_aug_noswap_4k` | `test_id` | `E_cpat` | `r1_r2` | 70 | 54.29% | 70.00% | 11 | 0 | 92.86% |
| `m3_aug_noswap_4k` | `test_id` | `E_grammar` | `r1_r2` | 70 | 50.00% | 52.86% | 2 | 0 | 77.14% |
| `m3_aug_noswap_4k` | `test_id` | `E_greedy` | `r1_r2` | 70 | 50.00% | 52.86% | 2 | 0 | 77.14% |
| `m3_aug_noswap_4k` | `test_id` | `E_wholepath_ban` | `r1_r2` | 70 | 51.43% | 58.57% | 5 | 0 | 75.71% |
| `m3_aug_noswap_4k` | `test_id` | `S_s_grammar` | `none` | 70 | 27.14% | 28.57% | 1 | 0 | 55.71% |
| `m3_aug_noswap_4k` | `test_id` | `S_s_greedy` | `none` | 70 | 27.14% | 28.57% | 1 | 0 | 55.71% |
| `m3_aug_noswap_4k` | `test_id` | `S_s_soft_tabu` | `none` | 70 | 28.57% | 31.43% | 2 | 0 | 58.57% |
| `m3_aug_noswap_4k` | `test_ood` | `E_cpat` | `r1_r2` | 70 | 38.57% | 65.71% | 19 | 0 | 94.29% |
| `m3_aug_noswap_4k` | `test_ood` | `E_grammar` | `r1_r2` | 70 | 32.86% | 42.86% | 7 | 0 | 70.00% |
| `m3_aug_noswap_4k` | `test_ood` | `E_greedy` | `r1_r2` | 70 | 32.86% | 42.86% | 7 | 0 | 70.00% |
| `m3_aug_noswap_4k` | `test_ood` | `E_wholepath_ban` | `r1_r2` | 70 | 35.71% | 51.43% | 11 | 0 | 70.00% |
| `m3_aug_noswap_4k` | `test_ood` | `S_s_grammar` | `none` | 70 | 20.00% | 22.86% | 2 | 0 | 57.14% |
| `m3_aug_noswap_4k` | `test_ood` | `S_s_greedy` | `none` | 70 | 20.00% | 22.86% | 2 | 0 | 57.14% |
| `m3_aug_noswap_4k` | `test_ood` | `S_s_soft_tabu` | `none` | 70 | 20.00% | 22.86% | 2 | 0 | 57.14% |
| `m3_aug_noswap_4k` | `test_dense` | `E_cpat` | `r1_r2` | 70 | 60.00% | 78.57% | 13 | 0 | 92.86% |
| `m3_aug_noswap_4k` | `test_dense` | `E_grammar` | `r1_r2` | 70 | 47.14% | 48.57% | 1 | 0 | 62.86% |
| `m3_aug_noswap_4k` | `test_dense` | `E_greedy` | `r1_r2` | 70 | 47.14% | 48.57% | 1 | 0 | 62.86% |
| `m3_aug_noswap_4k` | `test_dense` | `E_wholepath_ban` | `r1_r2` | 70 | 48.57% | 58.57% | 7 | 0 | 64.29% |
| `m3_aug_noswap_4k` | `test_dense` | `S_s_grammar` | `none` | 70 | 32.86% | 34.29% | 1 | 0 | 58.57% |
| `m3_aug_noswap_4k` | `test_dense` | `S_s_greedy` | `none` | 70 | 32.86% | 34.29% | 1 | 0 | 58.57% |
| `m3_aug_noswap_4k` | `test_dense` | `S_s_soft_tabu` | `none` | 70 | 35.71% | 37.14% | 1 | 0 | 61.43% |

## 5. Verification Breakdown by Failure Type

| Run | Split | Reason | N | Detected | Step Loc | Reason OK | Joint OK | False Accept |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `m0_flan_t5_base` | `test_id` | `collision` | 9 | 1 | 0 | 0 | 0 | 7 |
| `m0_flan_t5_base` | `test_id` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 8 |
| `m0_flan_t5_base` | `test_id` | `illegal_action` | 9 | 9 | 1 | 9 | 1 | 0 |
| `m0_flan_t5_base` | `test_id` | `goal_not_reached` | 8 | 1 | 1 | 1 | 1 | 4 |
| `m0_flan_t5_base` | `test_ood` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m0_flan_t5_base` | `test_ood` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_flan_t5_base` | `test_ood` | `illegal_action` | 9 | 9 | 1 | 9 | 1 | 0 |
| `m0_flan_t5_base` | `test_ood` | `goal_not_reached` | 8 | 0 | 0 | 0 | 0 | 7 |
| `m0_flan_t5_base` | `test_dense` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m0_flan_t5_base` | `test_dense` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 8 |
| `m0_flan_t5_base` | `test_dense` | `illegal_action` | 9 | 9 | 2 | 9 | 2 | 0 |
| `m0_flan_t5_base` | `test_dense` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 5 |
| `m0_flan_t5_small` | `test_id` | `collision` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_flan_t5_small` | `test_id` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_flan_t5_small` | `test_id` | `illegal_action` | 9 | 8 | 3 | 8 | 3 | 0 |
| `m0_flan_t5_small` | `test_id` | `goal_not_reached` | 8 | 0 | 0 | 0 | 0 | 8 |
| `m0_flan_t5_small` | `test_ood` | `collision` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_flan_t5_small` | `test_ood` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_flan_t5_small` | `test_ood` | `illegal_action` | 9 | 9 | 4 | 9 | 4 | 0 |
| `m0_flan_t5_small` | `test_ood` | `goal_not_reached` | 8 | 0 | 0 | 0 | 0 | 8 |
| `m0_flan_t5_small` | `test_dense` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m0_flan_t5_small` | `test_dense` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_flan_t5_small` | `test_dense` | `illegal_action` | 9 | 9 | 1 | 9 | 1 | 0 |
| `m0_flan_t5_small` | `test_dense` | `goal_not_reached` | 8 | 1 | 1 | 1 | 1 | 6 |
| `m0_bart_base` | `test_id` | `collision` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_bart_base` | `test_id` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_bart_base` | `test_id` | `illegal_action` | 9 | 8 | 2 | 8 | 2 | 0 |
| `m0_bart_base` | `test_id` | `goal_not_reached` | 8 | 0 | 0 | 0 | 0 | 7 |
| `m0_bart_base` | `test_ood` | `collision` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_bart_base` | `test_ood` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_bart_base` | `test_ood` | `illegal_action` | 9 | 9 | 4 | 9 | 4 | 0 |
| `m0_bart_base` | `test_ood` | `goal_not_reached` | 8 | 0 | 0 | 0 | 0 | 7 |
| `m0_bart_base` | `test_dense` | `collision` | 9 | 0 | 0 | 0 | 0 | 8 |
| `m0_bart_base` | `test_dense` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m0_bart_base` | `test_dense` | `illegal_action` | 9 | 7 | 3 | 7 | 3 | 0 |
| `m0_bart_base` | `test_dense` | `goal_not_reached` | 8 | 0 | 0 | 0 | 0 | 6 |
| `m3_std_sample_mean` | `test_id` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_std_sample_mean` | `test_id` | `out_of_bounds` | 9 | 5 | 5 | 5 | 5 | 4 |
| `m3_std_sample_mean` | `test_id` | `illegal_action` | 9 | 9 | 8 | 8 | 8 | 0 |
| `m3_std_sample_mean` | `test_id` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 6 |
| `m3_std_sample_mean` | `test_ood` | `collision` | 9 | 2 | 0 | 0 | 0 | 7 |
| `m3_std_sample_mean` | `test_ood` | `out_of_bounds` | 9 | 7 | 7 | 7 | 7 | 2 |
| `m3_std_sample_mean` | `test_ood` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_std_sample_mean` | `test_ood` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 6 |
| `m3_std_sample_mean` | `test_dense` | `collision` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m3_std_sample_mean` | `test_dense` | `out_of_bounds` | 9 | 8 | 8 | 8 | 8 | 1 |
| `m3_std_sample_mean` | `test_dense` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_std_sample_mean` | `test_dense` | `goal_not_reached` | 8 | 4 | 4 | 4 | 4 | 4 |
| `m3_std_stcot` | `test_id` | `collision` | 9 | 2 | 0 | 0 | 0 | 7 |
| `m3_std_stcot` | `test_id` | `out_of_bounds` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_std_stcot` | `test_id` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_std_stcot` | `test_id` | `goal_not_reached` | 8 | 3 | 3 | 3 | 3 | 5 |
| `m3_std_stcot` | `test_ood` | `collision` | 9 | 5 | 0 | 1 | 0 | 4 |
| `m3_std_stcot` | `test_ood` | `out_of_bounds` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_std_stcot` | `test_ood` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_std_stcot` | `test_ood` | `goal_not_reached` | 8 | 5 | 5 | 5 | 5 | 3 |
| `m3_std_stcot` | `test_dense` | `collision` | 9 | 2 | 0 | 1 | 0 | 6 |
| `m3_std_stcot` | `test_dense` | `out_of_bounds` | 9 | 8 | 8 | 8 | 8 | 1 |
| `m3_std_stcot` | `test_dense` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_std_stcot` | `test_dense` | `goal_not_reached` | 8 | 3 | 3 | 3 | 3 | 4 |
| `m3_std_2k` | `test_id` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_std_2k` | `test_id` | `out_of_bounds` | 9 | 2 | 1 | 2 | 1 | 7 |
| `m3_std_2k` | `test_id` | `illegal_action` | 9 | 8 | 7 | 8 | 7 | 1 |
| `m3_std_2k` | `test_id` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 6 |
| `m3_std_2k` | `test_ood` | `collision` | 9 | 2 | 0 | 0 | 0 | 7 |
| `m3_std_2k` | `test_ood` | `out_of_bounds` | 9 | 1 | 1 | 1 | 1 | 8 |
| `m3_std_2k` | `test_ood` | `illegal_action` | 9 | 9 | 7 | 9 | 7 | 0 |
| `m3_std_2k` | `test_ood` | `goal_not_reached` | 8 | 1 | 1 | 1 | 1 | 6 |
| `m3_std_2k` | `test_dense` | `collision` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m3_std_2k` | `test_dense` | `out_of_bounds` | 9 | 2 | 2 | 2 | 2 | 7 |
| `m3_std_2k` | `test_dense` | `illegal_action` | 9 | 9 | 8 | 9 | 8 | 0 |
| `m3_std_2k` | `test_dense` | `goal_not_reached` | 8 | 3 | 2 | 2 | 2 | 4 |
| `m3_aug_noswap_2k` | `test_id` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_aug_noswap_2k` | `test_id` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m3_aug_noswap_2k` | `test_id` | `illegal_action` | 9 | 8 | 8 | 8 | 8 | 1 |
| `m3_aug_noswap_2k` | `test_id` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 6 |
| `m3_aug_noswap_2k` | `test_ood` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_aug_noswap_2k` | `test_ood` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m3_aug_noswap_2k` | `test_ood` | `illegal_action` | 9 | 8 | 8 | 8 | 8 | 1 |
| `m3_aug_noswap_2k` | `test_ood` | `goal_not_reached` | 8 | 1 | 1 | 1 | 1 | 7 |
| `m3_aug_noswap_2k` | `test_dense` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_aug_noswap_2k` | `test_dense` | `out_of_bounds` | 9 | 0 | 0 | 0 | 0 | 9 |
| `m3_aug_noswap_2k` | `test_dense` | `illegal_action` | 9 | 8 | 8 | 8 | 8 | 1 |
| `m3_aug_noswap_2k` | `test_dense` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 5 |
| `m3_aug_noswap_4k` | `test_id` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_aug_noswap_4k` | `test_id` | `out_of_bounds` | 9 | 6 | 6 | 6 | 6 | 3 |
| `m3_aug_noswap_4k` | `test_id` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_aug_noswap_4k` | `test_id` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 6 |
| `m3_aug_noswap_4k` | `test_ood` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_aug_noswap_4k` | `test_ood` | `out_of_bounds` | 9 | 8 | 8 | 8 | 8 | 1 |
| `m3_aug_noswap_4k` | `test_ood` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_aug_noswap_4k` | `test_ood` | `goal_not_reached` | 8 | 1 | 1 | 1 | 1 | 6 |
| `m3_aug_noswap_4k` | `test_dense` | `collision` | 9 | 1 | 0 | 0 | 0 | 8 |
| `m3_aug_noswap_4k` | `test_dense` | `out_of_bounds` | 9 | 8 | 8 | 8 | 8 | 1 |
| `m3_aug_noswap_4k` | `test_dense` | `illegal_action` | 9 | 9 | 9 | 9 | 9 | 0 |
| `m3_aug_noswap_4k` | `test_dense` | `goal_not_reached` | 8 | 2 | 2 | 2 | 2 | 5 |

## 6. Deterministic Repair Case Traces

### `m0_bart_base@test_dense`
- **`p6_test_dense_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`1`)
- **`p6_test_dense_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`1`)
- **`p6_test_dense_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`2`)
- **`p6_test_dense_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`3`)

### `m0_bart_base@test_id`
- **`p6_test_id_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`2`)
- **`p6_test_id_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`1`)
- **`p6_test_id_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`5`)
- **`p6_test_id_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`3`)

### `m0_bart_base@test_ood`
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`3`)
- **`p6_test_ood_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`6`)
- **`p6_test_ood_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`1`)
- **`p6_test_ood_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`1`)

### `m0_flan_t5_base@test_dense`
- **`p6_test_dense_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`1`)
- **`p6_test_dense_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`1`)
- **`p6_test_dense_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`2`)
- **`p6_test_dense_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`3`)

### `m0_flan_t5_base@test_id`
- **`p6_test_id_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`2`)
- **`p6_test_id_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`1`)
- **`p6_test_id_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`5`)
- **`p6_test_id_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`3`)

### `m0_flan_t5_base@test_ood`
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`3`)
- **`p6_test_ood_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`6`)
- **`p6_test_ood_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`1`)
- **`p6_test_ood_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up right right right` → final=`up up up up right right right` (valid=`False`, reason=`collision`, step=`1`)

### `m0_flan_t5_small@test_dense`
- **`p6_test_dense_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up left` → final=`up up up up left` (valid=`False`, reason=`collision`, step=`1`)
- **`p6_test_dense_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`down down down right right right right` → final=`down down down right right right right` (valid=`False`, reason=`collision`, step=`1`)
- **`p6_test_dense_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`down down down right right right right right` → final=`down down down right right right right right` (valid=`False`, reason=`collision`, step=`1`)
- **`p6_test_dense_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up left` → final=`up up up left` (valid=`False`, reason=`out_of_bounds`, step=`3`)

### `m0_flan_t5_small@test_id`
- **`p6_test_id_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up left left left left` → final=`up left left left left` (valid=`False`, reason=`goal_not_reached`, step=`6`)
- **`p6_test_id_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`down down down down right right` → final=`down down down down right right` (valid=`False`, reason=`goal_not_reached`, step=`7`)
- **`p6_test_id_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`down down down left left left left left` → final=`down down down left left left left` (valid=`False`, reason=`out_of_bounds`, step=`1`)
- **`p6_test_id_generate_00004`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up right right right right` → final=`up up up right right right right` (valid=`False`, reason=`collision`, step=`3`)

### `m0_flan_t5_small@test_ood`
- **`p6_test_ood_generate_00011`** (`rescued_success`, pool=`none`, selected=`final`, stop=`executor_valid_early_stop`): init=`up up up up up up right right` → final=`up up up up up right right` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up right right right` → final=`up up up right right right` (valid=`False`, reason=`out_of_bounds`, step=`3`)
- **`p6_test_ood_generate_00002`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`up up up up left left left` → final=`up up up up left left left` (valid=`False`, reason=`goal_not_reached`, step=`8`)
- **`p6_test_ood_generate_00003`** (`unrecovered_failure`, pool=`none`, selected=`final`, stop=`max_rounds_reached`): init=`down down down down down right` → final=`down down down down down right` (valid=`False`, reason=`out_of_bounds`, step=`6`)

### `m3_aug_noswap_2k@test_dense`
- **`p6_test_dense_generate_00004`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`up left up up` → final=`up left up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00007`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`right right down down` → final=`right down right` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`left up up left up` → final=`left left up up` (valid=`False`, reason=`goal_not_reached`, step=`5`)
- **`p6_test_dense_generate_00002`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`right right right down right right right` → final=`right right right down right right` (valid=`False`, reason=`goal_not_reached`, step=`7`)

### `m3_aug_noswap_2k@test_id`
- **`p6_test_id_generate_00004`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`right right right up up right right right up` → final=`right right up up right right right up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00006`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`left down down down` → final=`left left down down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00002`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down right down right right down down right` → final=`down right down right right` (valid=`False`, reason=`goal_not_reached`, step=`6`)
- **`p6_test_id_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`left left left left left` → final=`left left left left` (valid=`False`, reason=`goal_not_reached`, step=`5`)

### `m3_aug_noswap_2k@test_ood`
- **`p6_test_ood_generate_00004`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down down down` → final=`down down down left` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00005`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down left left down down left` → final=`down left left down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`right right right up` → final=`up right up` (valid=`False`, reason=`goal_not_reached`, step=`4`)
- **`p6_test_ood_generate_00002`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`left left left up up left left up up` → final=`left left up left left up up` (valid=`False`, reason=`goal_not_reached`, step=`8`)

### `m3_aug_noswap_4k@test_dense`
- **`p6_test_dense_generate_00001`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`up up left left up` → final=`left left up up up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00007`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`right right down` → final=`right down right` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down right down right right down down` → final=`right down right right down right down` (valid=`False`, reason=`goal_not_reached`, step=`8`)
- **`p6_test_dense_generate_00006`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down left down down left` → final=`down left left left down down left` (valid=`False`, reason=`goal_not_reached`, step=`8`)

### `m3_aug_noswap_4k@test_id`
- **`p6_test_id_generate_00002`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down down right down right right down` → final=`down down right down right down right` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00015`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`up up left` → final=`left up up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00006`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`left down down left` → final=`left left down left down` (valid=`False`, reason=`goal_not_reached`, step=`6`)
- **`p6_test_id_generate_00014`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`down down down down down` → final=`right down down down down` (valid=`False`, reason=`goal_not_reached`, step=`6`)

### `m3_aug_noswap_4k@test_ood`
- **`p6_test_ood_generate_00008`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`down down left down` → final=`down left down down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00011`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`up up up up right right` → final=`up up up up right right up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`right right right up` → final=`up right up right right` (valid=`False`, reason=`goal_not_reached`, step=`6`)
- **`p6_test_ood_generate_00007`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`left left left left left up` → final=`left left left left left down` (valid=`False`, reason=`goal_not_reached`, step=`7`)

### `m3_std_2k@test_dense`
- **`p6_test_dense_generate_00002`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`right right right right` → final=`right right right right down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00004`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`up up left left` → final=`up up left` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`up up up left left` → final=`left left up up left left` (valid=`False`, reason=`collision`, step=`5`)
- **`p6_test_dense_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down down down right right right down down right` → final=`right down right right down down right` (valid=`False`, reason=`collision`, step=`6`)

### `m3_std_2k@test_id`
- **`p6_test_id_generate_00033`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`up up up up` → final=`up up up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00039`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`down down down down left left left left` → final=`down down down down left down left left left left` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`down left left left` → final=`left left left` (valid=`False`, reason=`goal_not_reached`, step=`4`)
- **`p6_test_id_generate_00002`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down down down right right right` → final=`down down down right right down` (valid=`False`, reason=`goal_not_reached`, step=`7`)

### `m3_std_2k@test_ood`
- **`p6_test_ood_generate_00006`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`right right right` → final=`right right down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00007`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`left left left left` → final=`left left left left left` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`right right right` → final=`up right up right right` (valid=`False`, reason=`goal_not_reached`, step=`6`)
- **`p6_test_ood_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`G`, stop=`max_rounds_reached`): init=`down down down left left left` → final=`down down down left left left` (valid=`False`, reason=`goal_not_reached`, step=`7`)

### `m3_std_sample_mean@test_dense`
- **`p6_test_dense_generate_00007`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down right right` → final=`right down right` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00012`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`up up right` → final=`up right up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`up up up left left` → final=`left left up up up left` (valid=`False`, reason=`goal_not_reached`, step=`7`)
- **`p6_test_dense_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down down down down right right right right` → final=`right down right down down down right right right` (valid=`False`, reason=`out_of_bounds`, step=`9`)

### `m3_std_sample_mean@test_id`
- **`p6_test_id_generate_00010`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down down down right right` → final=`down down right right down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00012`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`up up left left left` → final=`left up up left left` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`down left left left` → final=`left left left` (valid=`False`, reason=`goal_not_reached`, step=`4`)
- **`p6_test_id_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`G`, stop=`max_rounds_reached`): init=`left left left left` → final=`left left left left` (valid=`False`, reason=`goal_not_reached`, step=`5`)

### `m3_std_sample_mean@test_ood`
- **`p6_test_ood_generate_00006`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down right right` → final=`right right down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00012`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`up up up up right` → final=`up up up right up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`up right right right` → final=`up right up right right` (valid=`False`, reason=`goal_not_reached`, step=`6`)
- **`p6_test_ood_generate_00008`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`down down down left` → final=`down left down down left` (valid=`False`, reason=`goal_not_reached`, step=`6`)

### `m3_std_stcot@test_dense`
- **`p6_test_dense_generate_00002`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`right right right right` → final=`right right right right down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00007`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down right right` → final=`right down right` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_dense_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`up up up left left` → final=`left left up up left` (valid=`False`, reason=`collision`, step=`5`)
- **`p6_test_dense_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down down down down right right right right` → final=`right down right down down right right right` (valid=`False`, reason=`collision`, step=`6`)

### `m3_std_stcot@test_id`
- **`p6_test_id_generate_00002`** (`rescued_success`, pool=`g_r1_r2`, selected=`R1`, stop=`executor_valid_early_stop`): init=`down down down right right right` → final=`down down down right right down right` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00010`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`down down down right right` → final=`down down right right down` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_id_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`down left left left` → final=`left left left` (valid=`False`, reason=`goal_not_reached`, step=`4`)
- **`p6_test_id_generate_00003`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`G`, stop=`max_rounds_reached`): init=`left left left left` → final=`left left left left` (valid=`False`, reason=`goal_not_reached`, step=`5`)

### `m3_std_stcot@test_ood`
- **`p6_test_ood_generate_00012`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`up up up up right` → final=`up up up right up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00021`** (`rescued_success`, pool=`g_r1_r2`, selected=`R2`, stop=`executor_valid_early_stop`): init=`up left left left left` → final=`up left left left left up` (valid=`True`, reason=`None`, step=`None`)
- **`p6_test_ood_generate_00001`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R1`, stop=`max_rounds_reached`): init=`up right right right` → final=`up right up right right` (valid=`False`, reason=`goal_not_reached`, step=`6`)
- **`p6_test_ood_generate_00006`** (`unrecovered_failure`, pool=`g_r1_r2`, selected=`R2`, stop=`max_rounds_reached`): init=`down right right right` → final=`right right down down` (valid=`False`, reason=`out_of_bounds`, step=`4`)

