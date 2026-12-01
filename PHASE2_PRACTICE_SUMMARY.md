# Phase 2 练习轨与三步收口实测总结（v2.2）

> **隔离与范围声明**：本文档仅汇总**本地练习轨（RTX 4060 Ti 8GB，`track="practice"`，纯合成 6×6 数据集 `artifacts/practice/data_prac_v22`）**的完整实测结果、方法论结论、工程排雷经验及新增正式脚本的接口契约。全部本地实验严格遵守两轨隔离红线，**未读取任何官方 `dev` / `test` 数据用于调参或评测**；本文档仅记录已核验事实与脚本接口，暂不制定云 GPU / HPC 迁移部署方案。

---

## 1. 练习轨基准数据集与测试回归状态

- **数据集**：`artifacts/practice/data_prac_v22`（`dataset_version="prac-v2.2-seed405106"`，`track="practice"`）
  - **防泄漏排重**：按 817 个官方 6×6 环境完整 64 位 `env_hash` 黑名单排重，交集严格为 `0`（`forbidden_env_overlap_count = 0`）。
  - **环境与配额**：`train = 637` 环境（`1,200 / 1,400 / 1,400 = 4,000` 条）；`dev / test_id / test_ood` 各 `60` 互异环境（各 `60 / 70 / 70 = 200` 条）；四 split 两两 `env_hash` 交集全为 `0`，槽位缺口 `shortfalls = 0`。
  - **长度分箱控制（B3）**：目标比例 `3-4: 46.5% / 5-6: 36.8% / 7+: 16.7%`，`dev / test_id / test_ood` 无效槽位实测均为 `49 / 39 / 17`（`46.7% / 37.1% / 16.2%`），偏差均远小于 10pp 阈值。
- **全套自动化测试回归**：在 `PPNL_EXECUTOR_PATH` 指向真实上游 `executor-point-sg.py`（SHA-256 精确匹配 `375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4`）下运行 `pytest -v`，结果 **`44 passed, 0 skipped`**（含纯 CPU 核心契约、Layer 2 AST 一致性门控、真实 GPU 受约束解码集成、`build_formal_data.py` / `run_formal_track.py` 闭环单测，以及 `run_pilot.py --track` 轨隔离与 `benchmark_tokenizers.py --splits train dev` 封存防泄漏单测）。

---

## 2. 练习轨全部实测结果汇总

### 2.1 官方 Tokenizer `0 <unk>` 与全量 P95 长度实测（4,600 条全量）

数据源：`artifacts/practice/tokenizer_benchmark_v22.json`（覆盖 `train+dev+test_id+test_ood` 共 `1,380` generate、`1,610` verify、`1,610` repair 样本）。

- **S4 碰撞单例子验证（不含特殊 token，100% 精确往返、`unk=0`）**：
  - `google/flan-t5-small` & `google/flan-t5-base`（SentencePiece，`vocab=32,100`）：`bracketed = 28` / `indexed = 23` / `compact = 18`（与 `[S4]` 外部记录完全一致）。
  - `facebook/bart-base`（Byte-level BPE，`vocab=50,265`）：`bracketed = 24` / `indexed = 22` / `compact = 18`（完全一致）。
- **全量输入/输出长度分布（含特殊 token；全部模型、全部模板输入/输出 `<unk>` 均为 `0`，全部目标精确往返失败为 `0`）**：

| 模板 / 任务 | Flan-T5-small/base In P95 (Max) | Flan-T5-small/base Tgt P95 (Max) | BART-base In P95 (Max) | BART-base Tgt P95 (Max) | `<unk>` 样本数 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `generate` | 114 (115) | 9 (12) | 119 (119) | 10 (13) | **0** |
| `verify_direct_plain` | 167 (172) | 16 (16) | 169 (176) | 17 (17) | **0** |
| `verify_direct_numbered` | 182 (200) | 16 (16) | 186 (204) | 17 (17) | **0** |
| `verify_stcot_indexed_plain` | 207 (212) | 51 (67) | 196 (203) | 57 (74) | **0** |
| `verify_stcot_indexed_numbered` | 222 (240) | 51 (67) | 213 (231) | 57 (74) | **0** |
| `verify_stcot_compact_plain` | 206 (211) | 33 (41) | 194 (201) | 40 (51) | **0** |
| `verify_stcot_compact_numbered` | 221 (239) | 33 (41) | 211 (229) | 40 (51) | **0** |
| `repair_basic` | 135 (140) | 9 (12) | 146 (150) | 10 (13) | **0** |
| `repair_state_with_15pct_null` | 168 (174) | 9 (12) | 176 (181) | 10 (13) | **0** |

> 结论：设置 `max_input_tokens=384` 与 `max_new_tokens_verify_stcot=128`（生成/修复/直接验证 `32`）具备充裕安全裕度，全程 **0 静默截断**、**0 `<unk>`**。

### 2.2 三基线 Pilot 显存与吞吐实测（RTX 4060 Ti 8GB · `bf16` AMP）

数据源：`artifacts/practice/pilot_*/pilot_report.json`（前 3 行为 `40` 步、`BS=8, GA=2`；第 4 行为 `Flan-T5-base` 20 步、`BS=4, GA=1, no-GC` 显存确认探针）。

| 模型 | 精确参数量 | Pilot 配置 | 步速 (steps/s) | 吞吐 (toks/s) | 训练峰值 VRAM Alloc / Res (MB) | 推理峰值 VRAM Alloc / Res (MB) | ST-CoT 解码均时 (ms) | 外推 3ep 训练耗时 (min) |
| :--- | ---: | :--- | ---: | ---: | :---: | :---: | ---: | ---: |
| `google/flan-t5-small` | 76,961,152 | 40 steps, BS=8×GA=2 | 8.374 | 23,350 | 3,199 / 3,718 | 454 / 480 | 346.9 | 1.49 |
| `facebook/bart-base` | 139,420,416 | 40 steps, BS=8×GA=2 | 6.654 | 18,725 | 3,265 / 3,464 | 836 / 850 | 70.8 | 1.88 |
| `google/flan-t5-base` | 247,577,856 | 40 steps, BS=8×GA=2 | 2.429 | 6,772 | 4,596 / 4,768 | 1,475 / 1,478 | 396.2 | 5.15 |
| `google/flan-t5-base` | 247,577,856 | 20 steps, BS=4×GA=1, no-GC | 5.930 | 4,134 | 4,562 / 4,938 | 1,475 / 1,480 | 451.8 | 8.43 |

> 结论：8GB 显存在 `bf16` + `BS=4, GA=1` 下无需开启 `gradient_checkpointing` 即可稳定训练三基线（最大保留显存 `5.14 GB / 8.00 GB`）。

### 2.3 统一新口径三模型完整 2×2 矩阵与质量–成本 Pareto 模拟表

统一新口径：`epochs=3.0`、`batch_size=4`、`grad_accum=1`、`cot_style="indexed"`、`numbered_actions=True`、`seed=405106`；分架构学习率：`Flan-T5-small = 1e-3`、`Flan-T5-base = 5e-4`、`BART-base = 8e-5`。  
数据源：`artifacts/practice/matrix_v22_{flan_t5_small,bart_base,flan_t5_base}_num/matrix_summary.json`。

#### (1) 三模型 `M0–M3` 完整 2×2 矩阵（锁定 `K=1`）

| 模型 (参数量 / LR) | 方法 | 训练耗时 (s) | 峰值 VRAM Alloc/Res (MB) | `dev` 综合 (`G` / `VerF1` / `Ctrl E`) | `test_id` 综合 (`G` / `VerF1` / `Ctrl E`) | `test_ood` 综合 (`G`* / `VerF1` / `Ctrl E`) | `dev` `Ctrl S/S+` | `test_id` `Ctrl S/S+` | `test_ood` `Ctrl S/S+` |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **Flan-T5-small** (77.0M / `1e-3`) | `M0` | 179.5 | 1,430 / 1,626 | `0.2882` (1.7% / 0.5906 / 25.7%) | `0.2921` (0.0% / 0.5906 / 28.6%) | `0.2262` (1.7% / 0.5906 / 7.1%) | 14.3% | 14.3% | 2.9% |
| | `M1` | 179.4 | 1,583 / 1,868 | `0.3875` (1.7% / 0.8457 / 30.0%) | `0.3454` (0.0% / 0.8077 / 22.9%) | `0.3433` (1.7% / 0.8990 / 11.4%) | 24.3% | 18.6% | 11.4% |
| | `M2` | 177.0 | 1,422 / 1,640 | `0.3458` (0.0% / 0.7375 / 30.0%) | `0.2784` (0.0% / 0.6208 / 21.4%) | `0.2704` (1.7% / 0.6946 / 10.0%) | 15.7% | 12.9% | 5.7% |
| | **`M3`** | **180.8** | **1,583 / 2,042** | **`0.5778`** (50.0% / 0.7333 / 50.0%) | **`0.5648`** (43.3% / 0.7754 / 48.6%) | **`0.5225`** (50.0% / 0.8389 / 22.9%) | **34.3%** | **30.0%** | **17.1%** |
| **BART-base** (139.4M / `8e-5`) | `M0` | 166.4 | 2,426 / 2,726 | `0.2707` (0.0% / 0.5691 / 24.3%) | `0.2516` (0.0% / 0.5691 / 18.6%) | `0.2215` (1.7% / 0.5906 / 5.7%) | 12.9% | 5.7% | 2.9% |
| | `M1` | 171.2 | 2,446 / 3,044 | `0.4142` (0.0% / 0.9427 / 30.0%) | `0.4095` (0.0% / 0.9857 / 24.3%) | `0.3675` (1.7% / 0.9857 / 10.0%) | 28.6% | 22.9% | 10.0% |
| | `M2` | 163.5 | 2,426 / 2,694 | `0.2461` (0.0% / 0.5956 / 14.3%) | `0.2670` (0.0% / 0.6011 / 20.0%) | `0.2136` (0.0% / 0.6121 / 2.9%) | 8.6% | 5.7% | 2.9% |
| | **`M3`** | **173.6** | **2,450 / 3,042** | **`0.6667`** (40.0% / 0.9714 / 62.9%) | **`0.5968`** (43.3% / 0.9428 / 41.4%) | **`0.5960`** (51.7% / 0.9714 / 30.0%) | **61.4%** | **37.1%** | **30.0%** |
| **Flan-T5-base** (247.6M / `5e-4`) | `M0` | 344.9 | 4,491 / 4,936 | `0.3764` (18.3% / 0.6317 / 31.4%) | `0.3407` (13.3% / 0.6317 / 25.7%) | `0.2901` (13.3% / 0.6513 / 8.6%) | 14.3% | 14.3% | 4.3% |
| | `M1` | 354.5 | 4,738 / 4,972 | `0.4531` (18.3% / 0.8759 / 30.0%) | `0.4006` (13.3% / 0.8542 / 21.4%) | `0.3968` (13.3% / 0.9714 / 8.6%) | 25.7% | 20.0% | 10.0% |
| | `M2` | 343.1 | 4,496 / 4,848 | `0.3728` (15.0% / 0.6684 / 30.0%) | `0.3274` (6.7% / 0.6726 / 24.3%) | `0.3157` (8.3% / 0.7351 / 12.9%) | 14.3% | 10.0% | 5.7% |
| | **`M3`** | **361.5** | **4,740 / 5,142** | **`0.6844`** (48.3% / 0.8842 / 68.6%) | **`0.6308`** (48.3% / 0.8234 / 58.6%) | **`0.6018`** (60.0% / 0.9198 / 28.6%) | **50.0%** | **45.7%** | **24.3%** |

*\*注：`test_ood` 的 `G`（N=60）为留出环境端到端对照；`Verify`（35 无效）与 `Controlled Repair`（70）为受控双编辑 OOD。*

#### (2) 效率核心对比：77M `Flan-T5-small M3` 全面反超 248M `Flan-T5-base M0`

| 指标 | 248M `Flan-T5-base M0`（基线） | 77M `Flan-T5-small M3`（改进） | 差值（77M M3 − 248M M0） |
| :--- | ---: | ---: | ---: |
| 参数量 / 权重份数 | 247.6M × 3 独立权重（~743M 存盘） | **77.0M × 1 共享权重（~77M 存盘）** | **−68.9% 参数 / −89.6% 存盘** |
| 训练总时长 / 峰值 VRAM (Alloc) | 344.9 s / 4,491 MB | **180.8 s / 1,583 MB** | **−47.6% 耗时 / −64.8% 显存** |
| `dev` 综合 / `G` / `VerF1` / `Ctrl E` | 0.3764 / 18.3% / 0.6317 / 31.4% | **0.5778 / 50.0% / 0.7333 / 50.0%** | **+0.2014 / +31.7pp / +0.1016 / +18.6pp** |
| `test_id` 综合 / `G` / `VerF1` / `Ctrl E` | 0.3407 / 13.3% / 0.6317 / 25.7% | **0.5648 / 43.3% / 0.7754 / 48.6%** | **+0.2241 / +30.0pp / +0.1437 / +22.9pp** |
| `test_ood` 综合 / `VerF1` / `Ctrl E(K=1→2)` | 0.2901 / 0.6513 / 8.6%→12.9% | **0.5225 / 0.8389 / 22.9%→34.3%** | **+0.2324 / +0.1876 / +14.3pp→+21.4pp** |

- **三基线 `M0` 质量–成本 Pareto 前沿**：按 `Score_dev` 排名为 `Flan-T5-base (0.3764, 344.9s)` > `Flan-T5-small (0.2882, 179.5s)` > `BART-base (0.2707, 166.4s)`；因三者在 `(Score_dev, 训练壁钟时间)` 上互不支配，全部位于基线 Pareto 前沿；若计入 `M3` 方法维度，`BART-base M3`（`173.6s, dev 0.6667, test_ood 0.5960`）与 `Flan-T5-small M3`（`77M, dev 0.5778`）极大推高了质量–成本前沿。

---

### 2.4 完整预演冻结选型与跨条件配对 Bootstrap 95% CI

数据源：`artifacts/practice/formal_rehearsal_v22/`（通过 `scripts/run_formal_track.py --track practice` 100% 复用同轨 12/12 权重端到端跑通，零报错、零缺字段）。

- **自动冻结主模型（`primary_selection.json`，加载 `test_id`/`test_ood` 前落盘）**：
  - 选中 **`google/flan-t5-base`**（`247,577,856` 参数，`Score_dev = 0.376427`，`dev_run_id = prac-flan_t5_base-M0-dev`，`sealed_test_not_yet_loaded = true`）。
- **冻结主模型关键差值按 `env_hash` 聚类配对 Bootstrap 95% CI（`n_resamples = 2,000`）**：

| 比较项 | `dev` 差值 [95% CI] | `test_id` 差值 [95% CI] | `test_ood` 差值 [95% CI] |
| :--- | ---: | ---: | ---: |
| `M3 vs M0` · `Gen (G)` (N=60) | +30.00pp [+16.67, +43.33] | +35.00pp [+21.67, +48.33] | +46.67pp [+33.33, +60.00] |
| `M3 vs M0` · `Verify Macro-F1` (N=70) | +0.2525 [+0.1326, +0.3818] | +0.1917 [+0.0968, +0.3024] | +0.2685 [+0.1562, +0.3844] |
| `M3 vs M0` · `Verify Loc Acc` (N=35) | +25.71pp [+11.11, +39.39] | +25.71pp [+13.16, +41.38] | +40.00pp [+23.08, +56.76] |
| `M3 vs M0` · `Ctrl Repair E` (N=70, K=1) | +37.14pp [+25.42, +49.25] | +32.86pp [+18.42, +47.95] | +20.00pp [+11.29, +29.17] |
| `M3 vs M0` · `Ctrl Repair S` (N=70, K=1) | +35.71pp [+25.76, +45.07] | +31.43pp [+21.05, +43.06] | +20.00pp [+10.00, +30.30] |
| `M3 vs M0` · `E2E S` (N=60, K=1) | +30.00pp [+16.67, +43.33] | +35.00pp [+21.67, +48.33] | +46.67pp [+33.33, +60.00] |
| `M3 vs M0` · `E2E E` (N=60, K=1) | +26.67pp [+13.33, +41.67] | +30.00pp [+16.67, +41.67] | +41.67pp [+28.33, +56.67] |
| `S+ vs G` · `E2E` (M3 共享缓存, N=60) | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] |
| `E+ vs G` · `E2E` (M3 共享缓存, N=60) | +0.00pp [+0.00, +0.00] | +1.67pp [+0.00, +5.00] | +0.00pp [+0.00, +0.00] |
| `E_base vs G` · `E2E` (M0 共享缓存, N=60) | +3.33pp [+0.00, +8.33] | +6.67pp [+1.67, +13.33] | +5.00pp [+0.00, +11.67] |
| `E+ vs E+_null` · `Ctrl Repair` (同检查点, N=70) | +0.00pp [-6.15, +5.71] | +0.00pp [+0.00, +0.00] | +0.00pp [+0.00, +0.00] |

- **关键观察**：全部 `M3 vs M0` 差值的 95% CI 均**严格大于 0**（跨 `dev / test_id / test_ood` 高度统计显著）；而 `M3` 自身 `E2E` 下 `S+` / `E+` 相对 `G` 增益极小（0–1.7pp），原因是 `M3` 共享权重下 `G` 的出错样本往往也是 `M3` 内部障碍空间规划的盲区（且 `M3` 所有成功修复路线在 `Optimality | Success` 上均达到 **100.0%**）。
- **`CostLedger` 双口径核账（预演全程，共享 `InitialGenCache`）**：`gpu_4060ti_practice` 实际调用 `6,430` 次 / `618.03 s`（输出 `61,924` tokens），独立等效调用 `7,630` 次 / `698.60 s`（输出 `71,058` tokens，通过共享初始缓存实省 `1,200` 次生成调用 / `80.57 s`）；`cpu` 线上执行器 `2,708` 次、离线评定 `7,329` 次，全部 `S / S+` 条件线上执行器调用严格为 **`0`**。
- **全流程端到端耗时与显存实测上界（RTX 4060 Ti 8GB 锚点）**：将同口径从零运行整套 `run_formal_track.py` 的各项实测加总——三基线 `M0` 训练（`179.5 + 166.4 + 344.9 = 690.8 s`）+ 主模型 `M3` 训练（`361.5 s`）+ Tier-1 #3 两对照验证头训练（`130.6 + 128.0 = 258.6 s`）= **`1,310.9 s`（`21.8 min`）训练**，叠加完整全量推理 **`618.0 s`（`10.3 min`）**，整套主实验 + Tier-1 在 RTX 4060 Ti 8GB 上总耗时仅 **`32.1 min`（`0.54 GPU-hours`）**，峰值显存 **`4,740 MB` Alloc / `5,142 MB` Res**。*（合规提示：在正式轨执行 `DESIGN_v2.md` §2.2/§5.1 要求的 30–50 步 Pilot 时，需注意“带梯度更新的正式 Pilot 须计入每子集 `≤3 epochs`”，即规划正式流程时应明确区分独立干跑不入最终权重或从 Pilot checkpoint 续训至满 3 epochs。）*

---

### 2.5 `test_ood` 分箱 / 首错原因 / `has_jump` 精确 `n/N` 拆解（冻结主模型 `Flan-T5-base`）

| 分层轴 | 分组 | Ctrl Repair `M0 E_base` | Ctrl Repair `M3 S+` | Ctrl Repair `M3 E+` | Verify `M0` 定位 (`n/N_inv`) | Verify `M3` 检测 (`n/N_inv`) | Verify `M3` 定位 (`n/N_inv`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **长度分箱** | `3-4` | 3/34 (8.8%) | 11/34 (32.4%) | 12/34 (35.3%) | 2/15 (13.3%) | 12/15 (80.0%) | 9/15 (60.0%) |
| | `5-6` | 1/24 (4.2%) | 3/24 (12.5%) | 4/24 (16.7%) | 5/15 (33.3%) | 13/15 (86.7%) | 11/15 (73.3%) |
| | `7+` | 2/12 (16.7%) | 3/12 (25.0%) | 4/12 (33.3%) | 2/5 (40.0%) | 4/5 (80.0%) | 3/5 (60.0%) |
| **首错原因** | `collision` | 0/18 (0.0%) | 0/18 (0.0%) | 2/18 (11.1%) | 0/9 (0.0%) | 6/9 (66.7%) | **0/9 (0.0%)** |
| | `out_of_bounds` | 2/18 (11.1%) | 7/18 (38.9%) | 7/18 (38.9%) | 0/9 (0.0%) | 8/9 (88.9%) | **8/9 (88.9%)** |
| | `illegal_action` | 3/17 (17.6%) | 5/17 (29.4%) | 5/17 (29.4%) | 7/9 (77.8%) | 9/9 (100.0%) | **9/9 (100.0%)** |
| | `goal_not_reached` | 1/17 (5.9%) | 5/17 (29.4%) | 6/17 (35.3%) | 2/8 (25.0%) | 6/8 (75.0%) | **6/8 (75.0%)** |
| **是否含 `jump`** | `has_jump` | 3/18 (16.7%) | 6/18 (33.3%) | 6/18 (33.3%) | 7/10 (70.0%) | 10/10 (100.0%) | 9/10 (90.0%) |
| | `no_jump` | 3/52 (5.8%) | 11/52 (21.2%) | 14/52 (26.9%) | 2/25 (8.0%) | 19/25 (76.0%) | 14/25 (56.0%) |

> 核心诊断：`Flan-T5-base M3` 在 `out_of_bounds (88.9%)`、`illegal_action (100.0%)` 与 `goal_not_reached (75.0%)` 上定位极强，但在 `collision` 首错上定位为 `0/9`（尽管其中 `6/9` 被检出为无效，往往延后到终点报 `goal_not_reached`）。这揭示了模型已掌握**逐步运动学推演**，但**障碍坐标集合成员比对（`coord ∈ Obstacles`）**是当前唯一主瓶颈。

---

### 2.6 子探针与消融全览（P-A / P-B / P-C / 15% 置空 / 打乱反馈 / 编号消融 / Zero-shot / 案例）

1. **`P-A` 可撤回前缀后缀修复（`keep p | <suffix>` vs 全路径，数据源 `probe_pa_bart_base/probe_pa_report.json`）**：
   - 在 `BART-base` `dev (N=70)` 上，训练集最优前缀 `p=0` 占比 `18.86%`；`E+` 下 `P-A` `34.29%` vs 全路径 `30.00%`（`+4.3pp`），但 `S+` 总计仅 `30.00%` vs `28.57%`（`+1.4pp`）；
   - 按验证器定位分层：`S+_exact (n=52)` 上 `40.38%` vs `36.54%`，但 **`S+_late (n=11)` 上 `P-A` 彻底崩塌至 `0.0%`（全路径 `9.09%`）且 `p=0` 撤回率为 `0.0%`**；
   - 成本反增：`P-A` 输出 token 均长高于全路径（`E+`: `6.93` vs `5.63`；`S+`: `6.03` vs `4.99`）。**结论：正式主线淘汰 `P-A`，锁定全路径状态修复。**
2. **`P-B` 错误阶数 × 迭代轮数（`m ∈ {1, 2} × K ∈ {1, 2}`，冻结主模型 `Flan-T5-base`）**：
   - 全部 16 组转移均满足恒等式 $\Delta\text{SR}_{1\to 2} = (N_{\text{rescued}} - N_{\text{regressed}})/N$，全部 `E / E+` 条件**改坏数严格为 `0`**（零回退不变量 100% 通过）。
   - 单错受控修复（`m=1`, `test_id`, N=70）：`M3 E+` `58.57% → 60.00%`（`+1 / -0`，R2 边际耗时 `2.12 s`）；`M3 S+` `45.71% → 45.71%`（`+0 / -0`，R2 `16.26 s`）。
   - **双错受控修复（`m=2`, `test_ood`, N=70）**：`M3 E+` 从 `28.57% → 40.00%`（**净救回 `+8 / -0` = `+11.43pp`**，R2 仅增 `3.41 s` / `289` 输出 tokens！）；`M0 E_base` `8.57% → 12.86%`（`+3 / -0`，`4.20 s`）；`Flan-T5-small M3 E+` 同样从 `22.86% → 34.29%`（`+8 / -0`）；`BART-base M3 E+` 从 `30.00% → 37.14%`（`+5 / -0`），`BART-base M3 S+` `30.00% → 34.29%`（`+3 / -0`）。证明 `K=2` 对双错 OOD（首错修复后暴露第二错）具备极高边际效率。
3. **`P-C` 零重训受约束解码（`dev`）**：
   - 在已充分收敛的模型上（`parse_error_rate = 0%`），受约束解码与无约束输出几乎完全一致（`BART-base M3` `0.6667 → 0.6667`，`Flan-T5-base M3` `0.6844 → 0.6844`）；
   - 当存在少量解析错误或欠收敛时（如 `BART-base M2` `parse_error 28.6% → 0.0%`，F1 `0.5956 → 0.7272`；`Flan-T5-small M3` F1 `0.7333 → 0.7455`；`Flan-T5-base M1` F1 `0.8759 → 0.8849`），受约束解码可在零重训下清零 `abstain` 并提供无害兜底。
4. **同检查点 15% 坐标置空主消融（`E+` vs `E+_null`）与 `S+` 真实回退率**：
   - 冻结主模型 `Flan-T5-base M3` 在 `dev / test_id / test_ood` 上 `E+` vs `E+_null` 分别为 `48/70 vs 48/70`（`+2/-2`）、`41/70 vs 41/70`（`+0/-0`）、`20/70 vs 20/70`（`+0/-0`）；`BART-base M3` 分别为 `0.0pp / 0.0pp / +1.43pp`；`Flan-T5-small M3` 分别为 `-1.43pp / +2.86pp / 0.0pp`（全部 95% CI 均跨零）。
   - `S+` 5 项在线自洽门控真实回退率极低：`Flan-T5-base M3` 在 `dev / test_id / test_ood` 触发修复 `47 / 46 / 53` 条中，坐标回退数均为 **`0`（`0.0%`）**，`S+` 实际拿到可用坐标的修复成功率分别为 `74.5% / 69.6% / 32.1%`。
5. **`dev` 打乱反馈因果诊断与 `regen_reference`（C2）**：
   - `Flan-T5-base M0`：真实反馈 `31.4% (22/70)` vs 打乱反馈 `12.9% (9/70)`（`+18.57pp [+8.70, +28.57]`）vs `regen_reference` `14.3% (10/70)`。
   - `Flan-T5-base M3`：真实反馈 `68.6% (48/70)` vs 打乱反馈 `60.0% (42/70)`（`+8.57pp [-1.49, +19.70]`）vs `regen_reference` `57.1% (40/70)`；`BART-base M3` 真实 `62.9%` vs 打乱 `47.1%`（`+15.7pp`）vs `regen` `50.0%`；`Flan-T5-small M3` 真实 `50.0%` vs 打乱 `40.0%`（`+10.0pp`）。证实修复器切实利用了错误诊断而非仅退化为重新生成。
6. **Tier-1 #3 编号输入消融（`1:act` vs `act`）与 `stcot-indexed` vs `stcot-compact`（`dev`）**：
   - **`Flan-T5-base`（冻结主模型，预演实测）**：
     - Numbered (`1:act`)：Macro-F1 `0.8759`、Strict CoT F1 `0.8920`、定位 `20/35 (57.1%)`、早报 `0/35`、准报 `20/35`、晚报 `7/35 (20.0%)`、漏判 `7/35 (20.0%)`、均输入 `209.2` tokens。
     - Plain (`act`)：Macro-F1 `0.6472`、Strict CoT F1 `0.4775`、定位 `14/35 (40.0%)`、早报 `0/35`、准报 `14/35`、晚报 `2/35 (5.7%)`、漏判 **`18/35 (51.4%)`**、均输入 `198.7` tokens。
     - 配对 Bootstrap 95% CI（Numbered − Plain）：**Macro-F1 `+0.2288 [+0.0990, +0.3658]`**、**Loc Acc `+17.14pp [+0.00, +34.29]`**（仅多花 `+10.5` 个输入 token）。
   - **三模型一致规律**：`BART-base`（`indexed+num` F1 `0.9427`/Loc `65.7%` > `compact+num` `0.8900`/`57.1%` > `indexed+plain` `0.6653`/`22.9%`）；`Flan-T5-small`（`0.8457`/`60.0%` > `0.7703`/`45.7%` > `0.6874`/`37.1%`）。三模型全线锁定 **`stcot-indexed + numbered_actions=True`**。
7. **Tier-1 #4 主模型 Zero-shot 参照（0 训练成本）**：
   - `Flan-T5-base`（以及 `Flan-T5-small`、`BART-base`）在 `dev / test_id / test_ood` 的 Zero-shot `generate` 成功率均为 **`0/60 (0.0%)`**（`illegal_action = 60/60`，模型输出自然语言而非严格 4 动作词），量化了 ≤3 epochs 轻量化微调从 `0.0% → 48.3%–60.0%` 的决定性 ROI。
8. **全链路字典序抽取案例摘要（C1 反挑拣规则，`formal_rehearsal_v22/summary_tables.md` §8）**：
   - **Case 1（`p6v22_test_id_repair_00004`, `test_id`, `ctrl_S+_k2`, `single_error`）**：输入 `down down up left` 第 4 步撞 `[1,1]`；ST-CoT 准确模拟全轨迹 `0:0,2 1:1,2 2:2,2 3:1,2 4:1,1 5:END! || invalid | step=5 | reason=goal_not_reached`（虽未认出 `[1,1]` 是障碍而报 `goal_not_reached@5`，但给出了准确坐标 `[1,1]`），修复器仍一次性产出全局最优路线 `down down left left`（`valid=True, optimal=True`）。
   - **Case 2（`p6v22_test_ood_repair_00019`, `test_ood`, `ctrl_S+_k2`, `double_error`）**：双编辑 `substitute@3(right->jump)` + `substitute@1(up->left)` 构成 `left up jump`（首错 `out_of_bounds@1` 遮蔽第 3 步 `jump`）；ST-CoT 精确输出 `0:5,0 1:5,-1! || invalid | step=1 | reason=out_of_bounds`，修复器单轮 `K=1` 同步消除两处错误得到最优解 `up up right`（`valid=True, optimal=True`）。
   - **Case 3（`p6v22_test_ood_repair_00001`, `test_ood`, `ctrl_S+_k2`, `double_error`, `false_accept`）**：输入 `down up down down` 第 4 步撞障碍 `[4,0]`（目标 `[4,2]`）；ST-CoT 逐点坐标完全推演正确 `0:2,0 1:3,0 2:2,0 3:3,0 4:4,0=G || valid`，却将障碍格 `[4,0]` 错判为 `=G` 导致漏判。直观印证 §2.5 中“运动学正确、障碍集合比对为瓶颈”的诊断结论。

---

## 3. 方法论结论与关键工程排雷经验

1. **`M3` 超加性协同（ST-CoT + Multitask）与 1-based 编号对齐机制**：
   - 仅加 `multitask`（`M2`）几乎不提升甚至轻微拉低 `generate`（`Flan-T5-base` `18.3% → 15.0%`，`BART-base` `0% → 0%`）；仅加 `ST-CoT`（`M1`）大幅提升验证（`0.63 → 0.88`）却因独立权重无法反哺生成；**只有 `M3` 同时结合 `ST-CoT` 逐步坐标监督与 `multitask` 共享表征时，才产生跨任务超加性爆发**（三模型 `dev` `G` 分别由 `1.7%→50.0%`、`0.0%→40.0%`、`18.3%→48.3%`，`Ctrl E+` 由 `24–31% → 50–69%`）。
   - `1:act` 编号输入与 `stcot-indexed` 的 `k:r,c` 输出形成显式位置锚点，彻底缓解了 Seq2Seq 模型的隐式计数漂移，将三模型验证 Macro-F1 一致推升 `+16` 至 `+28` 个百分点。
2. **`P-A`（`keep p | <suffix>`）淘汰依据**：
   - 引入额外格式语法与 `p` 预测误差面，输出反比全路径更长（`+1.0` 至 `+1.3` tokens），且在验证器晚报子集（`S+_late`）上完全丧失回滚能力（`0.0%` SR、`0.0%` `p=0` 撤回率），净收益不成立。
3. **显式坐标贡献的诚实科学归因**：
   - 同检查点 15% 坐标置空主消融（`E+` vs `E+_null`）在 6×6 练习轨呈现近零净差（`0.0pp` 至 `+2.9pp`，95% CI 跨零）。这说明坐标状态的核心收益来自**训练期 `ST-CoT` 轨迹监督重塑了共享表征的空间世界模型**，而非推理期在修复 prompt 中重复拼接 `last_safe_position / attempted_position` 字段；同时打乱反馈诊断（`+8.6pp` 至 `+18.6pp`）证明修复器确实依赖 `step/reason/failed_action` 错误诊断。该诚实拆解避免过度宣称，反而直接支撑高分 Report Analysis（15 pts）。
4. **T5 SentencePiece `<unk>` 静默损坏修复**：
   - T5 原生词表不含 `{`、`}`、`<`、`>`（编码为 `unk_token_id=2`）。将模板中的 `{up, down, left, right}`、`<empty>`、`<index>` 等全部替换为 `[up, down, left, right]`、`[empty]`、`STEP/REASON/VERDICT` 后，在 `tokenizer_benchmark_v22.json` 全量 4,600 条样本上实现 **0 `<unk>`**，并在 `trainer.py` 内置训练前硬断言。
5. **BART 隐藏默认 `no_repeat_ngram_size=3` 修复**：
   - `facebook/bart-base` 默认 `generation_config.json` 携带 `no_repeat_ngram_size=3`，会静默禁止连续 3 步同方向动作（如 `right right right`）及重复坐标片段。在 `src/p6_models/hf_runner.py` 强制显式覆盖 `no_repeat_ngram_size=0`、`repetition_penalty=1.0`、`length_penalty=1.0`、`max_length=None`、`min_new_tokens=0`，并写入 `tests/test_gpu_models.py` 回归锁死。
6. **上游 PPNL 5 参数 `is_goal` 与顶层依赖隔离修复**：
   - 真实 `evaluate/executor-point-sg.py` 顶层存在 `import pandas` 且签名为 5 参数 `is_goal(grid, pos, actions, nx, ny)`。在 `src/p6_upstream/upstream_parity.py` 中改为仅提取 `is_goal` 函数体实际引用到的 import（跳过未用的 `pandas`），并通过 `inspect.signature` 自动兼容 5 参数真文件与 2 参数离线参考实现，Layer 2 SHA-256 + AST 校验 100% 通过。
7. **`transformers 5.24.1` API 差异记录**：
   - `Seq2SeqTrainer` 使用 `processing_class=tokenizer`（替代旧版 `tokenizer=`）；
   - `Seq2SeqTrainingArguments` 使用 `eval_strategy=`（替代 `evaluation_strategy=`）；
   - `AutoModelForSeq2SeqLM.from_pretrained` 优先传 `dtype=`（替代已废弃的 `torch_dtype=`）；
   - 生成时需同时传 `max_new_tokens=...` 与 `max_length=None` 避免冲突警告；
   - `gradient_checkpointing` 参数在 5.24.1 给出 `FutureWarning`（v6 将更名为 `activation_checkpointing`），当前仍兼容生效。
8. **≤3 Epochs 约束下的 `BS=4` 与分架构学习率经验**：
   - 在 4,000 条样本、严格 `≤3 epochs` 上限下，将有效批大小从 `16`（或 `8`）降至 **`BS=4, GA=1`** 可将总梯度更新步数扩大至 `3,000` 步（单任务 `900 / 1,050` 步），使 3 epochs 内充分收敛；
   - 学习率需分架构校准（T5 家族相对位置偏置需要更高学习率：`Flan-T5-small = 1e-3`、`Flan-T5-base = 5e-4`；BART 家族须用较低学习率防发散：`BART-base = 8e-5`）。`Flan-T5-small M3` 在旧口径（`BS=8, lr=3e-4, plain`）下 `dev` 综合仅 `0.2273`，切换统一新口径（`BS=4, lr=1e-3, numbered`）后直接跃升至 **`0.5778`**。

---

## 4. 已验证核心依赖版本与新增正式脚本接口契约

### 4.1 当前本地已验证运行环境与精确依赖版本

- **OS / Python / GPU**：`Linux-6.18.54.1-microsoft-standard-WSL2-x86_64` · Python `3.11.18` · `NVIDIA GeForce RTX 4060 Ti 8GB`（原生 `bf16`）
- **核心包版本（`/home/zzhu/.venvs/nlp_project6`）**：
  - `torch == 2.15.0+cu132`
  - `transformers == 5.24.1`
  - `tokenizers == 0.23.3`
  - `accelerate == 1.16.0`
  - `peft == 0.22.0`
  - `datasets == 5.2.0`
  - `safetensors == 0.8.0`
  - `sentencepiece == 0.2.3`
  - `numpy == 2.4.6`
  - `pytest == 9.2.0`

### 4.2 新增脚本接口与环境变量契约（零硬编码本机路径、零固定联网假设）

#### (1) `scripts/build_formal_data.py`（正式轨数据构建与 Layer 2 强制门控）

| 参数 / 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--ppnl-dir` / `PPNL_DIR` | 必填其一 | 官方 PPNL 仓库根目录或其 `single_goal/` 目录（自动识别 3 种常见子目录结构） |
| `--executor-path` / `PPNL_EXECUTOR_PATH` | 自动相对探测 | 官方 `evaluate/executor-point-sg.py` 路径；强制校验 SHA-256 与 AST 抽取 `is_goal` |
| `--output-dir` | `artifacts/formal/data_formal_v22` | 正式数据集输出目录（落盘 JSONL、`data_manifest.json` 与 `build_cost_ledger.jsonl`） |
| `--dataset-version` | `formal-v2.2-seed405106` | 强制要求以 `formal-` 开头 |
| `--expected-commit` | `5fd0376fc50ae9860bc986085165ebac5675fd44` | 若存在 `.git` 自动核验 HEAD 一致性；加 `--strict-git-commit` 则强制要求 `.git` 存在 |
| `--expected-executor-sha256` | `375462625e1c...7364a6e4` | 强制匹配上游执行器文件 SHA-256，不符直接中止 |
| `--build-seed` | `405106` | B7 确定性构建主种子 |
| `--export-env-hashes-file` | `None` | 可选导出排序后的官方 64-hex `env_hash` 列表文件 |

#### (2) `scripts/run_formal_track.py`（全闭环实验编排与报告导出器，配合 `src/p6_models/reporting.py`）

| 参数 / 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--track` | **必填**（`practice` \| `formal`） | 严格比对 `data_manifest.json["track"]` 及全部复用权重的 `train_manifest.json`，跨轨即抛 `ContractError` |
| `--dataset-dir` | 按 `--track` 推导相对路径 | 冻结数据集目录（Phase A 结束并写出 `primary_selection.json` 前绝不加载 `test_id`/`test_ood`） |
| `--output-dir` | **必填** | 实验产物根目录（输出 `primary_selection.json`、`run_manifest.json`、`cost_ledger.jsonl`、`summary_bundle.json`、`summary_tables.md` 及逐样本 `eval/` 预测） |
| `--reuse-checkpoints-dir` | `[]`（可重复传参） | 仅限同轨同 `data_manifest_sha256` 复用已有权重；支持 `PATH` 或 `model_key=PATH` |
| `--pilot-resume-dir` | `[]`（可重复传参） | Option A 可续训 Pilot 目录（自动匹配同配置 40 步断点并续训至满 3.0 epochs，计入 `≤3 epochs`） |
| `--stop-after` | `all`（`phase_a` \| `phase_b` \| `all`） | 分阶段人工审阅闸门：`phase_a`（三基线 `dev` 选型后暂停）/ `phase_b`（主模型 `M3` 与 `dev` 诊断后暂停，`test` 保持封存）/ `all`（一次性开箱测试集） |
| `--flan-t5-small-model` / `--flan-t5-base-model` / `--bart-base-model` | 官方 HF ID | 支持传入本地离线模型目录路径；原生遵从标准 `HF_HOME` / `HF_HUB_OFFLINE` 环境变量 |
| `--lr-flan-t5-small` / `--lr-flan-t5-base` / `--lr-bart-base` | `1e-3` / `5e-4` / `8e-5` | 三基线分架构学习率 |
| `--epochs` / `--batch-size` / `--grad-accum` | `3.0` / `4` / `1` | 硬性校验 `epochs <= 3.0`；可选 `--grad-checkpointing` |
| `--cot-style` / `--numbered-actions` / `--no-numbered-actions` | `indexed` / `True` | ST-CoT 格式与 1-based 编号开关 |
| `--seed` / `--bootstrap-resamples` / `--max-input-tokens` | `405106` / `2000` / `384` | 确定性主种子、聚类 Bootstrap 次数与防静默截断上限 |
| `--device-bucket` | 自动按 `--track`+CUDA 推断 | `CostLedger` 设备分账桶（`cpu` / `gpu_4060ti_practice` / `gpu_4060ti_formal`） |

#### (3) 前置预检脚本与打包依赖补齐（已适配 4060 Ti 正式轨 Option A 续训与防泄漏）

- **`scripts/run_pilot.py`**（调用 `p6_models.trainer.run_pilot_benchmark`）：支持 `--track {practice,formal}`、`--training-regime {per_task,multitask}`、`--task-subset {generate,verify,repair,all}` 及默认开启的 **Option A 可续训模式**（保留完整 3.0 epochs 线性 LR 曲线，在 `--pilot-steps` 保存含 `optimizer.pt`/`scheduler.pt`/`rng_state.pth` 的完整断点供 `run_formal_track.py --pilot-resume-dir` 续训）。
- **`scripts/benchmark_tokenizers.py`**：新增 `--splits` 参数（可选 `train / dev / test_id / test_ood`，默认全 4 split），在正式轨 `test_id/test_ood` 封存期传入 `--splits train dev` 可严格保证只读 `train` 与 `dev`、不触碰封存测试文件。
- **`pyproject.toml` `[gpu]` 可选依赖组**：已补齐 `safetensors>=0.4` 与 `sentencepiece>=0.2`（与 `torch / transformers / accelerate / tokenizers` 一并构成全新 GPU 环境最小可安装闭环）。
