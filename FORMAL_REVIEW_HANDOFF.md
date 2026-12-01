# AIAA 4051 NLP Project 6 — Formal Track Stage 1–5 成果审校与 Stage 6 创新方案对抗评审交接包

> **给外部审核模型的角色指令（请严格遵守）**：  
> 请你扮演 **AIAA 4051 课程严苛助教（对照官方评分细则打分）+ ACL/ICLR 顶会审稿人**。**严禁客套、严禁谄媚、严禁盲目附和**。请基于下方完整的已核验正式轨数据与逐样本失败证据，做三件事：  
> 1. 指出当前正式轨基线与 `M3` 改进结果中所有可能被扣分或被审稿人质疑的漏洞（实验卫生、统计显著性、归因严谨性、与课程要求契合度）；  
> 2. 严厉审视我们提出的 **Stage 6.1（6A/6B/6C）** 与 **Stage 6.2 两个非老师提示创新（创新 A：CPAT；创新 B：2D-Grid）**——挑出潜在方法论漏洞、泄露风险或边际收益不足之处；  
> 3. 给出明确的优先级排序（必做 / 建议做 / 应砍掉）与防扣分写作/答辩建议，帮助本项目在 **Poster (10%) + Report (13%, 含 23 分计算效率) + 个人 Code Interview (12%)** 上冲击最高分。

---

## 1. 项目硬性约束与官方评分细则

### 1.1 官方任务与预算红线（`Project6_Grid_Path_Planning.pdf`）
- **核心研究问题**：显式验证（verification）与反馈（feedback）能否提升语言模型生成 6×6 网格单目标导航路径的可行性（Feasibility）与成功率（Success Rate）？
- **数据与训练硬上限**：
  - 官方 PPNL 单目标 6×6 环境（固定 commit `5fd0376fc50ae9860bc986085165ebac5675fd44`，去重共 **817** 个唯一环境）；
  - 按 `env_hash` 严格环境级隔离划分：`train = 637` 环境（`4,000` 样本：`1,200` gen / `1,400` ver / `1,400` rep），`dev / test_id / test_ood` 各 `60` 环境（各 `200` 样本：`60` gen / `70` ver / `70` rep），四 split 环境交集严格为 `0`；
  - `test_id` 为单错受控集，`test_ood` 为**双独立编辑错误**受控集（`Verify 35 invalid / Repair 70`），其中 `test_ood Generate (60)` 明确标注为留出环境端到端对照；
  - 训练上限：每个适用训练子集严格 **`≤ 3.0 epochs`**，固定单主种子 `405106`；
  - 选型铁律：先在 `dev` 上比较基线（Flan-T5-small / Flan-T5-base / BART-base），仅凭 `dev` 锁定单一主模型后，再一次性开箱评测 `test_id` / `test_ood`（不得因测试集分数回头调参）。
- **教师书面硬件决议（2026-12-01）**：已获书面批准直接使用个人自有 GPU（`NVIDIA GeForce RTX 4060 Ti 8GB`），如实披露设备信息即可，无需严格硬件折算。
- **教师提示的 7 个改进方向（Part 2.3）**：结构化状态跟踪提示、CoT 推理、迭代修复、验证器引导解码、受约束动作解码、多任务学习、训练数据增强。

### 1.2 官方评分权重（`AIAA4051_Project_Evaluation.pdf` · 占总评 35%）
- **Report（13%）**：Research & Reporting `77 pts`（Problem `8` / Lit `8` / **Method `15`** / **Exp Design & Results `23`** / **Analysis & Conclusions `15`** / Writing `8`）+ **Computational Efficiency `23 pts`**（Resource measurements `8` / Efficiency choices `8` / Quality vs cost `7`）。
- **Poster（10%）**：Participation `10` + Base `60`（Background `20` / Solution `20` / Experiments `20`）+ **Advanced `30`**（Baselines/Ablations `10` / **Theory `10`** / **Case Studies `10`**）。
- **个人 Code Interview（12%）**：Code Understanding `60`（Q1 Core impl `20` / Q2 Trace reported results `20` / **Q3 Behavior & failures `20`**）+ Code Readability `40`。

---

## 2. 已封板正式轨（Stage 1–5）架构与全量核验数据

> **严格实验卫生声明**：`artifacts/formal/run_formal_v22/` 已经完成一次性盲测开箱并**永久封板**，以下所有 Stage 6 扩展均严格落盘在独立附表目录 `artifacts/formal/tier2_stage6/`，绝不篡改已封板主表。

### 2.1 数据、上游一致与基建核验
- **Layer 2 上游真实执行器门控**：验证真实 `evaluate/executor-point-sg.py` SHA-256（`37546262...7364a6e4`）并通过 AST 提取 `is_goal`，对正式集全部 `6,305` 条规范四动作唯一路径逐条比对，**一致率 `100.00%`（0 失配）**；`607` 条含非规范 `jump` 路径记录 `370` 条上游静默忽略预期差异。
- **Tokenizer 预检（仅在封存期只读 `train/dev`）**：三模型全 9 模板 `<unk> == 0`、目标 100% 精确往返、最大输入 `244 < 384`、最大 ST-CoT 目标 `81 < 128`。
- **统一训练口径**：`epochs = 3.0`（Option A 40 步可续训 Pilot 100% 计入 `3.0 epochs`，0 浪费步数）、`BS = 4, GA = 1`、`bf16` AMP（无须 gradient checkpointing）、`cot_style = indexed`（`0:r,c 1:r,c ... || verdict`）、`numbered_actions = True`（`1:up 2:left ...`）、15% 确定性坐标置空训练 + `S+` 5 项在线自洽门控。
- **核心不变量**：全部 `S / S+` 分支在 `forbid_online_executor()` 守卫内运行，**线上执行器调用严格为 `0`**；全部 16 组 `K=1→K=2` 转移恒等式 $\Delta\text{SR}_{1\to 2} = (N_{\text{rescued}} - N_{\text{regressed}})/N$ 均为 `PASS`；全部 8 组 `E / E+` 条件改坏数严格为 `0`。

### 2.2 Table 1：三基线 `M0` 质量–成本 Pareto 与自动冻结选型（`K=1`）
| Model | Params | LR | Train Wall (s) | Peak VRAM Alloc/Res (MB) | `dev` G / VerF1 / Ctrl E | **`Score_dev`** | `test_id` G / VerF1 / Ctrl E | Pareto | Selected |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **`google/flan-t5-small`** | 77.0M | `1e-3` | 186.4 | 1,435 / 1,654 | 3.3% / 0.6317 / 28.6% | **`0.3169`** | **5.0% / 0.6513 / 22.9%** | Yes | **Primary** |
| `facebook/bart-base` | 139.4M | `8e-5` | 169.1 | 2,431 / 2,706 | 1.7% / 0.5906 / 31.4% | `0.3072` | 0.0% / 0.5691 / 20.0% | Yes | |
| `google/flan-t5-base` | 247.6M | `5e-4` | 352.0 | 4,533 / 4,896 | 1.7% / 0.5691 / 27.1% | `0.2857` | 0.0% / 0.5691 / 21.4% | No | |

### 2.3 Table 2 & 3：冻结主模型 `Flan-T5-small` (77M) 主表与 2,000 次 `env_hash` 聚类配对 Bootstrap 95% CI（`K=1`）
> `M0`：3 份独立权重（186.4 s, 1,654 MB Res）；`M3`（ST-CoT + State-Repair + Multitask）：**1 份共享权重（181.4 s, 2,176 MB Res）**。全部成功修复 `Optimality | Success = 100.0%`。

| Split | System | Gen `G` (N=60) | Verify F1 (N=70) | Verify Loc (N=35) | Ctrl `S/S+` (N=70) | Ctrl `E/E+` (N=70) | E2E `S/S+` (N=60) | E2E `E/E+` (N=60) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` | Zero-shot | 0.0% | — | — | — | — | — | — |
| `dev` | `M0` | 3.3% | 0.6317 | 28.6% | 15.7% | 28.6% | 3.3% | 3.3% |
| `dev` | **`M3`** | **45.0%** | **0.8693** | **60.0%** | **40.0%** | **50.0%** | **45.0%** | **45.0%** |
| `test_id` | Zero-shot | 0.0% | — | — | — | — | — | — |
| `test_id` | `M0` | 5.0% | 0.6513 | 34.3% | 12.9% | 22.9% | 5.0% | 5.0% |
| `test_id` | **`M3`** | **58.3%** | **0.7917** | **57.1%** | **28.6%** | **42.9%** | **58.3%** | **58.3%** |
| `test_ood` | Zero-shot | 0.0% | — | — | — | — | — | — |
| `test_ood` | `M0` | 3.3% | 0.6445 | 25.7% | 4.3% | 5.7% | 3.3% | 3.3% |
| `test_ood` | **`M3`** | **45.0%** | **0.8693** | **65.7%** | **17.1%** | **27.1%** | **45.0%** | **50.0%** |

- **全部 `M3 vs M0` 关键差值 95% CI 均严格 `> 0`**（`test_id`: `G +53.3pp [+40.0,+66.7]`, `VerF1 +0.140 [+0.033,+0.269]`, `Loc +22.9pp [+5.1,+42.4]`, `Ctrl E +20.0pp [+6.3,+35.5]`, `Ctrl S +15.7pp [+4.1,+28.6]`；`test_ood`: `VerF1 +0.225 [+0.137,+0.329]`, `Loc +40.0pp [+25.8,+55.6]`, `Ctrl E +21.4pp [+9.7,+32.9]`, `Ctrl S +12.9pp [+3.0,+23.0]`）。
- **但端到端 `S+/E+ vs G`（`M3` 内部比较）**：`dev` `S+ vs G = +0.0pp`、`E+ vs G = +0.0pp`；`test_id` `S+ vs G = +0.0pp`、`E+ vs G = +0.0pp`；`test_ood` `S+ vs G = +0.0pp`、`E+ vs G = +5.0pp [+0.0, +11.7]`。

### 2.4 Table 4 & 5 & 6 & 7 核心摘要
- **Table 4a（同检查点 15% 坐标置空 `E+` vs `E+_null` & `S+` 门控回退）**：`dev / test_id / test_ood` 差值为 `+1.43pp (+1/-0)` / `+1.43pp (+1/-0)` / `0.00pp (+1/-1)`；`S+` 5 项门控真实回退率极低（`2.17% / 4.35% / 5.88%`）。
- **Table 4b（`dev` 打乱反馈 & `regen_reference`）**：`M0`: `Real 28.6%` vs `Shuf 25.7%` vs `Regen 0.0%`；`M3`: `Real 50.0%` vs `Shuf 47.1%` (`+2.86pp [-7.14, +13.24]`) vs `Regen 50.0%`；而在 `test_ood` 上 `M3 Ctrl E+_k1 = 27.1%` / `E+_k2 = 40.0%`，低于 `Regen = 47.1%`（`test_id` 上 `Ctrl E+_k1 = 42.9% > Regen = 38.6%`）。
- **Table 4c（Tier-1 #3 `dev` 编号输入消融 `1:act` vs `act`）**：Macro-F1 **`0.8842 vs 0.5489` (`+0.3353 [+0.2370, +0.4507]`)**，Loc Acc **`62.9% vs 22.9%` (`+40.00pp [+25.71, +57.14]`)**，仅多 `+11.0` 输入 tokens。
- **Table 5（`m ∈ {1,2} × K ∈ {1,2}` 迭代修复，16/16 恒等式 `PASS`，`E` 0 改坏）**：
  - `m=1` (`test_id Ctrl Repair`)：`M3 E+` `42.86% → 45.71%` (`+2/-0`, R2 仅 `1.95s`)；
  - `m=2` (`test_ood Ctrl Repair`)：**`M3 E+` `27.14% → 40.00%` (`+9/-0 = +12.86pp`, R2 仅 `2.53s` / `297` tokens)**；**纯自监督 `M3 S+` `17.14% → 22.86%` (`+4/-0 = +5.71pp`, R2 `12.42s`)**；而 `M0 E/S` 均为 `+0/-0`。
- **Table 6b（`test_ood` 验证分层定位 `n/N_inv`）**：`out_of_bounds = 9/9 (100%)`、`illegal_action = 9/9 (100%)`、`goal_not_reached = 5/8 (62.5%)`、**`collision = 0/9 (0.0%)`**（`det = 3/9`）。
- **Table 7（`CostLedger` 全流程结算）**：`gpu_4060ti_formal` 实际支出仅 **`1,502.4 s = 25.04 min = 0.417 GPU-h`**（独立等效 `1,569.8 s = 0.436 GPU-h`，共享 `InitialGenCache` 实省 `1,200` 次调用 / `67.4 s`），峰值显存 `4,533 / 4,896 MB`；`gpu_4060ti_practice == 0` 条。

---

## 3. 我们自查暴露的 4 大真实硬伤（严禁回避，请审稿人重点核查）

1. **硬伤 #1（最致命）：`M3` 端到端 `G → E+ / S+` 的 `93.9%` 自确认不动点塌缩**
   - 核查 `dev` 上 `M3 E2E G` 失败的 `33/60` 条样本：即便由**符号执行器 `E+`** 给出完全精准的错误步与原因反馈，贪婪修复器仍有 **`31/33 (93.9%)` 原封不动复读了与 `G` 完全一致的失败路径**（`32/33 = 97.0%` 重复同一错误前缀 `1..t`）！
   - 这直接导致 `M3` 在 `dev` 与 `test_id` 上 `E2E E+ vs G = +0.00pp`、`E2E S+ vs G = +0.00pp`，直接挑战了项目第 2 页核心研究问题（“反馈能否提升自生成路径成功率”）。
2. **硬伤 #2（最顽固空间瓶颈）：`collision` 验证定位几乎为零（`1/27 = 3.7%`）且占全部 E2E 生成失败的 `72.5%`**
   - 三 split 合计：`out_of_bounds` 定位 `27/27 (100%)`，`illegal_action` 定位 `27/27 (100%)`，但 **`collision` 定位仅 `1/9 (dev), 0/9 (test_id), 0/9 (test_ood)` = `1/27 (3.7%)`**；
   - 三 split 的 `M3 E2E G` 全部 `91` 条失败中，**`66/91 (72.5%)` 是撞障碍物 `collision`**（`23/33, 19/25, 24/33`）。
   - 机理诊断：ST-CoT 已教会模型精确的局部运动学推演（`±1` 坐标递推与边界判断），但一维稀疏坐标列表（`Obstacles: [0,3], [2,3]...`）导致 77M Seq2Seq 难以完成非局部集合成员比对 `(r,c) ∈ Obstacles`。
3. **硬伤 #3（因果归因质疑）：`M3` 在 `dev` 打乱反馈不显著，且 `test_ood` 受控修复低于 `regen_reference`**
   - `dev`: `M3 E+ (50.0%)` vs `Shuffled (47.1%)` 仅 `+2.86pp [-7.14, +13.24]`，且与 `regen_reference (50.0%)` 打平；
   - `test_ood`: `M3 Ctrl E+_k1 (27.1%)` / `E+_k2 (40.0%)` 低于 `regen_reference (47.1%)`。审稿人可能质疑：双错场景下，单错训练的修复器被损坏候选锚定拖累了。
4. **硬伤 #4（消融与基线完整度）：正式轨缺少 `M1 / M2` 2×2 拆解，且另两基线 `M0` 在 `test_id` `Gen SR = 0.0%`**
   - 练习轨完成了 `M0/M1/M2/M3` 完整 2×2，但正式轨目前只测了 `M0` 和 `M3`（及 `M1` 的 Verify 头）；
   - `BART-base M0` 与 `Flan-T5-base M0` 在 `test_id` 上 `Gen SR = 0.0%`（在 900 步单任务下发生模式塌缩），审稿人会质疑基线收敛与跨架构普适性。

---

## 4. 待审校的 Stage 6 扩展与非老师提示创新提案（严格隔离在 `artifacts/formal/tier2_stage6/`）

### 4.1 Stage 6.1：Tier-2 完整度与稳健性附表（共约 20 分钟，4060 Ti 8GB）
- **6A（跨规模/跨架构 `M3` 效率前沿，~10 min）**：在正式集训练 **`facebook/bart-base` (139M) `M3`** 与 **`google/flan-t5-base` (248M) `M3`**，结合已有三基线 `M0` 产出完整 **77M vs 139M vs 248M `M0→M3` 质量–显存–耗时 Pareto 前沿**，回应“基线欠训/跨架构普适性”质疑。
- **6B（主模型 3 种子稳健性，~8 min）**：在正式集用 `seed = 405107` 与 `405108` 复训 `Flan-T5-small M3`，汇报 3 种子均值 ± 标准差。
- **6C（正式轨主模型完整 2×2 因子拆解，~4 min）**：补齐 `Flan-T5-small` 的 **`M1`**（复用 `pt_generate` + `Tier-1 #3 pt_verify_stcot_indexed`，仅补训 1 个 `pt_repair_state` 1,050 步 ~1 min）与 **`M2`**（仅 Multitask，无 ST-CoT 无 State-Repair，3,000 步 ~3 min），在正式集验证 `M3` 的超加性协同。

### 4.2 Stage 6.2：两个“非老师提示、失败驱动”的 Post-Diagnostic 创新提案（待你审校把关）
> **合规声明**：两项创新均作为 **Post-Diagnostic Extension** 独立报告（不覆写已封板 Stage 5 主表），严格遵守 `≤ 4,000` 样本、`≤ 3.0 epochs`、`S+` 0 线上执行器调用红线。

1. **创新 A（0 重训 · 攻克硬伤 #1）：反事实前缀动作禁忌解码（Counterfactual Prefix-Action Tabu Decoding, CPAT）+ 可选 Beam 自验证重排**
   - **机制**：将验证器（`S+` 自验证器或 `E+` 执行器）在轮次 $k$ 诊断出的失败 `(prefix a_{1..t-1}, step t, failed_action a_t)` 动态编译为解码期 `LogitsProcessor`：当修复器生成相同前缀 `a_{1..t-1}` 时，在 logit 空间将 `a_t` 置为 $-\infty$（若 `goal_not_reached` 则在原序列末端禁止提前生成 `EOS`），并跨轮次累积禁忌集。
   - **理论与效率亮点**：数学保证彻底消除自确认不动点（复读率 `93.9% → 0.0%`）；**0 重训成本、0 新增参数**；`S+` 分支仅用自验证器输出，依然严格 **0 线上执行器调用**；叠加 Beam-B 自验证重排（$B \in \{1, 2, 4\}$）可绘制推理期 **Quality–Compute 曲线**。
2. **创新 B（同 4k/3ep/77M 预算 · 攻克硬伤 #2）：二维行索引空间栅格表征（2D Row-Indexed Spatial-Grid Serialization, `2D-Grid M3`）**
   - **机制**：保留完全相同的 4,000 训练样本、3.0 epochs 与 77M `Flan-T5-small`，仅将稀疏坐标列表（`Obstacles: [0,3], [2,3]...`）升级/补充为紧凑二维行索引栅格（如 `R0: . . . X . . | R1: ...`，已实测 Flan-T5 tokenizer **0 `<unk>`**，~116 tokens，总输入 `< 384`），使局部障碍邻接关系与 T5 相对位置偏置对齐。
   - **可证伪预测**：定向验证“障碍集合查表瓶颈”因果假说——若成立，将定向击穿 `collision` 定位天花板（从 `1/27` 跃升）并显著提高 `Gen SR`。

---

## 5. 请外部审核模型重点回答的 6 个批判性问题

1. **防扣分体检**：对照 `AIAA4051_Project_Evaluation.pdf` 的每一项子分，我们目前 Stage 1–5 最大的失分风险点在哪里？（请特别检查 Report 23 分实验设计与 15 分分析、23 分计算效率、Poster 10 分 Theory、以及个人 12% Code Interview。）
2. **关于硬伤 #1（93.9% 自确认不动点）与创新 A（CPAT）**：
   - CPAT 的设计是否存在边界漏洞（例如：当 `S+` 验证器误报步数或漏判 `collision` 时，Tabu Masking 会不会反而禁掉正确动作？当 `goal_not_reached` 禁止原序列末端 `EOS` 时，是否足以逼出可行 detour？若允许前缀回退，仅在 `a_{1..t-1}` 禁 `a_t` 会不会在 `t` 步之前早已走入死胡同）？请给出最严谨的改进公式。
3. **关于硬伤 #2（`collision 1/27`）与创新 B（2D-Grid）**：
   - 相比仅用坐标表，应做 `2D-Grid Only` 还是 `Dual (Coords + 2D-Grid)`？需注意哪些序列化细节（如行/列索引对齐、与 ST-CoT `r,c` 坐标的显式锚定、BART vs T5 token 长度）以免 3 epochs 内反增学习负担？
4. **关于实验卫生（已开箱测试集的二次探索）**：
   - 我们在 Stage 5 已经开箱了 `test_id` / `test_ood`，现在做 Stage 6.2（CPAT / 2D-Grid）最容易被审稿人质疑“事后看测试集调优（post-hoc test leakage）”。应如何设置实验协议与论文行文口径，才能既展示强创新又保持 100% 学术诚信？
5. **关于硬伤 #3（`test_ood` `Ctrl E+ < regen_reference` 与 `dev` 打乱反馈不显著）**：
   - 这是方法缺陷还是“双错任务本质 + 77M 共享权重多任务特点”？我们在论文里应该如何做深度分析（或加什么最小诊断）才能把它转化为**加分项**而非**减分项**？
6. **总优先级排序**：在算力充裕（4060 Ti 跑 77M 仅 3 分钟）但个人 Code Interview 要求完全吃透每一行代码的约束下，请对 `6A / 6B / 6C / 创新 A (CPAT) / 创新 B (2D-Grid)` 给出明确的 **必做 / 选做 / 砍掉** 排序与理由。
