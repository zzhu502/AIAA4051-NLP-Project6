# AIAA 4051 NLP Project 6 — 方案评审交接文档（供第二模型独立审校）

> **用途**：本文档为自包含上下文包，供另一位大模型评审者以“独立批判性审稿人”视角，对我们拟定的 Project 6（v2.0）方案的 **5 个关键技术决策** 与 **冲高分扩展策略** 提供独立意见、挑刺与改进建议。

---

## 1. 课程任务硬约束与评分体系（事实基准）

### 1.1 任务定义（来源：`Project6_Grid_Path_Planning.pdf`）
- **主题**：*Prompting and Fine-tuning Language Models for Grid Path Planning*（基于 PPNL 基准，固定 commit `5fd0376fc50ae9860bc986085165ebac5675fd44`，仅做 **single-goal 6×6**，不做多目标 / 不用 Gurobi）。
- **核心流程**：Generate–Verify–Repair：
  1. **Generate**：输入网格自然语言描述 $\to$ 输出 `up / down / left / right` 动作序列。
  2. **Verify**：输入网格 + 候选序列 $\to$ 输出 `valid` 或 `invalid | step=<index> | reason=<error_type>`（4 类错误：`collision`、`out_of_bounds`、`illegal_action`、`goal_not_reached`；由官方单目标执行器生成真值）。
  3. **Repair**：输入网格 + 无效候选 + 验证反馈 $\to$ 输出修正后动作序列。
  4. **End-to-End**：对比 Direct Generation (`G`)、Self-Verification + Repair (`S`)、Executor Feedback + Repair (`E`)，以及 ID 单错 vs OOD 双独立错误泛化。
- **官方数据规模与硬上限（含助教 Yue Chang 书面答复 D1–D4）**：
  - 官方 PPNL 4 个 `single_goal` 6×6 文件合并按完整 64 位 `env_hash` 去重后共 **817 个互异环境**（障碍数 1–5，可达且 $L^* \ge 3$ 的可用任务共 18,692 条，长度分箱约 `3-4`: 44.7%、`5-6`: 36.8%、`7+`: 18.5%）。
  - **严格按网格环境隔离**（同一网格不得跨 train/dev/test）。
  - **训练预算硬上限**：三任务合计 **≤ 4,000 条训练样本**，每个适用训练子集 **≤ 3 epochs**；`dev` ≤ 200 条；`test_id`（单错误）与 `test_ood`（双独立错误）各 **200 条 task-specific 记录**（跨模型与条件复用不重复计数）。
  - **基线与选型**：至少比较 2 个模型（课程列举 `Flan-T5-small`、`Flan-T5-base`、`BART-base`；助教书面确认 `T5` 与 `Flan-T5` 均合法），匹配数据与训练预算，**仅根据 `dev` 选 1 个主模型**做完整 Part 2 改进与至少 1 项聚焦消融。
  - **硬件规划上限**：1 × NVIDIA 4090，**20 GPU-hours**（原文注记：*"This is a planning limit, not a measured runtime estimate."*）。助教同时鼓励探索不同设置（如扩展网格规模、高密障碍、多随机种子、第二模型改进验证等），只要**严格单列为扩展实验、不混入 200 条主测试集、不破坏可比性与防泄漏底线**。

### 1.2 课程评分细则（来源：`AIAA4051_Project_Evaluation.pdf`，占总评 35%）
- **Poster (10%)**：Participation 10 + Base 60（Background 20 / Solution 20 / Experiments 20）+ Advanced 30（Baselines or Ablations 10 / **Theory 10** / Case Studies 10）。
- **Report (13%)**：Research & Reporting 77（Problem 8 / Literature 8 / Method 15 / Experiments 23 / Analysis 15 / Writing 8）+ **Computational Efficiency 23**（Resource Measurements 8 / Efficiency Choices & Justification 8 / Quality vs Computational Cost 7）。
- **Individual Code Interview (12%)**：Code Understanding 60（Core Impl 20 / Trace Reported Results 20 / Behavior & Failures 20）+ Code Readability 40（Modularity 10 / Naming 10 / Docs 10 / Config & Traceability 10）。

---

## 2. 已拍板的总体方案（背景前提，无需推翻）

1. **个人独立完成 Part 1–3，冲高分为第一优先级**。
2. **两阶段 0 泄漏架构**：
   - **练习轨（本地 4060 Ti）**：使用分布对齐的**纯合成 6×6 网格**（817 环境、1–5 障碍、$L^* \ge 3$、45/37/18 分箱、强制与官方 817 个 `env_hash` 交集为 0）跑通全流程与 2×2 方法探针。
   - **正式轨（4090）**：从零导入官方 PPNL 数据、在 `train + dev` 上完成基线选型与配置冻结、`test_id`/`test_ood` 封存至最终一次性开箱评测；全部正式产物在 4090 上从头生成并哈希闭合。
3. **协议升级为独立版 v2.0**：
   - **保留严谨地基**：完整 64 位 SHA-256 环境隔离、1-based 执行器与 `END=L+1`、固定序 BFS、严格解析器与 `abstain` 计入二分类 Macro-F1（不剔除 `abstain`）、双最优性（`optimality_all` & `optimality_success`）、单/双编辑规范化+间隔≥2+大锚点优先确定性回放+`solo_execution` 双校验、ID/OOD 长度分箱匹配、`regen_reference` 重生成参照线、`case_traces.jsonl` 自动打标、确定性解码（`do_sample=False`）与逐调用成本账。
   - **剥离多人包袱**：取消占资源的 `diag` split（全部归还 `train`，形成 `637/60/60/60` 环境与精确 `4,000 [1,200 gen / 1,400 ver / 1,400 rep] / 200 [60/70/70] / 200 / 200` 配额）；取消基线同家族限制；基线修复 100% 用纯净 `basic` 格式训练，消除旧版三分混合造成的基线失配。
4. **合成轨 2×2 受控探针矩阵（全单元严格锁定同 4,000 `sample_id` × 3 epochs = 12,000 样本步）**：
   - **M0（基线）**：`per_task`（3 独立 ckpt）+ 直接验证（`basic`）+ 全路径基础修复（`basic`）+ $K=1$。
   - **M1（方向 1）**：`per_task` + 紧凑符号化 **State-Tracking CoT（`ST-CoT`）验证** + **状态引导迭代修复**（$K \in \{1, 2\}$，条件早停、严禁真值择优）。
     - `ST-CoT` 格式示例：`0:[0,0] 1:[0,1] 2:[1,0]! || invalid | step=2 | reason=collision`（另含 `=G`、`:?`、`END!`；总开销 ~4–6 token/步）。
     - 亮点：`S+` 自验证模式直接从模型自身预测的 CoT 轨迹派生 `last_safe_position` / `attempted_position`（0 执行器泄漏），使状态引导修复同时赋能 `S` 和 `E`。
   - **M2（方向 2）**：`multitask`（1 共享 ckpt，降 66% 显存/权重占用）+ 直接验证 + 基础修复 + $K=1$。
   - **M3（融合）**：`multitask` + `ST-CoT` + 状态引导迭代修复（检验正向空间协同 vs 小模型容量/格式干扰）。
   - **附加低成本子探针**：`P-A`（全路径状态修复 vs 保前缀后缀修复）、`P-B`（$K=1$ vs $K=2$ 纯推理对比）、`P-C`（无约束 vs 语法/动作受约束解码）。

---

## 3. 请评审的 5 个核心技术决策

### 决策 1：基线模型组合（三基线 vs 两基线）& 对 20 GPU 小时上限的理解
- **背景疑问**：课程给了 20 GPU-hours 上限，但 `Flan-T5-base`（248M）在 4090 上跑 4,000 条 × 3 epochs（~375 steps）实际单次训练仅需数分钟，主流程总计仅约 1–2 GPU-hours。我们理解 20h 是集群规划安全上限（覆盖调试/探索/扩展），并非必须硬烧满；但希望确认是否遗漏了某些隐性高耗时环节。
- **候选方案**：
  - **方案 A（当前倾向）**：在 `dev` & `test_id` 上跑全三基线 `google/flan-t5-small` (77M) + `google/flan-t5-base` (248M) + `facebook/bart-base` (139M)，按 `dev` 仅选 1 个主模型做完整 Part 2/3。优势：以 <5 分钟额外成本同时解耦“规模效应（77M→248M）”与“架构/预训练效应（Flan-T5 vs BART）”，破除 248M vs 139M 参数不对等的审稿质疑，并在基线阶段即形成 3 点 Quality–Cost Pareto 曲线。
  - **方案 B**：仅跑 `google/flan-t5-base` vs `facebook/bart-base` 两基线，叙事更极简。
- **请评审**：是否赞成方案 A？20 GPU-hours 与我们实际估算（1–4h）之间是否存在我们漏算的耗时或工作量缺口？

### 决策 2：`ST-CoT` 验证输出中，左侧轨迹语法异常的计分策略
- `ST-CoT` 输出规范为 `<state_trace> || <standard_verdict>`。
- **选项 A（当前倾向）**：`parse_ok` 严格要求“存在唯一 `||` 且右侧原样通过 `parse_verdict`”；左侧 `trace_parse_ok`、`trace_exact_match`、`trace_verdict_consistent` 作为独立忠实度指标披露，且在 `S+` 模式下 `trace_parse_ok=False` 时坐标回退为 `null`；同时在 `metrics.json` 附报“选项 B 严格口径下的敏感性 Macro-F1”。
- **选项 B**：左侧 `<state_trace>` 出现任何字符级语法错误，即便右侧裁决完全正确，整条输出也直接记 `parse_error`（`abstain`）。
- **请评审**：从学术公平性、防“宽容解析”质疑和实验可解释性看，选 A（附报 B）还是直接强制 B？此外，`ST-CoT` 的符号格式 `0:[0,0] 1:[1,0]! || invalid | step=1 | reason=collision` 在 T5 SentencePiece / BART BPE 分词和学习难度上有没有更好的写法？

### 决策 3：保前缀后缀修复（Prefix-Preserving Suffix Repair）的设计与非对称性
- **核心思路**：保留 `actions[:step-1]`，模型仅根据 `last_safe_position` 与剩余后缀预测到 `goal` 的后缀（训练目标为 `BFS(last_safe_position, goal)`），推理时拼接 `prefix + suffix`。
- **已知张力**：
  - 在 `E` 模式下：`step` 和 `last_safe_position` 100% 准确，大幅缩短生成长度、省输出 token，且天然打破 `regen_reference` 退化；但若早先步走偏进入死胡同，虽能 100% 恢复可行与成功，却可能略微损失 `optimality`。
  - 在 `S` 模式下：若验证器报晚了 `step`（例如实际第 2 步已撞墙，验证器报第 5 步），硬锁前缀会把第 2 步错误永久锁死。
- **请评审**：在练习轨 `P-A` 中同时对比 Full-Path State Repair 与 Prefix-Preserving Suffix Repair 是否值得？有没有更好的“软前缀/状态锚定”折中方案（例如在训练数据不变前提下如何避免 `S` 模式锁死与 `regen_reference` 退化）？

### 决策 4：高分导向的扩展实验与进阶优化策略（预算内合法加分项）
在严格遵守主表 200 条、4,000 训练样本、≤3 epochs、0 泄漏且所有扩展实验**严格单列**的前提下，我们初步构思了以下 9 项高分候选（受限于报告篇幅与精力，需精选最高 ROI 组合）：
- **扩展实验类（Extension Tables）**：
  1. **Zero-shot / Few-shot Prompting 对照**（0 训练成本，直接呼应题目 *"Prompting and Fine-tuning"*，建立微调收益下界）。
  2. **跨尺度/高密空间 OOD 压力测试**：高密 6×6（6–10 障碍）与 7×7 网格零样本 OOD 推理。
  3. **多错阶数 × 迭代深度扩展曲线**：单错 ($m=1$) / 双错 ($m=2$) / 三错 ($m=3$) × 迭代轮数 $K \in \{1, 2, 3\}$，直接支撑 Poster 的 **Theory (10 pts)** 与 Quality–Cost 权衡。
  4. **次模型迁移验证**：把主模型上胜出的改进方法花 ~5 分钟迁移到第二个模型（如 `flan-t5-small`），验证“77M 改进版能否追平/反超 248M 基线”（直接冲击 **Computational Efficiency 23 pts** 满分）。
  5. **3 种子稳健性 + 配对统计检验**：主表保持单固定种子，附表增跑 3 种子 mean±std 及 McNemar / paired bootstrap 95% CI。
- **算法/建模微创新类（不增训练样本与 epoch）**：
  6. **步号显式对齐输入**：在 `verify`/`repair` 输入中把候选动作编号为 `1:down 2:right 3:up`，与 `ST-CoT` 输出步号 `1:[r,c]` 一一对齐，缓解小模型计数错位（`wrong_step`）。
  7. **空间双模态输入编码对比（练习轨快测）**：纯坐标列表 vs 紧凑 6×6 2D ASCII 网格图 vs 坐标+2D 图混合编码。
  8. **Test-Time Compute 平行 vs 串行对比**：同等推理 token 预算下，对比 **并行 Verifier-Guided Best-of-$B$ Reranking**（课程 p.4 显式提及）与 **串行 Iterative Repair ($K=2$)**。
  9. **Multitask 样本级等权 Loss**：平衡 `ST-CoT` 长目标（~50 tokens）与动作短目标（~10 tokens）的梯度权重偏差。
- **请评审**：哪些加分项最具学术含金量与评分性价比（请排 Top 4）？哪些可能用力过猛、分散主线或引入隐性风险应该果断砍掉？

### 决策 5：离线 Mac 阶段的上游 `is_goal` 一致性测试分层方案
- 当前并行分支 B 在纯离线 Mac 上开发 CPU 核心契约层，不含 PPNL 仓库源码。
- **拟定分层**：Layer 1（离线必跑）对照已核验的 `executor-point-sg.py` 规格做批量随机规范四动作路线一致性 + 非法词/大写/粘连词差异回归；Layer 2（自动激活）检测 `PPNL_EXECUTOR_PATH`，校验文件 SHA-256 == `375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4` 后用 `ast` 仅抽离 `is_goal` 函数跑真实文件核验。
- **请评审**：该分层工程设计是否有漏洞？在 Phase 1 纯 CPU 契约层和单测中还有哪些高危边界 case 需要提前写进测试？
