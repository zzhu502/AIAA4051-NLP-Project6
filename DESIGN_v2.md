# AIAA 4051 NLP Project 6 — 独立方案与协议定稿（v2.2 · Locked）

> **文档状态**：已通过双模型交叉审校、指导模型 Go 会诊与三级核查的最终锁定版（2026-12-01 硬件治理修订：课程教师书面批准直接使用个人自有 GPU，如实报告设备信息，无需严格硬件折算；正式轨统一在本地 WSL2 `RTX 4060 Ti 8GB` 上以严格两轨隔离执行）  
> **信源优先级**：  
> 1. `[S1]` `项目要求/Project6_Grid_Path_Planning.pdf`（课程英文原版主依据）  
> 2. `[S2]` `项目要求/AIAA4051_Project_Evaluation.pdf`（官方评分细则）  
> 3. `[S3]` `数据与接口约定/P6_数据与接口约定_v1.3_补充稿.pdf`（历史参考契约；其中 p.25 D1–D4 为原团队登记的 2026-11-13 助教书面答复摘要，本工作区未直接核验原邮件）  
> 4. `[S4]` `DECISION_REVIEW_FEEDBACK.md`（独立审校修订意见与 tokenizer 单例实测记录）  
> 5. `[S5]` 2026-12-01 课程教师书面答复：*"Thanks for asking. You can use your own GPU resources. Just report your device information and there is no need for a strict hardware normalization."*  
> **标注约定**：凡涉及未在正式官方数据上实测的吞吐、耗时、显存或官方全量 tokenizer 分布，均显式标注 **`[待正式轨 4060 Ti Pilot/数据构建实测]`**，不作既定事实引用。  
> **核心北极星研究问题**：*给定同一条初始路线、同一次修复机会，模型自己预测的坐标反馈究竟能多救回几条路线、会改坏几条，以及要额外花多少推理成本？*

---

## 1. 评分导向的设计原则（依据 `[S2]`）

总评占比 **35%**，由三项组成（每项 100 分按权重折算）：

| 评分项（权重） | 细项分值（依据 `[S2]` p.1） | v2.2 方案落点 |
| :--- | :--- | :--- |
| **Report (13%)** | Research & Reporting **77 pts**（Problem 8 / Literature 8 / Method 15 / Experiments 23 / Analysis 15 / Writing 8）+ **Computational Efficiency 23 pts**（Resource Measurements 8 / Efficiency Choices & Justification 8 / Quality vs Cost 7） | 全流程逐调用成本账（CPU 构建 / `gpu_4060ti_formal` 实际占用 / 共享初始生成缓存后的独立等效成本分离）+ 完整设备档案如实披露（依 `[S5]`）；正式训练前强制执行可续训 Pilot 实测吞吐与显存；以三基线质量–成本散点/非支配前沿 + 迭代转移净收益表支撑效率分析 |
| **Code Interview (12%)** | Code Understanding **60 pts**（Core Impl 20 / Trace Reported Results 20 / Behavior & Failures 20）+ Code Readability **40 pts**（Modularity 10 / Naming 10 / Docs 10 / Config & Traceability 10） | 纯 CPU 零三方依赖核心契约包 `src/p6_core/`（Python 3.9+ 标准库）与 GPU 层 `src/p6_models/` 严格解耦；建立 `metrics.json -> predictions.jsonl -> case_traces.jsonl -> run_manifest.json -> data_manifest.json` 的 `sample_id` 级与 SHA-256 级全链路可追溯闭环 |
| **Poster (10%)** | Participation 10 + Base 60（Background 20 / Solution 20 / Experiments 20）+ Advanced **30 pts**（Baselines/Ablations 10 / **Theory 10** / Case Studies 10） | 以**可被实验证伪的迭代转移恒等式**与 `E` 零回退不变量（见 §5.3）锚定 Theory 10 pts；配以 ≥2 个全链路真实修复案例与分箱/首错分组分析 |

---

## 2. 两阶段防泄漏架构与两轨独立核算

### 2.1 练习轨（合成数据）vs 正式轨（官方数据）严格隔离（同机 `RTX 4060 Ti 8GB`）

| 维度 | 练习轨（Practice Track · `gpu_4060ti_practice`） | 正式轨（Formal Track · `gpu_4060ti_formal`） |
| :--- | :--- | :--- |
| **目录与标识** | `artifacts/practice/`，`track="practice"`，`dataset_version="prac-v2.2-*"`，`run_id="prac-*"` | `artifacts/formal/`，`track="formal"`，`dataset_version="formal-v2.2-*"`，`run_id="formal-*"` |
| **数据源** | 纯合成 6×6 网格（4,000 训练 / 200 dev / 200 ID / 200 OOD，仅由几何先验生成：1–5 障碍、$L^* \ge 3$；严禁读取官方 `dev`/`test` 估计分布参数） | 官方 PPNL 仓库固定 commit `5fd0376fc50ae9860bc986085165ebac5675fd44` 下 4 个 `single_goal` 6×6 文件（`[S3]` p.23 登记合并去重 817 环境、`[待正式构建脚本实测复核]`） |
| **防泄漏校验** | 合成地图与官方地图按完整 64 位障碍布局 `env_hash` 排重（官方全量布局哈希仅用于此项排重，断言交集为 0） | 100% 在本机 `RTX 4060 Ti 8GB` 上从固定官方数据与原始预训练 checkpoint 从零构建、训练、评测并哈希闭合；`test_id`/`test_ood` 封存至主模型与配置冻结后一次性开箱 |
| **跨轨边界** | **允许迁移**：通过全套单测的代码模块（按 git commit 引用）、提示与输出格式设计、候选方法、调试与优化经验。<br>**严禁迁移**：练习数据、训练权重、优化器状态、预测缓存和分数全部留在 `artifacts/practice/` | 正式主模型只由官方 `dev` 选择，正式改进与消融证据完全来自冻结后的官方正式轨评测，无须为证明两轨独立而在正式轨重跑整套练习矩阵 |

### 2.2 两轨独立核算原则（已锁定工作前提）
- **练习轨（`gpu_4060ti_practice`）**：采用个人独立核算前提，使用 4,000 条纯合成训练记录完成全套 2×2 方法探针（`M0–M3`）与优化试验（见 `PHASE2_PRACTICE_SUMMARY.md`）；练习产物全部封存于 `artifacts/practice/`，不混入正式课程提交。
- **正式轨（`gpu_4060ti_formal`）**：依 `[S5]` 课程教师书面批准直接在自有 `RTX 4060 Ti 8GB` 上执行并如实披露设备档案（无需严格硬件折算），同时严格遵守 `[S1]` p.2–5 与 `[S3]` D2 全部数据与训练硬约束——单目标 6×6、三项任务训练合计 **≤ 4,000 条**（`1,200 / 1,400 / 1,400`）、每适用子集 **≤ 3 epochs**、`dev / test_id / test_ood` 各 **200 条 task-specific 记录**（`60 / 70 / 70`）、四 split 障碍布局两两互斥；带梯度更新的正式 Pilot 采用 **Option A 可续训断点机制**（保留完整 3.0 epochs 学习率曲线，于第 40 步保存完整优化器/调度器/RNG 状态，审阅通过后直接续训至满 3.0 epochs，0 浪费步数），全部训练/推理/消融均记录于 `gpu_4060ti_formal` 账本桶，CPU 构建与执行器开销单独记账。

---

## 3. v2.1 独立协议定稿清单

### 3.1 完整保留的黄金契约（核自 `[S1]` 与 `[S3]`）
1. **官方来源与固定提交**：`MohamedAghzal/llms-as-path-planners` @ `5fd0376fc50ae9860bc986085165ebac5675fd44`，4 个 `single_goal` 6×6 文件，参考动作字段取 `agent_as_a_point`（`[S3]` p.2, p.23）。上游执行器 `evaluate/executor-point-sg.py` 登记 SHA-256 为 `375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4`（`[S3]` p.19，`[正式构建时须代码实时校验]`）。
2. **唯一内部表示与完整 64 位 SHA-256**：
   - `cells`: `height × width` 二维整数数组，元素仅允许 `0/1`（严禁 `bool` 当 `int`）；`start`/`goal`: `[r, c]` 零基坐标。
   - `canon(x) = json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")`
   - `env_hash`（`height`、`width`、逐行 `obstacle_mask`，不含起终点）、`task_hash`（`env_hash` + `start` + `goal`）、`candidate_id`（`task_hash` + `actions`）均保留完整 64 位小写 hex。
   - 子种子派生（`[S3]` B7）：`int.from_bytes(sha256(canon({"seed": base_seed, "purpose": purpose, "key": key})).digest()[:8], "big")`。
3. **严格 1-based 执行器与 `END = L + 1`**：
   - `MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}`；遇首错立即返回（不预扫描整串，如 `down jump` 报 `collision@1`）；不在首次到达目标时提前停止。
   - 4 类标准错误名：`collision`、`out_of_bounds`、`illegal_action`、`goal_not_reached`（报告首次出现按 `[S3]` C4 附课程英文术语对照）。
   - 通用执行器保留 `start == goal` 且空路线 `valid=True` 的边界语义；正式入库过滤 `start == goal`、不可达及 $L^* < 3$。
4. **确定性 BFS 与最优性**：固定邻居顺序 `("up", "down", "left", "right")`；`is_optimal` 仅对 `valid=True` 路线定义为 `len(actions) == shortest_length`（支持多条等长最短路），`invalid` 时为 `null`。
5. **严格解析与 `abstain` 计入二分类 Macro-F1**：
   - `parse_plan(raw_text)`：仅 strip、转小写、按任意空白 split；不删标点、不拆粘连词（`rightright`）、不过滤未知词。
   - `parse_verdict(raw_text, L)`：整串严格匹配、不自动改大小写、不接受旧别名；错误码优先级 `syntax > unknown_reason > step_range`（`step` 不符 ASCII `^[1-9][0-9]*$` 属 `syntax`；动作错超 `[1, L]` 及 `goal_not_reached` 不等于 `L+1` 属 `step_range`）。
   - `parse_error` 与 `inference_error` 均记为 `abstain`，在二分类 Macro-F1 中仅对其真实类别贡献 FN，绝不剔除后重算；首错定位/原因/联合准确率以全部 `N_gold_invalid` 为分母，漏判与 `abstain` 均计错。
6. **双最优性与严格评分入口**：
   - 并报 `optimality_all`（分母 $N$）与 `optimality_success`（分母成功数，0 分母记 `null`/`N/A`）。
   - 必须按 `sample_id` 连接冻结清单（严禁 `zip`）；缺失自动补 `inference_error` 留在分母；多余或重复 ID 直接抛出 `ScoringError`。
7. **单/双编辑引擎与分布控制**：
   - 有效非最优默认 `round_trip`（长度 $L^*+2$），构造记录落盘 `private/valid_construction.jsonl`。
   - 4 类编辑 `substitute`/`delete`/`insert`/`truncate`（未知词固定 `"jump"`），统一 1-based 原基底锚点，按 B2 规范化（真前缀归 `truncate`，其余取最小锚点），候选长度上限 $L^*+2$（B5）。
   - OOD 双编辑：同基底独立提出、各自规范化后 `|a1 - a2| >= 2`、至多一个 `truncate` 且另一锚点更小、大锚点优先确定性回放、`solo_execution` 双双 invalid、组合 invalid 且不同于基底与两条单编辑。
   - `dev`/`test_id`/`test_ood` 无效槽位按最短路长分箱 `3-4` / `5-6` / `7+` 预先按三者合并任务池比例分配（B3）；偏差超 10 个百分点标记并分箱补报。
8. **关键诊断与公平对照**：
   - 共享初始路线：同一模型、同一 `sample_id` 的全部端到端条件（`G / S / E / 改进分支`）从完全相同的初始生成 `raw_text / actions` 出发。
   - `regen_reference`（`[S3]` C2）+ **新增 `dev` 反馈遮蔽/打乱诊断**（同一修复器对比真实反馈 vs 空反馈 vs 打乱反馈，真正证明修复器利用了诊断，而非单凭超过 `regen_reference` 断言）。
   - `case_traces.jsonl`（`[S3]` C1，9 类自动 tag，按固定规则字典序取前 $k$ 条）+ 确定性解码（`do_sample=False`）。

### 3.2 剥离的多人包袱（相对 `[S3]`）
1. **取消 `diag` split**：原占用的 40 个官方环境与 120 条训练样本全部归还 `train`：
   - **环境分配**：`dev=60`、`test_id=60`、`test_ood=60`，其余全部归 `train`（按 `[S3]` p.23 登记去重总环境数 817 计为 `train=637`，`[正式构建时按实测去重环境总数 N_env - 180 锁定]`；四者完整 `env_hash` 两两不相交）。
   - **冻结样本配额（精准用满 `[S1]` p.5 上限与 `[S3]` D2 `60/70/70` 口径）**：

| Split | `generate` | `verify` | `repair` | 合计 | 口径说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **train** | 1,200 | 1,400（700 valid [350+350] / 700 invalid [175×4]） | 1,400（350×4 invalid） | **4,000** | 全单编辑；`generate` 在 `train` 全部环境（按 `[S3]` 计 637 个）按稳定顺序轮询抽取 |
| **dev** | 60（60 互异环境） | 70（35 valid [18+17] / 35 invalid [9/9/9/8]） | 70（18/18/17/17 invalid） | **200** | 唯一用于基线选型与超参冻结 |
| **test_id** | 60（60 互异环境） | 70（35 valid [18+17] / 35 invalid [9/9/9/8]） | 70（18/18/17/17 invalid） | **200** | 单编辑 ID 正式评测 |
| **test_ood** | 60（60 互异环境） | 70（35 valid [18+17] / 35 double-error [9/9/9/8]） | 70（18/18/17/17 double-error） | **200** | **受控双编辑仅作用于 `verify`(35 无效) 与 `repair`(70)**；`generate`(60) 严格标明“留出环境端到端对照”，不冒称双错 E2E |

2. **取消 A/B/C 多角色交接仪式**，改为单仓库单一真相源 + 自动化审计脚本。
3. **解除基线同家族限制**（详见 §5.1 三基线设置）。
4. **基线修复纯净训练**：基线 `M0` 的 `repair` 训练 100% 使用 `basic` 格式（`invalid | step=<k> | reason=<r>`），彻底消除旧版 A1 三分混合导致的基线训练-推理格式失配。
5. **协议版本**：`schema_version = "2.0"`、`contract_version = "2.2"`。

### 3.3 v2.2 核心推理契约：`ST-CoT` 验证与 5 项在线自洽门控

#### (1) 双格式统一对象（默认 `stcot-indexed`，Phase 1 保留双支持）
规范统一为严格两段式：`<state_trace> || <standard_verdict>`。以下全部示例均基于 `[S3]` p.16 边界地图（6×6，`start=[0,0]`，`goal=[0,2]`，唯一障碍 `[1,0]`）并经 4 邻接逐点手算验核；两种格式共用同一个 `ParsedCotTrace` 数据对象：

- **默认格式 A（步号显式去括号版 `stcot-indexed`）**：保留显式步号 `k:` 与编号输入动作 1-to-1 对齐并可直接复制到 `step=k`：
  - `valid`（`right right`）：`0:0,0 1:0,1 2:0,2=G || valid`（空路线且 `start==goal`：`0:0,0=G || valid`）
  - `collision`（`down right`）：`0:0,0 1:1,0! || invalid | step=1 | reason=collision`
  - `out_of_bounds`（`up right`）：`0:0,0 1:-1,0! || invalid | step=1 | reason=out_of_bounds`
  - `illegal_action`（`right jump`）：`0:0,0 1:0,1 2:? || invalid | step=2 | reason=illegal_action`
  - `goal_not_reached`（`right`）：`0:0,0 1:0,1 2:END! || invalid | step=2 | reason=goal_not_reached`（空路线：`0:0,0 1:END! || invalid | step=1 | reason=goal_not_reached`）
- **备选格式 B（极简隐式位置版 `stcot-compact`）**：`0,0 1,0! || invalid | step=1 | reason=collision`。
- **单例 tokenizer 长度参考**（`[S4]` 使用 `tokenizers 0.21.4` 在碰撞例上实测，不含特殊 token，三种格式均精确解码；已在本地练习轨全量 4,600 条复核 0 `<unk>`，正式轨官方 `train/dev` 待 Stage 1 复测）：
  - `0:[0,0] 1:[1,0]! || ...`：Flan-T5-small/base = 28，BART-base = 24
  - `0:0,0 1:1,0! || ...`（`indexed`）：Flan-T5-small/base = 23，BART-base = 22
  - `0,0 1,0! || ...`（`compact`）：Flan-T5-small/base = 18，BART-base = 18
  - Pilot/Dev 配对对照规则：固定输入编号、训练样本、更新步数与解码上限，先看 35 条无效 `dev` 上的定位命中数，表现相当再按右侧裁决截断率与 P95 输出长度定稿。

#### (2) `parse_cot_verdict` 双口径计分与 `S+` 5 项在线自洽门控
- **主口径（选项 A）**：要求 `||` **恰好出现一次**，且右侧原封不动通过严格 `parse_verdict(verdict_part, L)`；缺失/重复 `||` 或右侧失败均记 `parse_error`（`abstain`），且 `S+` 保留原路线不修复。
- **敏感性附报（选项 B）**：`metrics.json` 同时自动记录 `strict_cot_macro_f1`（左侧 `trace_parse_ok=False` 或自洽性失败时一并计 `abstain`）、`trace_parse_ok_rate`、`trace_exact_match_rate`（离线与真实执行轨迹比对）、`trace_verdict_consistent_rate` 与 `s_plus_usable_coord_rate`（`S+` 实际拿到非空坐标的比例）。
- **`S+` 5 项在线自洽门控（零障碍/零目标/零执行器泄漏，仅查公开输入 `(start, candidate_actions)` 与模型自身输出）**：仅当右侧合法且左侧同时满足以下 5 条时，`S+` 才提取非空 `last_safe_position` 与 `attempted_position`；右侧合法但左侧任一条件失配时，保留 `step/reason/failed_action` 并将两个坐标字段均置 `null` 进行修复：
  1. `trace_parse_ok == True`；
  2. 轨迹长度与步号严格自洽：`len(trace_tokens) - 1` 等于右侧 `verdict.step`（`valid` 时等于候选长度 `L`）；若为 `stcot-indexed`，显式步号须严格连续等于 `0, 1, ..., len-1`；
  3. 轨迹终止标记与右侧 `verdict.reason` 匹配（`=G` $\leftrightarrow$ `valid`；`!` $\leftrightarrow$ `collision`/`out_of_bounds`；`?` $\leftrightarrow$ `illegal_action`；`END!` $\leftrightarrow$ `goal_not_reached`）；
  4. 轨迹起点严格等于公开输入起点 `trace_entries[0].coord == task.start`；
  5. 对每一步带坐标转移 $t \ge 1$，相邻坐标差严格等于公开候选动作方向 `(r_t - r_{t-1}, c_t - c_{t-1}) == MOVES[candidate_actions[t-1]]`（天然同时拦截对角线跳变如 `0,1 -> 1,0` 与方向反例如候选第 1 步 `down` 却写出 `0:0,0 1:0,1!`；`out_of_bounds` 负坐标如 `up` 对应 `0,0 -> -1,0!` 仍满足方向差；`?` 与 `END!` 不含坐标，坐标链止于 `step-1`）。
- **无泄漏强制测试守卫**：`S/S+` 分支测试接入 `NoExecutorGuard`（一旦调用在线执行器立即触发 `ContractError` 失败），且剥离全部私有真值字段后预测结果必须逐字复现。

#### (3) 修复策略与可控前缀探索（`P-A`）
- **默认基线/主线修复**：全路径状态引导修复（输出纯动作串，零新增解析风险）。
- **练习轨/Dev 受控子探针 `P-A`**：对比 ① 全路径状态修复 vs ② 可撤回前缀后缀修复 `keep p | <suffix>`（允许 `p=0` 退化为全路径，训练标签取能接成全局最短路的最长合法前缀；支持在 `S` 晚报时避免硬锁死前缀），按验证器“早报 / 报准 / 晚报”分层统计成功率与输出 token，只有确证净收益大于新增解析风险时才纳入正式改进。

---

## 4. 模块目录结构（面向 12% Code Interview）

纯 CPU 契约包 `src/p6_core/` **零三方依赖（仅 Python 3.9+ 标准库）**，所有测试同时兼容 `python3 -m unittest` 与 `pytest`。

```text
NLP_Project6/
├── DESIGN_v2.md                         # 本定稿文档（v2.2 · Locked）
├── pyproject.toml                       # 包配置（core 零依赖；[gpu] 为可选依赖组）
├── prompts/                             # 版本化提示词模板（全部计入 prompt_hash）
│   ├── grid_v2.txt                      # 统一 0-based 网格描述模板
│   ├── tasks_basic_v2.json              # 生成 / 直接验证 / 基础修复模板（含动作编号开关）
│   └── tasks_stcot_v2.json              # ST-CoT 验证 / 状态修复模板
├── src/
│   ├── p6_core/                         # 【Phase 1 优先实现：100% 纯 CPU 零三方依赖】
│   │   ├── __init__.py
│   │   ├── errors.py                    # DatasetError, ContractError, ScoringError
│   │   ├── types.py                     # 不可变 dataclass 契约类型
│   │   ├── hashing.py                   # canon(), env_hash, task_hash, candidate_id,
│   │   │                                # derive_seed() (B7), file_sha256()
│   │   ├── executor.py                  # validate_task(), execute(), shortest_path() (BFS)
│   │   ├── parser.py                    # parse_plan(), parse_verdict(), parse_cot_verdict()
│   │   │                                # (含 5 项在线自洽门控), format_stcot_target(),
│   │   │                                # format_feedback() (严格白名单), extract_self_feedback(),
│   │   │                                # select_coord_null_sample_ids() (15% 确定性置空)
│   │   ├── edits.py                     # round_trip、单/双编辑、B2 规范化、确定性回放、solo 校验
│   │   ├── synthetic.py                 # 几何先验 6×6 合成网格生成器（1–5 障碍、L*>=3、
│   │   │                                # 支持任意 H×W 与 forbidden_env_hashes 0 交集校验）
│   │   ├── dataset_builder.py           # 统一构建管线（practice 合成 / formal PPNL）、
│   │   │                                # B1 槽位、B3 分箱、JSONL/manifest 落盘与全套审计
│   │   ├── scorer.py                    # 统一评分（严禁 zip、abstain Macro-F1 + 严格敏感性、
│   │   │                                # 双最优性、错误/分箱/含-jump 分组、K1->K2 转移计数、
│   │   │                                # 按 env_hash 聚类的配对 Bootstrap 95% CI、case_traces 打标）
│   │   └── ledger.py                    # 逐调用成本账（CPU / 4060 Ti 练习 / 4060 Ti 正式分账；实际 vs 独立等效）
│   ├── p6_models/                       # 【Phase 2：GPU 接入后实现】
│   │   ├── prompt_builder.py            # 白名单字段渲染 + 官方 tokenizer 长度与无 <unk> 预检
│   │   ├── constrained.py               # 动作/裁决受约束解码 LogitsProcessor
│   │   ├── hf_runner.py                 # Flan-T5 / BART 统一推理 -> ModelCallResult
│   │   ├── trainer.py                   # per_task 与 multitask 训练（<=3 epochs）+ Pilot 测速
│   │   └── pipeline.py                  # G / S / E / S+ / E+ 调度器（共享初始缓存、K=1,2 迭代）
│   └── p6_upstream/                     # 上游 PPNL 适配器
│       ├── ppnl_importer.py             # 固定 commit 4 文件读取与过滤审计
│       └── upstream_parity.py           # AST 隔离抽取 is_goal + SHA-256 强校验（正式构建强制运行）
├── scripts/                             # 薄 CLI 入口（零业务逻辑）
├── tests/                               # 【Phase 1 100% CPU 单测全覆盖】
│   ├── test_hashing_and_p16.py          # 第 16 页 3 个精确 64-hex 哈希与执行例
│   ├── test_executor_and_p17.py         # 第 17 页全部 13 个执行例 + BFS 多最短路 + 边界异常
│   ├── test_parser_and_stcot.py         # 第 17 页全部 7 个解析例 + B6 优先级 + ST-CoT 5 项自洽/方向反例/15% 掩码
│   ├── test_upstream_parity.py          # Layer 1 离线规格与 jump 差异测试 + Layer 2 真实文件 AST/SHA256 钩子
│   ├── test_edits_and_replay.py         # 单/双编辑 B2 规范化、间隔>=2、truncate、回放与 solo 校验
│   ├── test_synthetic_and_builder.py    # 合成分布、0 交集黑名单、全套 4000/200/200/200 构建与审计
│   └── test_scorer_and_p14.py           # 第 14 页 Macro-F1 例、零分母、缺失/重复 ID、转移计数与聚类 Bootstrap
└── artifacts/
    ├── practice/                        # 练习轨产物
    └── formal/                          # 正式轨产物（本机 RTX 4060 Ti 8GB 从官方数据零起生成）
```

---

## 5. 实验设计：三基线 + 因果阶梯消融 + 精选高分扩展

### 5.1 基线模型与 Pilot 门控（依据 `[S1]` p.2, p.4–5）
- **三基线设计（方案 A，精准措辞）**：在相同 4,000 训练样本、相同 ≤3 epochs 与解码配置下，于 `dev` 与 `test_id` 上比较：
  1. `google/flan-t5-small`（约 ~77M，`[待 Pilot 精确登记参数量与 revision]`）
  2. `google/flan-t5-base`（约 ~248M，`[待 Pilot 精确登记]`）
  3. `facebook/bart-base`（约 ~139M，`[待 Pilot 精确登记]`）
  - **科学解读边界**：两个 Flan-T5 提供**同家族规模对照**；BART-base 提供**跨系统对照**（架构、预训练目标、指令微调与分词器同时变化，不夸大为单变量“纯架构解耦”）。三者共同构成质量–成本散点图与非支配 Pareto 前沿分析。
- **Pilot 先行（`[S1]` p.5 强制要求）**：正式大规模运行前，以对应正式训练开头的 30–50 个更新步（直接计入每子集 ≤3 epochs，不另占额外训练轮次）+ 一小批 `dev` 完整自回归解码，实测吞吐、峰值显存（allocated/reserved）、目标长度 P95、截断率与端到端耗时，外推全部预算（所有耗时均以 Pilot 实测为准，不预设“<5 分钟”）；若预算紧缩则优先保两个 Flan-T5。
- **主模型冻结选型**：仅凭 `dev` 三项 0–1 指标均值选出 **1 个主模型**：
  $$\text{Score}_{\text{dev}} = \frac{1}{3}\bigl(\text{Gen SR} + \text{Verify Macro-F1} + \text{Controlled Repair(E) SR}\bigr)$$
  平局选参数量较小模型；选型结果、checkpoint 哈希与 `dev run_id` 在查看任何测试集前写入 `primary_selection.json`。

### 5.2 练习轨 2×2 方法定位 + 正式轨单因子聚焦消融

为确保收益可归因到单一改动、杜绝未见格式 OOD 假掉分，并直面核心研究问题（*给定同一条初始路线、同一次修复机会，模型预测的坐标反馈能多救回几条、改坏几条、多花多少推理成本*），实验分两阶段推进（所有端到端分支严格共享同一份初始生成 $p^{(0)}$）：

1. **4060 Ti 合成练习轨 2×2 受控方法探针（统一锁定 `K=1`）**：
   - `M0`（`per_task` + Direct Verify + Basic Repair + `K=1`）
   - `M1`（`per_task` + `ST-CoT` Verify + State Repair + `K=1`）
   - `M2`（`multitask` + Direct Verify + Basic Repair + `K=1`）
   - `M3`（`multitask` + `ST-CoT` Verify + State Repair + `K=1`）
   - **天然面板单因子隔离**：`verify` 面板 `M0` vs `M1` 单因子隔离 `ST-CoT`；受控 `repair(E)` 面板 `M0` vs `M1` 单因子隔离状态反馈；`M0/M1` vs `M2/M3` 单因子隔离 `multitask`。
   - **低成本子探针**：在 `M1`/`M3` 上零重训叠加 `K=1` vs `K=2`（`P-B`）与无约束 vs 受约束解码（`P-C`）；在合成 `dev` 运行 `P-A`（全路径 vs `keep p | suffix` 按早报/报准/晚报分层）及反馈遮蔽/打乱诊断。
   - **迁移规则**：练习轨用于筛选出最值得验证的正式改进方法带往正式轨；正式轨在 `artifacts/formal/` 从官方数据和原始预训练 checkpoint 从零重新开始，无须为证明独立而在正式轨重跑整套练习矩阵。
2. **RTX 4060 Ti 正式轨主表与聚焦消融（仅对官方 `dev` 选出的主模型）**：
   - **正式主表（`K=1` 公平主比较）**：在 `test_id`（单错）与 `test_ood`（受控双错 + 留出环境对照）上报告 `G`、`S_base`、`E_base` 与胜出改进方法（`S+`, `E+`, `K=1`）；同步报告共享缓存下的真实耗时与独立运行等效成本。
   - **迭代修复单列分析（`K=2`）**：复用 `K=1` 的 $p^{(1)}$，展示 `K=1 -> K=2` 的救回数、改坏数、净收益与边际 GPU 秒/token。
   - **聚焦消融研究（锁定 15% 确定性坐标 `null` 主消融）**：
     - **若胜出方法含状态坐标反馈（`M1` 或 `M3`）**：在改进模型的 1,400 条修复训练记录中，按 `gold reason` 分层（固定序 `[53, 53, 52, 52]` = 精确 **210 / 1,400 = 15%**，每条 `sample_id` 仅出现一次），通过确定性 B7 派生随机流选取 210 条记录，**保留两个坐标字段名并将两值同时置为 `null`**（`last_safe_position=null | attempted_position=null`），不动基线 `M0`。
     - **同检查点零重训单因子评测**：在相同 70 条受控修复样本、同一 checkpoint、同一诊断（`step/reason/failed_action`）、`K=1` 与相同解码下，逐条配对比较“给坐标 vs 双 `null`”的救回/改坏计数与边际开销（Report 归因最洁净，Code Interview 可直接拿单条 `sample_id` 现场重放）。同时单列报告 `S+` 真实自洽回退率与回退子组的修复成功率（不把 15% 均匀掩码与真实难例回退混为一谈）。
     - **若练习轨胜出为纯共享权重（`M2`）**：正式聚焦消融固定反馈格式与 `K=1`，单因子比较 `multitask`（1 共享权重）vs `per_task`（3 独立权重）；共享权重理论省约 2/3 存储，峰值显存与总训练 token 均以正式轨 `RTX 4060 Ti` 实测为准。

### 5.3 收敛后的必做扩展（Top 4）与预算门控扩展（Tier-2）

为避免过度扩张稀释主线，严格按 ROI 分级：

| 层级 | 编号与项目 | 最小严谨交付与得分贡献 |
| :--- | :--- | :--- |
| **Tier-1 必做 #1** | **错误阶数 × 迭代轮数（仅 `m∈{1,2} × K∈{1,2}`）+ Poster Theory 转移恒等式** | 复用第 1 轮输出，给出 `invalid→valid`（救回数）、`valid→invalid`（改坏数）转移计数表与额外 token / GPU 秒。恒等式 $\Delta\text{SR}_{1\to 2} = (N_{\text{rescued}} - N_{\text{regressed}})/N$ 用于核账；**可被实验检验的理论预测**：带早停的 `E` 改坏数恒为零（$N_{\text{regressed}} \equiv 0$，一旦非零先查实现），而 `S` 错拒有效路线且修复失败时改坏数可上升（也可能实测为零）。同时命中 Poster Theory 10 pts 与 Efficiency 7 pts |
| **Tier-1 必做 #2** | **按 `env_hash` 聚类的配对 Bootstrap 95% CI** | 主表维持单一固定种子 `405106`；同一 split 内按完整 `env_hash` 聚类重采样报告关键差值 95% CI（0 额外 GPU 耗时，直面 60 条单条占 1.67pp / 70 条占 1.43pp 的小样本波动） |
| **Tier-1 必做 #3** | **输入候选动作编号受控消融（`1:down 2:right` vs `down right`）** | 在 `dev` 上仅切换输入是否带 1-based 步号，对比全部无效例的定位准确率、晚报率与输入 token，直接定量检验 `wrong_step` 有多少源于隐式计数困难 |
| **Tier-1 必做 #4** | **Zero-shot Prompting 实测参照** | 用主模型微调前同一 checkpoint 跑 `generate`（固定提示/解码/样本，0 训练成本），直呼题目 *"Prompting and Fine-tuning"* 并量化微调的质量–训练成本 ROI（作为实测参照，不预设必然低于微调） |
| **Tier-2 预算门控** | **仅在主表与 Tier-1 全部闭合且正式轨算力/时间充裕时单列附表** | ① **次模型迁移验证**（把胜出改进迁移到 `Flan-T5-small`，冲击 23 分效率亮点）；② **额外 2 种子稳健性附表**；③ **高密 6×6 或 7×7 纯推理 OOD 附表**（仅作可选补充，绝不混入 200 条主表，不削弱双错主叙事） |
| **明确砍掉** | 三错与 `K=3`、三套网格编码横评、Best-of-$B$ 验证器重排、预先 Loss 重加权 | 避免引入新分布噪声、复杂计费与过度工程（Loss 重加权仅在 Multitask 日志证实长目标主导梯度时才考虑） |

### 5.4 OOD 分层披露与结果可追溯要求（针对审校红旗 #3）
- 明确区分 `test_ood` 的**受控双编辑评测**（`verify` 35 无效 + `repair` 70）与**留出环境端到端评测**（`generate` 60）。
- 按 **基底长度分箱（`3-4 / 5-6 / 7+`）**、**首错原因（4 类）** 与 **是否含 `"jump"`** 分别报告精确 `n/N`（识别第一错遮蔽第二错的现象）。
- 报告中至少包含 **2 个真实修复案例**，从结果表计数逐层追溯到 `sample_id`、原始文本、反馈来源、编辑日志与最终执行轨迹。

---

## 6. 上游 `is_goal` 一致性测试分层策略（采纳审校强化）

- **Layer 1（离线 Mac 必跑）**：按 `[S3]` p.2 核验的上游规格，对批量随机规范四动作路线验证 `valid→1`、`collision→2`、`out_of_bounds / goal_not_reached→0` 一致性；同时**显式单测严格策略的预期差异**——包括 `jump right right`（依据 `[S3]` p.2“未知 token 被忽略”及外部审校对照固定提交确认，上游判 `1`，本地严格判 `illegal_action@1`；Layer 2 将实测复核）、大写词与粘连词 `rightright`。
  - **关键辨析（保留 `insert("jump")`）**：因上游忽略未知词，对任何最短路插入 `"jump"` 都会被上游判 `1`；若在造数时排除此类二元差异，会导致 `illegal_action` 的 `insert` 编辑全部失效，违背 `[S1]` 要求覆盖 `invalid action token` 与插入错误的本意。因此遵循 `[S3]` p.2 原则：**规范四动作路线 100% 一致，非法词严格策略显式测试并披露差异，不从造数中删除 `insert("jump")`**。
- **Layer 2（正式构建强制门控）**：`build_formal_data.py` 运行时**必须**定位真实 `executor-point-sg.py`，强校验文件 SHA-256 == `375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4`（缺失或哈希不符直接报错中止），通过 `ast` 仅抽离 `is_goal` 函数（不执行顶层脚本）对全部正式规范四动作路线执行逐条一致性回归并把审计摘要写入 `data_manifest.json`。

---

## 7. Phase 1 纯 CPU 核心模块与单测验收清单（Go · 立即实施）

立即实现 `src/p6_core/`、`src/p6_upstream/`、`prompts/` 与 `tests/` 并达到 **100% 单测通过**：

1. **`hashing.py` & `test_hashing_and_p16.py`**：精确复现 `[S3]` p.16 三个 64 位 SHA-256 哈希；拒收 `bool` 与浮点数；验证 B7 子种子确定性。
2. **`executor.py` & `test_executor_and_p17.py`**：覆盖 `[S3]` p.17 全部 13 个执行例、p.16 完整 `ExecutionResult`、`down jump` 首错优先、越界负索引、经过目标再离开、空串与 `END=L+1`、粘连动作、多条等长最短路均判最优、`start==goal` 边界与 `DatasetError`。
3. **`parser.py` & `test_parser_and_stcot.py`**：覆盖 `[S3]` p.17 全部 7 个解析例、B6 优先级（`syntax > unknown_reason > step_range`）、`L=0` 边界、`ST-CoT` 双格式（`indexed` / `compact`）共用轨迹对象解析、**5 项在线自洽门控（含 `[0,1]->[1,0]` 对角线反例 + 公开起点/动作方向反例 `down` 却写 `0:0,0 1:0,1!` + `S+` 双 `null` 回退与 `NoExecutorGuard` 0 泄漏断言）**、以及 **15% 确定性坐标置空掩码（210/1,400，四类分层 `[53,53,52,52]`）**。
4. **`upstream_parity.py` & `test_upstream_parity.py`**：Layer 1 离线批量规范四动作一致性 + `jump right right` 等严格差异测试（保留上游结果与严格标签并汇总差异数）+ Layer 2 `ast` 抽离与 SHA-256 强校验钩子（含缺失/篡改哈希报错单测）。
5. **`edits.py` + `synthetic.py` + `dataset_builder.py` & 对应单测**：`round_trip`、单/双编辑 B2 规范化、`|a1-a2|>=2`、单 `truncate` 约束、大锚点优先确定性回放、`solo_execution` 双校验、任意 `H×W` 与 6×6 几何先验生成器、`forbidden_env_hashes` 0 交集校验、全量 `4,000 / 200 / 200 / 200` 合成构建与端到端审计通过。
6. **`scorer.py` + `ledger.py` & `test_scorer_and_p14.py`**：精确复现 `[S3]` p.14 Macro-F1 例（`2/3, 0, 1/3`）、选项 A+B 双口径输出、**显式 `Feasibility` 断言（`start≠goal` 正常空路线 `feasible=True, success=False`；缺失输出两项分子均为 0 且留在分母）**、**受控 `Repair SR` 分母=70 与端到端 `SR` 分母=60 断言**、双最优性与零分母 `null/N/A`、重复/多余 ID 抛 `ScoringError`、`K=1 -> K=2` 转移恒等式核账（含带早停 `E` 改坏数恒为 0 断言）、按 `env_hash` 聚类配对 Bootstrap 95% CI、9 类 `case_traces` tag 与成本分账器。
