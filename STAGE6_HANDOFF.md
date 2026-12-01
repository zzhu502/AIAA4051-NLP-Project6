# AIAA 4051 NLP Project 6 — Stage 6 推进与新对话交接总纲

> **交接时间**：2026-12-01  
> **当前起点**：正式轨 **Stage 1 → Stage 5 已 100% 闭环并永久封板**于 `artifacts/formal/run_formal_v22/`；**Stage 6.1 代码与单测及外部审校包均已就绪但用户尚未执行任何 Stage 6 操作**。

---

## 1. 已完成且永久封板的正式轨产物（严禁修改！）

1. **Stage 1（正式数据集与预检）**：
   - `artifacts/formal/data_formal_v22/`：`track="formal"`、`dataset_version="formal-v2.2-seed405106"`，官方 PPNL commit `5fd0376fc50ae9860bc986085165ebac5675fd44`，去重 **817** 环境（`637/60/60/60`，0 交集），`4,000/200/200/200` 精确配额（0 shortfalls），Layer 2 真实 `executor-point-sg.py`（SHA-256 精确匹配）6,305 条规范路径 **100% 一致**；
   - `artifacts/formal/tokenizer_benchmark_formal_train_dev.json`：仅读 `train/dev`，三模型 0 `<unk>`，max in `244 < 384`，max ST-CoT tgt `81 < 128`。
2. **Stage 2–5（主线 + 全部 Tier-1 永久封板）**：
   - 产物目录：`artifacts/formal/run_formal_v22/`（**严格只读保护，绝不可覆写！**）
   - 关键交付文件：`primary_selection.json`、`summary_tables.md`、`summary_bundle.json`、`run_manifest.json`、`cost_ledger.jsonl`（12/12 权重 100% 完整，4 段 Option A `:pilot` + `:resume` 精确分账）。
   - **冻结主模型**：`google/flan-t5-small`（76,961,152 参数，`lr=1e-3`，`Score_dev=0.3169` > `bart_base 0.3072` > `flan_t5_base 0.2857`）。
   - **主模型 `M0 → M3` 核心正式成绩（全部 95% CI 严格 `> 0`，1 份 77M 权重仅训 `181.4s / 2,176 MB Res`）**：
     - `dev`: `G 3.3%→45.0%`、`VerF1 0.6317→0.8693`、`Loc 28.6%→60.0%`、`Ctrl E 28.6%→50.0%`（`K=2` `52.9%`）、`Ctrl S 15.7%→40.0%`；
     - `test_id`: `G 5.0%→58.3%`、`VerF1 0.6513→0.7917`、`Loc 34.3%→57.1%`、`Ctrl E 22.9%→42.9%`（`K=2` `45.7%`）、`Ctrl S 12.9%→28.6%`；
     - `test_ood`: `G*(holdout) 3.3%→45.0%`、`VerF1 0.6445→0.8693`、`Loc 25.7%→65.7%`、`Ctrl E 5.7%→27.1%`（**`K=2` 飙升至 `40.0%`，`+9/-0` 仅 `2.53s`**）、`Ctrl S 4.3%→17.1%`（`K=2` `22.9%`，`+4/-0`）。
   - **不变量与成本**：16/16 组 `K=1→K=2` 转移恒等式 `PASS`；8/8 组 `E/E+` 改坏数 `0`；全部 `S/S+` 线上执行器调用 `0`；全流程实际支出 **`25.04 min`（`0.417 GPU-h`）**，`gpu_4060ti_practice == 0`。

---

## 2. 上轮自查发现的 4 大真实硬伤（驱动 Stage 6）

1. **`93.9%` E2E 自确认不动点塌缩**：`dev` `M3 E2E G` 失败 33 条中，即便符号执行器 `E+` 精准报错，贪婪修复器仍有 **`31/33 (93.9%)` 原样复读相同失败路径**（`32/33 = 97.0%` 同错误前缀），导致 `dev`/`test_id` 上 `E2E S+/E+ vs G = +0.00pp`。
2. **`collision` 定位率 `1/27 (3.7%)` 且占全部 E2E 失败的 `72.5%`**：三 split 上 `out_of_bounds` 和 `illegal_action` 定位均为 `27/27 (100%)`，唯独 `collision` 定位 `1/9, 0/9, 0/9`，且撞墙占全部 91 次 E2E 失败的 66 次（根因：稀疏坐标字符串列表难以做非局部集合查表）。
3. **归因与锚定隐患**：`dev` `M3` `Real vs Shuffled` 差值 `+2.86pp [-7.14, +13.24]` 不显著；`test_ood` 双错受控修复 `Ctrl E+_k1 (27.1%)` / `E+_k2 (40.0%)` 低于盲目重生成 `regen_reference (47.1%)`。
4. **正式轨完整度缺口**：缺少主模型正式轨 `M1 / M2` 完整 2×2 拆解；且另两基线 `BART-base / Flan-T5-base` `M0` 在 `test_id` `Gen SR = 0.0%`，需跨架构 `M3` 验证普适性与完整 3 模型 Pareto 前沿。

---

## 3. 工作区当前未提交的新增文件（全部已测绿，待用户执行）

当前 Git HEAD 仍为 `6a5d995`，工作区有以下 4 个新增待推进文件（`src/` 与既有脚本 0 改动，全套回归 **47/47 passed**）：
1. **`FORMAL_REVIEW_HANDOFF.md`**：自包含、反谄媚外部审核模型交接包（**用户尚未发给外部审核模型**）。
2. **`scripts/run_tier2_extensions.py`**：Stage 6.1 独立附表脚本，覆盖：
   - **6A**：跨规模/跨架构 `M3`（`facebook/bart-base` 139M + `google/flan-t5-base` 248M，复用封板 `M0` 补测 `test_ood`）；
   - **6B**：主模型 `Flan-T5-small M3` 额外 2 种子（`405107`, `405108`）3 种子均值±标准差；
   - **6C**：主模型正式轨完整 2×2（`M1` 仅补训 `pt_repair_state` + `M2` 仅 Multitask 无 ST-CoT）。
   - 已验证对 `artifacts/formal/run_formal_v22/` 100% 字节级只读保护、8/8 封板权重复用校验通过，产物全部落盘于 `artifacts/formal/tier2_stage6/`（**用户尚未运行**）。
3. **`tests/test_tier2_extensions.py`**：Stage 6.1 端到端隔离/幂等/零泄漏单测（已通过）。
4. **`STAGE6_HANDOFF.md`**：本交接总纲。

---

## 4. 新对话接下来按顺序推进的 4 个清晰里程碑

1. **并行启动线 1（外部审校）**：用户将 `FORMAL_REVIEW_HANDOFF.md` 发给外部审核模型，把审稿反馈带回新对话做联合消化与筛选。
2. **并行启动线 2（运行 Stage 6.1，约 20–24 分钟）**：用户在 WSL2（建议 `tmux new -s p6_s61`）执行：
   ```bash
   cd /home/zzhu/projects/NLP_Project6
   PY=/home/zzhu/.venvs/nlp_project6/bin/python
   $PY scripts/run_tier2_extensions.py \
     --track formal \
     --dataset-dir artifacts/formal/data_formal_v22 \
     --primary-run-dir artifacts/formal/run_formal_v22 \
     --output-dir artifacts/formal/tier2_stage6 \
     --tasks 6a 6b 6c
   ```
   跑完后由新对话零盲区审阅 `artifacts/formal/tier2_stage6/tier2_stage6_tables.md`、`tier2_stage6_summary.json`、`cost_ledger_tier2.jsonl`，并确认 `run_formal_v22/` 零变动。
3. **Stage 6.2（结合外部审校意见实现并验证双非提示创新，严格落盘独立目录 `artifacts/formal/tier2_stage6_innovations/`）**：
   - **创新 A — CPAT（反事实前缀动作禁忌解码，0 重训）**：将验证器诊断的失败 `(prefix, step, failed_action)` 动态编译为 `LogitsProcessor` 破除 93.9% E2E 自确认不动点（可选叠加 Beam-B 自验证重排做推理期 Quality–Compute 曲线），严格遵守 `S+` 0 线上执行器红线；
   - **创新 B — 2D-Grid（二维行索引空间栅格表征，同 4,000 样本 / 3.0 epochs / 77M）**：已预检 Flan-T5 tokenizer `0 <unk>`，定向检验并击穿 `collision 1/27` 障碍查表瓶颈；
   - 严格先写代码 + 单测 → 跑绿全套 `pytest -v` → 用户亲手执行 → 零盲区审阅。
4. **最终交付收官（冲高分三件套）**：基于 Stage 1–5 封板主表 + Stage 6 独立扩展附表，产出 **Report（含 23 分计算效率与 Post-Diagnostic 机理闭环）**、**Poster（含 10 分 Theory 与案例）**、以及 **12% 个人 Code Interview 逐模块深度答辩手册**。

---

## 5. 新对话开场提示词（直接复制发送即可）

> 你好，请先阅读 `AGENTS.md`、`STAGE6_HANDOFF.md` 和 `FORMAL_REVIEW_HANDOFF.md`。  
> 正式轨 Stage 1–5 已经全部完成并永久封板在 `artifacts/formal/run_formal_v22/`（绝不可修改）。Stage 6.1 的独立脚本 `scripts/run_tier2_extensions.py` 与测试已写好并全绿，但我尚未执行 Stage 6.1，也尚未将 `FORMAL_REVIEW_HANDOFF.md` 发给外部审核模型。  
> 请先核验当前仓库与文件状态，随后继续按“分阶段人工门控 + 先测后跑 + 独立判断批判性思考”的模式指导我推进：  
> 1）先并行推进 Stage 6.1（6A+6B+6C）与外部审核模型审校；  
> 2）等我把外部审核意见和 Stage 6.1 落盘结果交还给你后，再一起定稿并落地 Stage 6.2 的双非提示创新（创新 A：CPAT 反事实前缀动作禁忌解码；创新 B：2D-Grid 二维空间栅格表征）。
