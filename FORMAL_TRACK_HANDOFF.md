# AIAA 4051 NLP Project 6 — RTX 4060 Ti 正式轨完整推进方案与交接总纲

> **交接日期**：2026-12-01  
> **硬件政策决议（教师书面批准）**：*"Thanks for asking. You can use your own GPU resources. Just report your device information and there is no need for a strict hardware normalization."*  
> **当前起点**：Stage 0 代码改造与单测回归已全部完成，官方 PPNL 仓库已就位于 `.cache/ppnl_official`（固定 commit `5fd0376fc50ae9860bc986085165ebac5675fd44`），`artifacts/formal/` 目前完全干净待启动。

---

## 1. 交接现状速览（新对话必读）

### 1.1 为什么直接在本地 RTX 4060 Ti 8GB 推进正式轨？
- **政策明确**：老师已书面批准使用个人自有 GPU，只需如实披露设备信息、无需做严格硬件折算；所有历史 4090 异机迁移与折算预案已全面废止。
- **算力实测充裕**：依据 `PHASE2_PRACTICE_SUMMARY.md` 实测上界，在本机 `NVIDIA GeForce RTX 4060 Ti 8GB`（`bf16` AMP、`BS=4, GA=1`，无须 gradient checkpointing）上，从零跑完整套正式轨主线 + 全部 Tier-1 总计仅需 **约 `32–35 分钟`（`~0.55 GPU-hours`）**，峰值显存仅 **`4,740 MB` Alloc / `5,142 MB` Res**（远低于 8GB 上限）。
- **协作最优解**：用户亲手逐阶段执行命令 → 完整结果直接落盘 `artifacts/formal/` → AI 直接读取全量 JSON/MD 做零盲区审计与评判 → 确认通过后再放行下一阶段。无云卡空转费、无跨机日志截断、无环境漂移，同时最大化覆盖 **12% 个人 Code Interview** 的代码与结果追溯能力。

### 1.2 Stage 0 已完成的正式轨代码就绪改造
1. **真实硬件账本桶与自动设备披露**：
   - `src/p6_core/ledger.py` 与 `src/p6_core/types.py` 的 `VALID_DEVICE_BUCKETS` 已更新为 `("cpu", "gpu_4060ti_practice", "gpu_4060ti_formal")`（不再保留 `gpu_4090_formal`）。
   - `src/p6_models/trainer.py` 新增 `collect_hardware_profile()`，自动采集 GPU 型号、显存、Compute Capability、CUDA/PyTorch/Transformers/Python 版本、CPU/OS 及教师批准备注，并写入 `pilot_report.json`、`phase_a_summary.json`、`phase_b_summary.json`、`run_manifest.json`、`summary_bundle.json` 与 `summary_tables.md` 顶部 **Hardware & Device Disclosure**。
2. **Option A 可续训 Pilot（100% 计入 `≤ 3.0 epochs`，0 浪费步数）**：
   - `scripts/run_pilot.py` 默认开启 `resumable=True`（`--training-regime` / `--task-subset` 可选）：保持完整的 `3.0 epochs` 线性 LR 调度曲线，在第 `pilot_steps`（默认 40）步暂停并保存完整续训状态（`model.safetensors` + `optimizer.pt` + `scheduler.pt` + `rng_state.pth` + `trainer_state.json`），同时用该权重执行 0 梯度的 `dev` 全自回归解码探针（测量延迟、VRAM、输出 P95 与截断率）。
   - `scripts/run_formal_track.py` 新增 `--pilot-resume-dir`：自动发现并严格校验匹配的同轨/同数据集 Pilot 断点，从第 `41` 步无缝续训至精确 `3.0 epochs`（`global_steps == planned_total_steps`），并在 `CostLedger` 中拆分为 `:pilot` + `:resume` 两条精确记账（零隐藏耗时、零重复计费）。
3. **分阶段人工审批闸门（物理封存测试集）**：
   - `scripts/run_formal_track.py` 新增 `--stop-after {phase_a,phase_b,all}`：
     - `phase_a`：仅跑三基线 `M0` 与 `dev` 冻结选型，输出 `primary_selection.json` 与 `phase_a_summary.json` 后立即停机；
     - `phase_b`：自动复用 Phase A 全部 9 个权重，仅跑冻结主模型 `M3`、同检查点 15% 坐标置空、`dev` 打乱反馈诊断、Tier-1 #3 编号消融与 Tier-1 #4 Zero-shot `dev`，输出 `phase_b_summary.json` 后立即停机（**至此全程未加载 `test_id` / `test_ood`**）；
     - `all`：自动复用全部 12 个已训权重（0 重训），**一次性开箱评测 `test_id` & `test_ood`** 并导出 `summary_bundle.json`、`summary_tables.md`、`run_manifest.json`、`cost_ledger.jsonl`（自动重放已复用权重的训练记账，确保单份账本完整覆盖训练 + 推理全成本）。

---

## 2. 不可违反的 6 条正式轨铁律

1. **两轨严格隔离**：严禁读取或复用 `artifacts/practice/` 下的任何数据、checkpoint、缓存或分数；所有正式产物统一落盘在 `artifacts/formal/`，带 `--track formal` 强校验。
2. **测试集单次开箱红线**：在 Stage 4（`phase_b`）全部诊断指标通过用户与 AI 联合审阅前，**严禁打开、统计、评测或查看 `test_id` 与 `test_ood`**（包括 `benchmark_tokenizers.py` 也必须加 `--splits train dev`）。
3. **Option A Pilot 续训与 `≤ 3.0 epochs` 硬上限**：正式轨所有训练子集严格 `epochs = 3.0`，Pilot 梯度步（40 步）通过 `--pilot-resume-dir` 直接计入对应 3.0 epochs 训练，不丢弃梯度步、不额外多训。
4. **锁定统一实验口径（来自练习轨实证结论，见 `PHASE2_PRACTICE_SUMMARY.md`）**：
   - `seed = 405106`、`epochs = 3.0`、`batch_size = 4`、`grad_accum = 1`、`max_input_tokens = 384`；
   - `cot_style = indexed`、`numbered_actions = True`、全路径状态修复（已淘汰 `P-A` 前缀后缀修复）；
   - 分架构学习率：`google/flan-t5-small = 1e-3`、`facebook/bart-base = 8e-5`、`google/flan-t5-base = 5e-4`。
5. **零泄漏与零回退不变量**：全部 `S / S+` 分支线上执行器调用严格为 `0`；全部 `E / E+` 条件 `K=1 → K=2` 改坏数严格为 `0`，转移恒等式 100% 通过。
6. **单边修改与先测后跑**：实验推进期间不随意篡改 `src/` 业务逻辑；若审阅中发现真实 bug，必须先修代码 → 跑绿全套 `pytest -v` → `git commit` 后再重跑对应阶段。

---

## 3. 分阶段门控推进手册（Stage 1 → Stage 6）

> **固定前置环境**（在 WSL2 `/home/zzhu/projects/NLP_Project6` 下执行）：
> ```bash
> cd /home/zzhu/projects/NLP_Project6
> PY=/home/zzhu/.venvs/nlp_project6/bin/python
> EXEC_PATH=.cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py
> ```

---

### Stage 1：官方正式数据集构建 + Layer 2 强制门控 + `train/dev` 只读 Tokenizer 预检

- **资源与预计耗时**：纯 CPU，约 **1 分钟**。
- **用户执行命令**：
  ```bash
  # 1.1 构建官方正式 6x6 数据集（含固定 commit 校验 + Layer 2 executor SHA-256/AST 逐条一致性门控 + 全套审计）
  $PY scripts/build_formal_data.py \
    --ppnl-dir .cache/ppnl_official \
    --executor-path "$EXEC_PATH" \
    --output-dir artifacts/formal/data_formal_v22 \
    --dataset-version formal-v2.2-seed405106 \
    --strict-git-commit

  # 1.2 在 test_id / test_ood 封存期内，仅对 train 与 dev 执行官方 Tokenizer 0-<unk> 与 P95 长度复检
  $PY scripts/benchmark_tokenizers.py \
    --dataset-dir artifacts/formal/data_formal_v22 \
    --splits train dev \
    --output-json artifacts/formal/tokenizer_benchmark_formal_train_dev.json
  ```
- **交还给 AI 审阅的文件**：
  - `artifacts/formal/data_formal_v22/data_manifest.json`
  - `artifacts/formal/data_formal_v22/build_cost_ledger.jsonl`
  - `artifacts/formal/tokenizer_benchmark_formal_train_dev.json`
- **AI 审阅通过门槛（全部满足才放行 Stage 2）**：
  1. `track == "formal"`、固定 commit 为 `5fd0376fc50ae9860bc986085165ebac5675fd44`；
  2. 记录实测官方去重总环境数（核对是否为 `817`，`train = N_env - 180`，`dev/test_id/test_ood` 各 `60`），四 split `env_hash` 两两交集严格为 `0`；
  3. 样本配额精确为 `4,000 / 200 / 200 / 200`（`1,200/1,400/1,400` 与 `60/70/70`），`shortfalls == 0`；
  4. B3 长度分箱（`3-4 / 5-6 / 7+`）偏差核查（是否均 `< 10pp`，若超阈值须显式登记）；
  5. Layer 2 校验：`executor-point-sg.py` SHA-256 精确匹配 `375462625e1c133d5b469037c03a18cbc33160a31b2ba88a0da89a127364a6e4`，规范四动作路线一致率 **100%**，非规范 `jump` 预期差异数已记录；
  6. Tokenizer 只读 `["dev", "train"]`（确认未触碰测试集），三模型全模板 `<unk>` 均为 **`0`**，最大输入长度 `< 384`，最大 ST-CoT 目标长度 `< 128`。

---

### Stage 2：Option A 可续训三基线 Pilot（吞吐 / 显存 / 解码截断门控）

- **设计说明**：对三个基线各自的 Phase A `pt_generate` 子任务跑前 **40 步**（保留完整 3.0 epochs = 900 步线性 LR 调度，保存完整 `optimizer.pt`/`scheduler.pt`/`rng_state.pth`），同时执行 0 梯度的 `dev` 全自回归解码探针（覆盖 `generate`、`verify_stcot_indexed`、`repair_state`）。**这 3 个 40 步断点将在 Stage 3 自动续训，0 浪费步数。**
- **资源与预计耗时**：`RTX 4060 Ti 8GB`，共约 **2 分钟**。
- **用户执行命令**：
  ```bash
  # 2.1 Flan-T5-small (77M, lr=1e-3) Option A Resumable Pilot (pt_generate, steps 1..40 / 900)
  $PY scripts/run_pilot.py \
    --track formal \
    --model-id google/flan-t5-small \
    --training-regime per_task --task-subset generate \
    --pilot-steps 40 --batch-size 4 --grad-accum 1 --lr 1e-3 \
    --numbered-actions \
    --output-dir artifacts/formal/pilots/flan_t5_small_pt_generate

  # 2.2 BART-base (139M, lr=8e-5) Option A Resumable Pilot (pt_generate, steps 1..40 / 900)
  $PY scripts/run_pilot.py \
    --track formal \
    --model-id facebook/bart-base \
    --training-regime per_task --task-subset generate \
    --pilot-steps 40 --batch-size 4 --grad-accum 1 --lr 8e-5 \
    --numbered-actions \
    --output-dir artifacts/formal/pilots/bart_base_pt_generate

  # 2.3 Flan-T5-base (248M, lr=5e-4) Option A Resumable Pilot (pt_generate, steps 1..40 / 900)
  $PY scripts/run_pilot.py \
    --track formal \
    --model-id google/flan-t5-base \
    --training-regime per_task --task-subset generate \
    --pilot-steps 40 --batch-size 4 --grad-accum 1 --lr 5e-4 \
    --numbered-actions \
    --output-dir artifacts/formal/pilots/flan_t5_base_pt_generate
  ```
- **交还给 AI 审阅的文件**：
  - `artifacts/formal/pilots/flan_t5_small_pt_generate/pilot_report.json`
  - `artifacts/formal/pilots/bart_base_pt_generate/pilot_report.json`
  - `artifacts/formal/pilots/flan_t5_base_pt_generate/pilot_report.json`
- **AI 审阅通过门槛（全部满足才放行 Stage 3）**：
  1. 全部 `hardware_profile.gpu_name` 为 `NVIDIA GeForce RTX 4060 Ti` 且 `bf16_active == true`；
  2. 训练峰值 VRAM 均安全低于 8GB（预期最高 `Flan-T5-base` 约 `4.5–5.2 GB` Reserved），无 OOM；
  3. 全部 `decode_pilot` 任务（含 `verify_stcot_indexed`）`truncation_count == 0`，输出 P95 远低于解码上限；
  4. 全部 `resumable == true` 且 `resumable_checkpoint_dir` 存在完整断点文件；
  5. 根据官方数据实测步速外推 Stage 3–5 全流程总耗时，确认预算安全。

---

### Stage 3：Phase A — 三基线 `M0` 正式训练与官方 `dev` 主模型冻结选型

- **设计说明**：通过 `--pilot-resume-dir artifacts/formal/pilots` 自动续训 Stage 2 的 3 个 `pt_generate` 断点（步 `41..900`，合计恰好 `3.0 epochs`），并训完其余 6 个 `M0` 单任务头，在官方 `dev` 上评分并写入不可逆的 `primary_selection.json`，随后在 `phase_a` 闸门自动停机。
- **资源与预计耗时**：`RTX 4060 Ti 8GB`，约 **11–12 分钟**。
- **用户执行命令**：
  ```bash
  $PY scripts/run_formal_track.py \
    --track formal \
    --dataset-dir artifacts/formal/data_formal_v22 \
    --output-dir artifacts/formal/run_formal_v22 \
    --pilot-resume-dir artifacts/formal/pilots \
    --stop-after phase_a
  ```
- **交还给 AI 审阅的文件**：
  - `artifacts/formal/run_formal_v22/primary_selection.json`
  - `artifacts/formal/run_formal_v22/phase_a_summary.json`
  - `artifacts/formal/run_formal_v22/cost_ledger_phase_a.jsonl`
- **AI 审阅通过门槛（全部满足才放行 Stage 4）**：
  1. 确认 `sealed_test_not_yet_loaded == true`、`device_bucket == "gpu_4060ti_formal"`；
  2. 核验 `checkpoints` 中 3 个 `*/pt_generate` 全部显示 `pilot_resumed == true`、`pilot_steps == 40`、`resumed_steps == 860`、`epochs_completed == 3.0`；
  3. 对比官方 `dev` 上三基线 `M0` 的 `Gen SR`、`Verify Macro-F1`、`Ctrl Repair(E) SR`、`Score_dev`、`parse_error_rate` 与训练 loss，确认无欠收敛/发散或格式退化；
  4. 确认 `primary_selection.json` 冻结的主模型 `<PRIMARY_KEY>`（及其 `<PRIMARY_MODEL_ID>` 与对应学习率 `<PRIMARY_LR>`），并锁定下一步 Phase B 参数。

---

### Stage 4：Phase B — 冻结主模型 `M3` 训练与官方 `dev` 全套因果/消融诊断

- **设计说明**：
  - **Step 4a（Option A `M3` 多任务 40 步 Pilot，约 20 秒）**：对 Stage 3 冻结的主模型跑一次 40 步 `multitask + ST-CoT` 可续训 Pilot，实测官方多任务 ST-CoT 的显存峰值与步速（确认在 8GB 内零 OOM），随后立即在 Step 4b 无缝续训（步 `41..3000`，合计恰好 `3.0 epochs`）。
  - **Step 4b（Phase B 完整运行，约 11–12 分钟）**：自动复用 Phase A 全部 9 个权重，续训主模型 `M3` 并训练 Tier-1 #3 两个验证头（`numbered` vs `plain`），在官方 `dev` 完成 `M3` 全套评测、15% 坐标置空对照、`S+` 5 项自洽门控回退统计、`dev` 打乱反馈与 `regen_reference` 诊断、编号消融及 Zero-shot `dev` 参照，输出 `phase_b_summary.json` 后自动停机（**测试集仍处于封存状态**）。
- **用户执行命令**（将 `<PRIMARY_MODEL_ID>` 与 `<PRIMARY_LR>` 替换为 Stage 3 `primary_selection.json` 冻结结果，例如 `google/flan-t5-base` / `5e-4` 或 `facebook/bart-base` / `8e-5`）：
  ```bash
  # 4a. 冻结主模型 M3 Option A Resumable Pilot (steps 1..40 / 3000)
  $PY scripts/run_pilot.py \
    --track formal \
    --model-id <PRIMARY_MODEL_ID> \
    --training-regime multitask --task-subset all \
    --pilot-steps 40 --batch-size 4 --grad-accum 1 --lr <PRIMARY_LR> \
    --cot-style indexed --numbered-actions \
    --output-dir artifacts/formal/pilots/primary_M3

  # 4b. 运行 Phase B（自动复用 Phase A 全部 9 权重 + 自动续训 primary_M3 断点）
  $PY scripts/run_formal_track.py \
    --track formal \
    --dataset-dir artifacts/formal/data_formal_v22 \
    --output-dir artifacts/formal/run_formal_v22 \
    --pilot-resume-dir artifacts/formal/pilots \
    --stop-after phase_b
  ```
- **交还给 AI 审阅的文件**：
  - `artifacts/formal/pilots/primary_M3/pilot_report.json`
  - `artifacts/formal/run_formal_v22/phase_b_summary.json`
  - `artifacts/formal/run_formal_v22/cost_ledger_phase_b.jsonl`
- **AI 审阅通过门槛（全部满足才正式签发“测试集一次性开箱许可”）**：
  1. 确认 `primary_M3` 显示 `pilot_resumed == true`、`pilot_steps == 40`、`resumed_steps == 2960`、`epochs_completed == 3.0`；
  2. 检查官方 `dev` 上 `M3 vs M0` 的核心提升（`Gen SR`、`Verify Macro-F1` / `Loc Acc`、`Ctrl Repair S+/E+`），确认 `parse_error_rate` 与 `trace_verdict_consistent_rate` 健康；
  3. 核查 `s_plus_fallback_dev`（5 项在线自洽门控回退率）、`dev` 打乱反馈 vs 真实反馈 vs `regen_reference`、Tier-1 #3（`numbered` vs `plain`）及 Zero-shot `dev`；
  4. 确认 `cost_ledger_phase_b.jsonl` 中全部 `S/S+` 条件 `executor_calls_online == 0`，且 `sealed_test_not_yet_loaded == true`。
  5. **一旦批准，锁定全部配置与权重，绝不再因测试集分数回头调参。**

---

### Stage 5：Phase C + D — 一次性开箱评测 `test_id` & `test_ood` 并导出完整报告表

- **设计说明**：自动复用 `artifacts/formal/run_formal_v22/checkpoints/` 中全部 12 个已训权重（**0 重新训练**），一次性加载 `test_id` 与 `test_ood`，完成全部 3 基线 `test_id` Pareto 评测、冻结主模型 `M0` 与 `M3` 在 `test_id`/`test_ood` 上的 `K=1` 主表 + `K=1→2` 迭代转移 + 15% 坐标置空同检查点消融 + 聚类 Bootstrap 95% CI + OOD 三轴精确 `n/N` 拆解 + 反挑拣字典序全链路案例抽取 + 双口径 `CostLedger` 结算，最终生成全部正式交付表。
- **资源与预计耗时**：`RTX 4060 Ti 8GB`，约 **8 分钟**。
- **用户执行命令**：
  ```bash
  $PY scripts/run_formal_track.py \
    --track formal \
    --dataset-dir artifacts/formal/data_formal_v22 \
    --output-dir artifacts/formal/run_formal_v22 \
    --stop-after all
  ```
- **交还给 AI 审阅的文件**：
  - `artifacts/formal/run_formal_v22/summary_tables.md`（直接可用的 8 大 Report/Poster 表格 + 硬件披露头 + 全链路案例）
  - `artifacts/formal/run_formal_v22/summary_bundle.json`
  - `artifacts/formal/run_formal_v22/run_manifest.json`
  - `artifacts/formal/run_formal_v22/cost_ledger.jsonl`
- **AI 最终审计项**：
  1. 顶部 **Hardware & Device Disclosure** 与 `gpu_4060ti_formal` 账本桶 100% 准确完整；
  2. Table 5 全部 `K=1 → K=2` 转移恒等式均为 `PASS`，全部 `E / E+` 改坏数严格为 `0`；
  3. Table 7 `CostLedger` 全部 `S / S+` 条件线上执行器调用严格为 `0`，且 `Standalone Calls > Actual Calls`（证明共享 `InitialGenCache` 生效）；
  4. Table 6 明确区分 `test_ood` 受控双错（`Verify 35 / Repair 70`）与留出环境端到端对照（`Gen 60`），三轴精确 `n/N` 无缺项；
  5. Section 8 含 `>= 2` 条 `sample_id` 级全链路可追溯案例；
  6. 基于正式结果产出 Report（含 23 分计算效率叙事）、Poster（含 Theory 10 分转移恒等式与案例）与 Code Interview 答辩要点。

---

### Stage 6（可选 · 按 Stage 5 结果决定）：Tier-2 预算门控高分扩展

仅在 Stage 5 全部闭合后，按收益决定是否单列附表（绝不混入 200 条主表）：

1. **Tier-2 #1：次模型 `Flan-T5-small` (77M) `M3` 效率迁移验证（强烈推荐，约 4 分钟）**
   - 若冻结主模型为 248M `Flan-T5-base`，单独在 `artifacts/formal/tier2_small_m3/` 用官方正式数据训练 77M `Flan-T5-small M3`（`lr=1e-3, BS=4, GA=1, epochs=3.0`）并在 `dev/test_id/test_ood` 评测。若同样复现练习轨中 **77M M3（1 份权重）全面反超 248M M0（3 份权重）** 的现象，将成为 Report 23 分计算效率的压轴亮点。
2. **Tier-2 #2：主模型 `M3` 额外 2 个随机种子稳健性附表（可选，约 15 分钟）**
   - 分别用 `--seed 405107` 与 `--seed 405108` 输出至独立目录 `artifacts/formal/tier2_seed405107/` 与 `artifacts/formal/tier2_seed405108/`，报告 3 种子均值±标准差。

---

## 4. 新对话开场交接提示词（可直接复制发给新对话）

> 你好，请先阅读 `AGENTS.md` 和 `FORMAL_TRACK_HANDOFF.md`。我们现在已经获得老师书面批准，直接使用本地 WSL2 的 `RTX 4060 Ti 8GB` 跑正式轨（无需硬件折算，如实披露设备信息即可），Stage 0 代码改造与 46 项单测已经全部封板通过，`artifacts/formal/` 目前完全干净。  
> 请按照 `FORMAL_TRACK_HANDOFF.md` 的分阶段门控流程，从 **Stage 1** 开始指导我一步一步推进：每次只给我当前 Stage 的命令，我运行完把落盘结果交还给你做零盲区审阅，你评判通过后再放行下一 Stage。现在先向我确认当前仓库状态并下达 Stage 1 指令。
