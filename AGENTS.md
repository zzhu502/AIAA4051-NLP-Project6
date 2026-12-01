# AGENTS.md — AIAA 4051 NLP Project 6 工作区操作守则

> 本文档供接入远端 WSL2 / 本地 Mac 的所有新对话自动加载。在动手写代码或跑实验前，请先遵守下述已核验基建事实、协议红线与协作同步铁律。

---

## 1. 项目必读文档（优先级从高到低）

1. **`FORMAL_TRACK_HANDOFF.md`**（**当前主战场 · RTX 4060 Ti 正式轨分阶段推进手册与交接总纲**）：记录 2026-12-01 教师书面批准自有 GPU 决议、Stage 1→6 精确 CLI 命令、Option A 可续训 Pilot 衔接、分阶段人工审批闸门（`--stop-after phase_a / phase_b / all`）与每步验收核查清单。
2. **`DESIGN_v2.md`**（**v2.2 · Locked，权威技术与实验定稿**）：涵盖两轨独立核算、v2.2 数据与执行契约、`ST-CoT` 双格式与 5 项在线自洽门控、15%（210/1,400）确定性坐标置空主消融、三基线 + 2×2 探针 + Tier-1 必做 4 项及 Phase 1/2 架构。
3. **`PHASE2_PRACTICE_SUMMARY.md`**（**Phase 2 练习轨收口与正式脚本接口总账**）：汇总 4060 Ti 练习轨全部实测（Tokenizer 0 `<unk>`/P95、三基线 Pilot、统一新口径三模型 2×2 矩阵与 77M M3 反超 248M M0、`formal_rehearsal_v22` 端到端预演、P-A/P-B/P-C/15% 坐标置空/编号消融/Zero-shot 与全链路案例）、8 项关键排雷经验、4060 Ti 全流程耗时上界（`32.1 min / 0.54 GPU-h`）及正式轨脚本 CLI/环境变量契约。
4. **`DECISION_REVIEW_HANDOFF.md`** 与 **`DECISION_REVIEW_FEEDBACK.md`**（原始 v2.0 决策背景、审校修订意见与外部单例 tokenizer 测量记录，作历史参考）。
5. **官方原始 PDF**：
   - `项目要求/Project6_Grid_Path_Planning.pdf`（主依据）
   - `项目要求/AIAA4051_Project_Evaluation.pdf`（评分细则：Poster 10%、Report 13% 含 23 分计算效率、个人 Code Interview 12%）
   - `数据与接口约定/P6_数据与接口约定_v1.3_补充稿.pdf`（仅作历史参考契约，已剥离多人协作与 `diag` 包袱）

---

## 2. 已核验的远端 WSL2 基建与环境事实

- **SSH Host 别名**：`node-nlp-wsl`（`100.98.208.126:2222`，WSL2 Ubuntu-22.04，用户 `zzhu`）
- **远端项目目录**：`/home/zzhu/projects/NLP_Project6`
- **远端独立虚拟环境**：`/home/zzhu/.venvs/nlp_project6/bin/python`（Python `3.11.18`）
- **算力与核心库版本（已实测核验）**：
  - GPU：`NVIDIA GeForce RTX 4060 Ti 8GB`（Compute Capability `8.9`，原生支持 `bf16`）
  - 核心库：`torch 2.15.0+cu132`、`transformers 5.24.1`、`accelerate 1.16.0`、`peft 0.22.0`、`datasets 5.2.0`、`pytest 9.2.0`
- **注意 `transformers 5.x` API 差异**：编写 `src/p6_models/hf_runner.py`、`constrained.py`、`trainer.py` 时，务必结合当前环境真实安装的 `transformers 5.24.1` API（以及 8GB 显存 `bf16` + gradient checkpointing/batch 实测）边写边验，不要套用过时的 `transformers 4.x` 废弃参数。

---

## 3. 双端 Git 中转仓与同步铁律

- **Mac 推送地址**：`ssh://node-nlp-wsl/home/zzhu/git-repos/NLP_Project6.git`
- **WSL2 拉取/推送地址**：`/home/zzhu/git-repos/NLP_Project6.git`
- **同步铁律**：
  - **任何时刻只允许单边修改**，通过 `git push` / `git pull` 流转；
  - **严禁双边盲改并用 `rsync` 互相覆盖**；
  - `artifacts/`、`checkpoints/`、`logs/`、`.cache/` 已列入 `.gitignore`，不入 Git（练习轨合成数据 4 秒即可在 WSL2 原地确定性重建并审计）。

---

## 4. 隔离红线与运维自愈

- **隔离红线**：
  - **严禁触碰旧 CV 项目（`cv-home` 端口 22）的任何目录、进程、配置或仓库**；
  - **严禁修改或复用 `~/.venvs/` 下的其他虚拟环境**，本项目仅使用 `/home/zzhu/.venvs/nlp_project6/`；
  - **两轨严格隔离（同机 `RTX 4060 Ti 8GB`）**：2026-12-01 课程教师已书面批准直接使用自有 GPU（如实报告设备信息，无需严格硬件折算）。练习轨（`artifacts/practice/`，`gpu_4060ti_practice`）数据、训练权重、优化器状态、预测缓存与分数全部留在本地练习轨，**严禁带入或复用到正式轨（`artifacts/formal/`，`gpu_4060ti_formal`）**。
- **SSH 端口转发运维自愈**：
  - 若台式机重启或手动执行 `wsl --shutdown` 导致 `node-nlp-wsl:2222` 端口转发失效，在 **Mac** 执行以下命令即可恢复：
    ```bash
    ssh cv-home "powershell -NoProfile -ExecutionPolicy Bypass -Command \"Start-ScheduledTask -TaskName NLP_Project6_WSL_SSH_Bridge\""
    ```

---

## 5. 当前项目进度与核心验证入口

> **当前状态**：Phase 1 纯 CPU 契约层、Phase 2 本地 4060 Ti 练习轨与 **Stage 0 正式轨收口改造（`gpu_4060ti_formal` 账本桶 + 硬件档案自动披露 + Option A 可续训 Pilot + `--stop-after phase_a/phase_b/all` 人工审阅闸门）已全部完成**（详见 `FORMAL_TRACK_HANDOFF.md` 与 `PHASE2_PRACTICE_SUMMARY.md`），全套回归测试为 **`46 passed, 0 skipped`**，`artifacts/formal/` 处于完全干净待启动状态。

1. **全套契约、Layer 2 与 GPU 集成回归单测**：
   ```bash
   cd /home/zzhu/projects/NLP_Project6
   PPNL_EXECUTOR_PATH=.cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py \
     /home/zzhu/.venvs/nlp_project6/bin/python -m pytest -v
   ```
2. **练习轨已完成产物（保留在本地 `artifacts/practice/`，不入 Git、严禁跨轨迁移）**：
   - 合成数据 `artifacts/practice/data_prac_v22`（4,000/200/200/200，与 817 官方环境 0 交集）；
   - 官方 Tokenizer 全量基准 `tokenizer_benchmark_v22.json`（0 `<unk>`）与三基线 Pilot 报告；
   - 统一新口径（`BS=4, GA=1, epochs=3.0, cot_style=indexed, numbered_actions=True`）三模型完整 2×2 矩阵（`Flan-T5-small` / `BART-base` / `Flan-T5-base`）与 `P-A`/`P-B`/`P-C`/Tier-1 #3 探针；
   - 正式脚本 100% 端到端预演 `artifacts/practice/formal_rehearsal_v22/`（`primary_selection.json`、`summary_bundle.json`、`summary_tables.md`、`cost_ledger.jsonl`）。
3. **正式轨待执行入口（完整分阶段推进手册与验收门控见 `FORMAL_TRACK_HANDOFF.md`）**：
   - `scripts/build_formal_data.py`：从本地 `.cache/ppnl_official`（固定 commit `5fd0376fc50ae9860bc986085165ebac5675fd44`）构建正式集并执行 Layer 2 真实 `executor-point-sg.py` SHA-256 + AST 逐条一致性门控；
   - `scripts/benchmark_tokenizers.py --splits train dev`：在 `test_id`/`test_ood` 封存期执行只读 `train/dev` tokenizer 复检；
   - `scripts/run_pilot.py --track formal`：执行 **Option A 可续训 40 步 Pilot**（保留完整 3.0 epochs LR 调度，保存完整 `optimizer.pt`/`scheduler.pt`/`rng_state.pth` 供正式训练无缝续训，0 浪费步数）；
   - `scripts/run_formal_track.py --track formal --pilot-resume-dir ... --stop-after {phase_a,phase_b,all}`：分阶段门控推进——`phase_a`（三基线冻结选型）→ `phase_b`（主模型 `M3` 训练、dev 诊断、编号消融与 Zero-shot dev）→ `all`（一次性开箱评测 `test_id`/`test_ood` 并导出含硬件披露头的 `summary_tables.md` & `summary_bundle.json`）。

---

## 6. 代码架构与不可违反的契约红线

- `src/p6_core/` **保持 100% 纯 Python 标准库零三方依赖**，禁止在其中引入 `torch`/`transformers`。
- `S / S+` 分支验证与自反馈提取必须保持在 `forbid_online_executor()` 守卫之内，确保 0 执行器泄漏。
- 所有端到端条件（`G / S / E / S+ / E+`）必须复用 `InitialGenCache` 共享同一初始生成路线，并在 `CostLedger` 同时核算真实支出与独立运行等效成本。
- 全部评分入口严禁使用 `zip()`，必须按 `sample_id` 连接冻结清单；缺失预测记 `inference_error` 留在分母；`E` 早停条件下 `K=1 -> K=2` 改坏数恒为 `0`。
