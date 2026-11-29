# AGENTS.md — AIAA 4051 NLP Project 6 工作区操作守则

> 本文档供接入远端 WSL2 / 本地 Mac 的所有新对话自动加载。在动手写代码或跑实验前，请先遵守下述已核验基建事实、协议红线与协作同步铁律。

---

## 1. 项目必读文档（优先级从高到低）

1. **`DESIGN_v2.md`**（**v2.2 · Locked，当前唯一权威技术与实验定稿**）：涵盖两轨独立核算、v2.2 数据与执行契约、`ST-CoT` 双格式与 5 项在线自洽门控、15%（210/1,400）确定性坐标置空主消融、三基线 + 2×2 探针 + Tier-1 必做 4 项及 Phase 1/2 架构。
2. **`DECISION_REVIEW_HANDOFF.md`**（原始 v2.0 决策背景与 5 项裁决/9 项扩展源起）与 **`DECISION_REVIEW_FEEDBACK.md`**（独立审校修订意见与外部单例 tokenizer 测量记录）。
3. **官方原始 PDF**：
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
  - **两轨严格隔离**：4060 Ti 练习轨数据、训练权重、优化器状态、预测缓存与分数全部留在本地练习轨（`artifacts/practice/`），严禁带入未来的 4090 正式轨（`artifacts/formal/`）。
- **SSH 端口转发运维自愈**：
  - 若台式机重启或手动执行 `wsl --shutdown` 导致 `node-nlp-wsl:2222` 端口转发失效，在 **Mac** 执行以下命令即可恢复：
    ```bash
    ssh cv-home "powershell -NoProfile -ExecutionPolicy Bypass -Command \"Start-ScheduledTask -TaskName NLP_Project6_WSL_SSH_Bridge\""
    ```

---

## 5. 合流后 WSL2 第一批验证与 Phase 2 启动顺序

1. **回归纯 CPU 契约与流程单测（应秒级全通）**：
   ```bash
   cd /home/zzhu/projects/NLP_Project6
   /home/zzhu/.venvs/nlp_project6/bin/python -m pytest -v
   ```
2. **原地生成并独立审计练习轨合成数据（约 4 秒，4,000/200/200/200）**：
   ```bash
   /home/zzhu/.venvs/nlp_project6/bin/python scripts/build_practice_data.py \
     --output-dir artifacts/practice/data_prac_v22
   ```
   *(若已拉取官方 PPNL 仓库，先提取 817 个官方 `env_hash` 写入纯哈希排重文件，再传入 `--forbidden-hashes-file` 断言 0 交集；同时可设 `PPNL_EXECUTOR_PATH` 激活 Layer 2 真实 `executor-point-sg.py` SHA-256 + AST 一致性回归。)*
3. **按 `DESIGN_v2.md` 推进 Phase 2 GPU 实现**：
   - 基于 `src/p6_models/pipeline.py` 的抽象 `ModelRunner` 接口实现 `hf_runner.py`、`constrained.py` 与 `trainer.py`（支持 `per_task` 与 `multitask`，`bf16` 适配 8GB 显存）；
   - 在官方 `Flan-T5-small`、`Flan-T5-base`、`BART-base` tokenizer 上复测 `stcot-indexed` vs `stcot-compact` 的全量 P95 长度与 0 `<unk>` 编码解码；
   - 在合成练习轨执行 30–50 步 Pilot 吞吐/显存实测与 2×2 探针矩阵（`M0–M3`，锁定 `K=1` 主对比 + `K=1→2` 迭代 + 15% 坐标置空消融 + `P-A`/`P-C` 子探针）。

---

## 6. 代码架构与不可违反的契约红线

- `src/p6_core/` **保持 100% 纯 Python 标准库零三方依赖**，禁止在其中引入 `torch`/`transformers`。
- `S / S+` 分支验证与自反馈提取必须保持在 `forbid_online_executor()` 守卫之内，确保 0 执行器泄漏。
- 所有端到端条件（`G / S / E / S+ / E+`）必须复用 `InitialGenCache` 共享同一初始生成路线，并在 `CostLedger` 同时核算真实支出与独立运行等效成本。
- 全部评分入口严禁使用 `zip()`，必须按 `sample_id` 连接冻结清单；缺失预测记 `inference_error` 留在分母；`E` 早停条件下 `K=1 -> K=2` 改坏数恒为 `0`。
