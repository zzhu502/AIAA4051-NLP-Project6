# AGENTS.md — AIAA 4051 NLP Project 6 工作区操作守则

> 本文档供接入远端 WSL2 / 本地 Mac 的新对话自动加载。本项目为独立单轨工程（分支 `rebuild-main`），在写代码或跑实验前，请先遵守下述已核验基建事实、隔离红线与执行契约。

---

## 1. 官方要求与核心配置

- **官方项目说明**：`项目要求/Project6_Grid_Path_Planning.pdf`（主依据）
- **官方评分细则**：`项目要求/AIAA4051_Project_Evaluation.pdf`（Poster 10%、Report 13% 含 23 分计算效率、个人 Code Interview 12%）
- **实验声明配置**：`configs/experiments.json`（模型超参网格、三基线 M0 及主模型多任务/加权/诊断消融配置）

---

## 2. 已核验的远端 WSL2 基建与环境

- **SSH Host 别名**：`node-nlp-wsl`（`100.98.208.126:2222`，WSL2 Ubuntu-22.04，用户 `zzhu`）
- **远端项目目录**：`/home/zzhu/projects/NLP_Project6`
- **唯一允许的 Python 虚拟环境**：`/home/zzhu/.venvs/nlp_project6/bin/python`（Python `3.11.18`）
- **硬件与核心库**：
  - GPU：`NVIDIA GeForce RTX 4060 Ti 8GB`（Compute Capability `8.9`，原生支持 `bf16`；课程教师已书面批准直接使用自有 GPU 并如实披露硬件信息）
  - 核心库：`torch 2.15.0+cu132`、`transformers 5.24.1`、`accelerate 1.16.0`、`datasets 5.2.0`、`pytest 9.2.0`
- **注意 `transformers 5.24.1` 特性**：
  - `Trainer` 在优化器跳步时仍会递增 `state.global_step`，因此回调与日志独立统计 `actual_optimizer_updates` 与 `skipped_updates`；
  - 自定义 `compute_loss` 需显式维护 `loss_is_scaled_for_ga`，保证梯度累积（GA）与整批梯度严格等价；
  - `facebook/bart-base` 默认携带 `no_repeat_ngram_size=3`，会阻断合法重复动作（如 `down down down down`），推理与 Pilot 解码中强制覆盖为 `no_repeat_ngram_size=0`。

---

## 3. 代码架构（精简独立单轨）

- `src/p6_core/`（**100% 纯 Python 标准库，零三方依赖，严禁引入 `torch`/`transformers`**）：
  - `executor.py`：核心数据结构、64 位十六进制 `env_hash`、严格 1-based 网格执行器、`forbid_online_executor()` 零泄漏守卫、BFS 与随机最短路、`RF_valid / RF_fail_reorder / RF_fail_detour` 分层、上游 `executor-point-sg.py` SHA-256 + AST 逐条一致性门控；
  - `data.py`：PPNL 官方 4 文件导入（固定 commit `5fd0376fc50ae9860bc986085165ebac5675fd44`）、`637/60/60/60` 环境隔离划分、4,000 条标准 `train` 母集切分 `train_sub`（557 环境，不补抽）与 `inner_val`（80 环境，200 条严格位于母集内）、纯 `train_sub` B3 长度分箱、`training_budget_manifest.json` 审计、`ALLOWED_SPLITS_BY_MODE` 读取白名单，以及 Step 5 排他锁后构建的 `test_dense`；
  - `parser.py`：计划解析、交错坐标计划解析、`ST-CoT` 5 项在线自洽门控、15% 分层坐标置空与三字段同步置空（`last_safe_position`、`attempted_position`、`delta_to_goal`）；
  - `scorer.py`：按 `sample_id` 对齐评分（严禁 `zip()`，缺失留分母）、未舍入主模型选型 `select_primary_model`、按 `env_hash` 分簇配对 bootstrap、`K=1 -> K=2` 转移恒等式（E 早停退化数恒为 `0`）；
  - `ledger.py`：独立单本算力账本 `artifacts/runs/cost_ledger.jsonl`（全流程从零记录，区分 `cpu` / `gpu_4060ti`、Actual 与 Standalone-Equivalent、独立 `pilot_decode` 阶段、显存 allocated / reserved 双口径）。
- `src/p6_models/`（4 个模块）：
  - `prompts.py`：公共输入白名单模板渲染、`prompt_hash` 与 token 长度预检；
  - `decoding.py`：SentencePiece / BPE 子词前缀树约束解码、语法解码 vs 严格 `cpat_infeasible` 边界、E 硬禁与 S+ 软惩罚；
  - `pipeline.py`：`HFModelRunner`、全臂共享 `InitialGenCache`（含失败初始生成）、E/S 严格隔离面板与确定性候选池排序；
  - `trainer.py`：统一 `<= 3.0 epochs` 训练器、0 额外样本单因素加权损失、零副作用第 40 次更新连续回调 Pilot（完整保存并恢复 Python/NumPy/Torch CPU+CUDA RNG 与 `model.train()`）。
- `scripts/`（4 个脚本）：
  - `build_data.py`：构建并审计 `artifacts/data/standard/` + Layer-2 上游执行器一致性核验；
  - `run.py`：统一驱动 `--mode inner_val / dev / test_once` 训练、评测、主模型选型与排他锁一次开箱测试；
  - `diagnose.py`：5 维纯 CPU 机理诊断（含 Row-First 启发式基线、`RF_fail` 细分、碰撞首错定位、失败 G 重复率与 `goal_not_reached` 距终点分布）；
  - `export_tables.py`：纯 CPU 读取冻结预测与账本导出 Markdown 与 JSON 总表及案例链。

---

## 4. 隔离红线与同步铁律

- **绝不提前接触封存测试集**：在 Step 5 原子创建 `artifacts/runs/sealed_test_opened.lock`（`O_CREAT|O_EXCL`）之前，严禁读取、解析、哈希或抽样 `.cache/ppnl_official/ppnl-spatial-temporal-reasoning/single_goal/1_goals_test_unseen_6x6more_obstacles_samples.json`（`test_dense`）。
- **绝不覆盖本地历史参考目录**：`artifacts/formal/` 与 `logs/` 留在磁盘作历史留痕，所有新产出严格写入 `artifacts/data/` 与 `artifacts/runs/`（`assert_safe_output_path` 强制拦截）。
- **绝不触碰外部项目与环境**：严禁触碰旧 CV 项目（`cv-home` 端口 22）及 `~/.venvs/` 下其他虚拟环境。
- **Git 同步铁律**：中转仓 `/home/zzhu/git-repos/NLP_Project6.git`（Mac 端 `ssh://node-nlp-wsl/home/zzhu/git-repos/NLP_Project6.git`），历史备份保留在远端 tag `legacy-backup`，当前主开发分支为 `rebuild-main`。任何时刻只允许单边修改，严禁 `rsync` 盲覆盖。

---

## 5. 核心验证与运行命令

1. **全套离线回归单测（零提前接触真实 dev/test/test_dense）**：
   ```bash
   cd /home/zzhu/projects/NLP_Project6
   PPNL_EXECUTOR_PATH=.cache/ppnl_official/ppnl-spatial-temporal-reasoning/evaluate/executor-point-sg.py \
     /home/zzhu/.venvs/nlp_project6/bin/python -m pytest -v
   ```
2. **构建并审计标准数据集（637/60/60/60 + 557 train_sub / 80 inner_val）**：
   ```bash
   /home/zzhu/.venvs/nlp_project6/bin/python scripts/build_data.py
   ```
3. **探索与超参搜索（严格限定 `train_sub → inner_val`，首次可挂第 40 次更新连续 Pilot）**：
   ```bash
   /home/zzhu/.venvs/nlp_project6/bin/python scripts/run.py \
     --exp m0_flan_t5_small --mode inner_val --pilot-at-update 40
   ```
4. **全量 `train` 拟合与正式 `dev` 一次选型（训练期 `eval_split=None` 零碰 `dev`）**：
   ```bash
   /home/zzhu/.venvs/nlp_project6/bin/python scripts/run.py --exp m0_flan_t5_small --mode dev
   /home/zzhu/.venvs/nlp_project6/bin/python scripts/run.py --select-primary \
     --dev-run-dirs artifacts/runs/dev/m0_flan_t5_small artifacts/runs/dev/m0_bart_base artifacts/runs/dev/m0_flan_t5_base
   ```
5. **Step 5 一次性开箱测试（需双确认 + `freeze_manifest.json` + 排他锁）**：
   ```bash
   /home/zzhu/.venvs/nlp_project6/bin/python scripts/run.py \
     --mode test_once --freeze-manifest artifacts/runs/freeze_manifest.json \
     --unlock-sealed-test --confirm-once
   ```
