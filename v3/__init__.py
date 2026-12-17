# 这是 v3 包的入口，集中声明其他代码可以从这个包里导入哪些模块。

"""AIAA 4051 NLP Project 6 — V3 Clean-Slate Decoupled Grounded GVR package."""

# 这里列出 v3 对外提供的七个模块。想看一条路线从生成到评分的全过程，可以从 run_v3.py 的 cmd_eval_split 读起。
__all__ = ["grid", "data", "prompts", "model", "cpat", "engine", "eval"]
