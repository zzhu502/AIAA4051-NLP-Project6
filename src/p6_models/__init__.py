"""Pure-CPU model interface, whitelist prompt builder, and G-V-R pipeline layer (v2.2).

GPU/Transformers runners (`hf_runner.py`, `constrained.py`, `trainer.py`) are added
after merging into the WSL2 RTX 4060 Ti environment against real `transformers 5.x` APIs.
"""

from __future__ import annotations

from .pipeline import (
    CachedInitialGen,
    InitialGenCache,
    ModelRunner,
    PipelineConfig,
    run_controlled_repair_panel,
    run_end_to_end_panel,
    run_verify_panel,
)
from .prompt_builder import (
    DEFAULT_PROMPTS_DIR,
    FORBIDDEN_MODEL_INPUT_KEYS,
    PromptBuilder,
    RenderedPrompt,
    assert_public_input_only,
    precheck_token_length,
)

__all__ = [
    "CachedInitialGen",
    "DEFAULT_PROMPTS_DIR",
    "FORBIDDEN_MODEL_INPUT_KEYS",
    "InitialGenCache",
    "ModelRunner",
    "PipelineConfig",
    "PromptBuilder",
    "RenderedPrompt",
    "assert_public_input_only",
    "precheck_token_length",
    "run_controlled_repair_panel",
    "run_end_to_end_panel",
    "run_verify_panel",
]
