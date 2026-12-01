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
    GRID_ONLY_SPEC_VERSION,
    PromptBuilder,
    RenderedPrompt,
    VALID_GRID_REPRESENTATIONS,
    assert_public_input_only,
    parse_grid_only_text,
    precheck_token_length,
    render_grid_only_lines,
)

__all__ = [
    "CachedInitialGen",
    "DEFAULT_PROMPTS_DIR",
    "FORBIDDEN_MODEL_INPUT_KEYS",
    "GRID_ONLY_SPEC_VERSION",
    "InitialGenCache",
    "ModelRunner",
    "PipelineConfig",
    "PromptBuilder",
    "RenderedPrompt",
    "VALID_GRID_REPRESENTATIONS",
    "assert_public_input_only",
    "parse_grid_only_text",
    "precheck_token_length",
    "render_grid_only_lines",
    "run_controlled_repair_panel",
    "run_end_to_end_panel",
    "run_verify_panel",
]
