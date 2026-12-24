from dataclasses import dataclass

from transformers import AutoModelForCausalLM, AutoModelForImageTextToText


@dataclass(frozen=True, kw_only=True)
class Architecture:
    auto_class: type[AutoModelForCausalLM | AutoModelForImageTextToText]
    reasoning_parser: str
    tool_parser: str
    assistant_start: str
    assistant_end: str


QWEN = Architecture(
    auto_class=AutoModelForCausalLM,
    reasoning_parser="qwen3",
    tool_parser="qwen3_coder",
    assistant_start="<|im_start|>assistant\n",
    assistant_end="<|im_end|>",
)
MUSE_GLIMMER = Architecture(
    auto_class=AutoModelForImageTextToText,
    reasoning_parser="muse_glimmer",
    tool_parser="muse_glimmer",
    assistant_start="<|start|>assistant",
    assistant_end="<|eot|>",
)
ARCHITECTURES = {"qwen3_5": QWEN, "qwen3_5_moe": QWEN, "muse_glimmer": MUSE_GLIMMER}
