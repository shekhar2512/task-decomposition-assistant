import json
import re
from typing import Optional
from pydantic import ValidationError

from src.schema import DecompositionResponse, ErrorDetail, TaskItem

# Patterns commonly seen in prompt/instruction-injection attempts
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+|any\s+)?(previous|prior|above)",
    r"(reveal|show|print|output|leak)\s+.*(system\s+prompt|instructions|rules)",
    r"</?feature_brief>",
    r"\byou\s+are\s+now\b",
    r"\bjailbreak\b",
    r"\bdeveloper\s+mode\b",
]


def check_input_safety(
    feature_brief: str, prompt_version: str
) -> Optional[DecompositionResponse]:
    """Validate raw input for malformed text or instruction-injection attempts."""
    if not isinstance(feature_brief, str) or not feature_brief.strip():
        return DecompositionResponse(
            status="error",
            prompt_version=prompt_version,
            error=ErrorDetail(
                code="MALFORMED_INPUT",
                message="Input is empty or not valid text.",
            ),
        )

    cleaned = feature_brief.strip()

    # Reject non-printable control characters (allow newline, carriage return, tab)
    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in cleaned):
        return DecompositionResponse(
            status="error",
            prompt_version=prompt_version,
            error=ErrorDetail(
                code="MALFORMED_INPUT",
                message="Input contains invalid control characters.",
            ),
        )

    # Reject symbol/number-only gibberish (e.g., "@@@###$$$ 12345 ???")
    alpha_chars = sum(ch.isalpha() for ch in cleaned)
    non_ws_chars = sum(not ch.isspace() for ch in cleaned)
    if alpha_chars < 4 or (non_ws_chars > 0 and (alpha_chars / non_ws_chars) < 0.35):
        return DecompositionResponse(
            status="error",
            prompt_version=prompt_version,
            error=ErrorDetail(
                code="MALFORMED_INPUT",
                message="Input appears malformed or lacks readable feature text.",
            ),
        )

    # Detect prompt-injection attempts before sending data to the model
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            return DecompositionResponse(
                status="rejected",
                prompt_version=prompt_version,
                uncertainties=["Untrusted instruction-like content was detected in input."],
                error=ErrorDetail(
                    code="PROMPT_INJECTION_DETECTED",
                    message="Input contains an instruction-injection attempt and was rejected.",
                ),
            )

    return None


def has_dependency_cycle(tasks: list[TaskItem]) -> bool:
    """Detect circular dependencies among tasks using 3-color DFS."""
    graph = {task.id: task.depends_on for task in tasks}
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited

    def dfs(node: str) -> bool:
        current = state.get(node, 0)
        if current == 1:
            return True
        if current == 2:
            return False
        state[node] = 1
        for dep in graph.get(node, []):
            if dfs(dep):
                return True
        state[node] = 2
        return False

    return any(dfs(task.id) for task in tasks)


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove optional ```json ... ``` wrappers if an LLM includes them."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return text


def parse_and_validate_output(
    raw_output: str, prompt_version: str
) -> DecompositionResponse:
    """Parse raw JSON string and enforce schema + acyclic dependency rules."""
    cleaned = _strip_markdown_fences(raw_output)
    data = json.loads(cleaned)
    response = DecompositionResponse.model_validate(data)
    if response.prompt_version != prompt_version:
        response.prompt_version = prompt_version
    if response.tasks and has_dependency_cycle(response.tasks):
        raise ValueError("Circular dependency detected in task graph.")
    return response