import json
import os
import re
from pathlib import Path
import httpx

from src.schema import DecompositionResponse, ErrorDetail
from src.validator import check_input_safety, parse_and_validate_output

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_prompt(prompt_version: str = "v1.0") -> str:
    """Load a versioned prompt template from prompts/<version>.txt."""
    prompt_path = PROJECT_ROOT / "prompts" / f"{prompt_version}.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt version '{prompt_version}' not found at {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def build_prompt(template: str, feature_brief: str) -> str:
    """Inject untrusted user data strictly inside the <feature_brief> tag."""
    return template.replace("{feature_brief}", feature_brief.strip())


def _split_clauses(text: str) -> list[str]:
    """Split a valid brief into grounded phrases without inventing new scope."""
    raw_parts = re.split(r"[.;\n]+|\band\b|,", text, flags=re.IGNORECASE)
    clauses = []
    for part in raw_parts:
        clean = " ".join(part.strip().split())
        if len(clean.split()) >= 3:
            clauses.append(clean)
    return clauses


def _mock_model_call(feature_brief: str, prompt_version: str) -> str:
    """Deterministic local simulator for offline testing without an external LLM."""
    words = feature_brief.strip().split()

    # Very short or underspecified brief -> expose uncertainty explicitly
    if len(words) < 6:
        payload = {
            "status": "incomplete",
            "prompt_version": prompt_version,
            "feature_summary": feature_brief.strip(),
            "tasks": [],
            "uncertainties": [
                "Target user roles and permissions are not specified.",
                "Required inputs, data sources, and expected outputs are missing.",
                "Acceptance criteria and technical constraints are not defined.",
            ],
            "error": None,
        }
        return json.dumps(payload)

    clauses = _split_clauses(feature_brief)
    if len(clauses) < 2:
        payload = {
            "status": "incomplete",
            "prompt_version": prompt_version,
            "feature_summary": feature_brief.strip(),
            "tasks": [],
            "uncertainties": [
                "Feature brief has only a single high-level statement; sub-requirements are missing."
            ],
            "error": None,
        }
        return json.dumps(payload)

    tasks = []
    for idx, clause in enumerate(clauses, start=1):
        task_id = f"T{idx}"
        short_title = clause[:60].rstrip(" ,.")
        if len(clause) > 60:
            short_title = short_title.rsplit(" ", 1)[0] + "..."
        tasks.append(
            {
                "id": task_id,
                "title": f"Implement: {short_title}",
                "description": f"Build and verify the requirement: {clause}.",
                "depends_on": [f"T{idx - 1}"] if idx > 1 else [],
                "source_evidence": clause,
            }
        )

    payload = {
        "status": "ok",
        "prompt_version": prompt_version,
        "feature_summary": clauses[0],
        "tasks": tasks,
        "uncertainties": [
            "Non-functional details (rate limits, error messages, UI layout) are not specified in the brief."
        ],
        "error": None,
    }
    return json.dumps(payload)


def _ollama_call(prompt_text: str) -> str:
    """Call a local Ollama server if configured."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt_text}],
                "stream": False,
                "options": {"temperature": 0.1},
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def _openai_compatible_call(prompt_text: str) -> str:
    """Call an OpenAI-compatible free API (e.g., Groq, OpenRouter) via env vars."""
    api_key = os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    model = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
    if not api_key:
        raise RuntimeError("LLM_API_KEY environment variable is not set.")

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt_text}],
                "temperature": 0.1,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def decompose_feature(
    feature_brief: str,
    prompt_version: str = "v1.0",
    backend: str = "mock",
) -> DecompositionResponse:
    """Run full pipeline: input guards -> model/mock -> output validation + fallback."""
    # 1. Pre-flight input validation and prompt-injection check
    blocked = check_input_safety(feature_brief, prompt_version)
    if blocked is not None:
        return blocked

    # 2. Load versioned prompt & separate source data from instructions
    template = load_prompt(prompt_version)
    full_prompt = build_prompt(template, feature_brief)

    # 3. Call chosen backend with explicit failure handling
    try:
        if backend == "mock":
            raw_output = _mock_model_call(feature_brief, prompt_version)
        elif backend == "ollama":
            raw_output = _ollama_call(full_prompt)
        elif backend == "api":
            raw_output = _openai_compatible_call(full_prompt)
        else:
            return DecompositionResponse(
                status="error",
                prompt_version=prompt_version,
                error=ErrorDetail(
                    code="INVALID_BACKEND",
                    message=f"Unsupported backend: {backend}",
                ),
            )
    except Exception as exc:
        return DecompositionResponse(
            status="error",
            prompt_version=prompt_version,
            error=ErrorDetail(
                code="MODEL_CALL_FAILED",
                message=f"Model call failed: {exc}",
            ),
        )

    # 4. Validate output JSON against Pydantic contract & cycle check (with fallback)
    try:
        return parse_and_validate_output(raw_output, prompt_version)
    except Exception as exc:
        return DecompositionResponse(
            status="error",
            prompt_version=prompt_version,
            uncertainties=["Model returned output that violated the JSON contract."],
            error=ErrorDetail(
                code="MODEL_OUTPUT_INVALID",
                message=f"Output validation failed: {exc}",
            ),
        )