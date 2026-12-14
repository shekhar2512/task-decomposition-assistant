# Task Decomposition Assistant (Assessment GAI-035)

A standalone Generative AI prototype that splits a software feature brief into small, actionable engineering tasks with explicit dependencies, strict output validation, and prompt-injection safeguards.

## Project Structure

- `app.py` — Streamlit web interface with backend and prompt-version selectors
- `src/schema.py` — Pydantic output contract (`DecompositionResponse`, `TaskItem`, `ErrorDetail`)
- `src/validator.py` — Input safety guards (malformed & prompt-injection detection) and DAG cycle checks
- `src/engine.py` — Versioned prompt loader, data/instruction separation, and model backends (`mock`, `ollama`, `api`)
- `prompts/v1.0.txt`, `prompts/v1.1.txt` — Versioned system prompt templates
- `examples/five_cases.json` — Five acceptance test inputs and expected behaviors
- `tests/test_acceptance.py` — Automated `pytest` suite (5 acceptance cases + 2 safety checks)

## Setup & Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run automated tests:
```bash
pytest -v
```

Launch the Streamlit UI:
```bash
streamlit run app.py
```

## Optional Live Model Configuration

- **Offline Mock (default):** Runs deterministically with zero API keys (`backend="mock"`).
- **Local Ollama:** Start Ollama locally and select `ollama` in the UI (defaults to `llama3.2`, configurable via `OLLAMA_MODEL` / `OLLAMA_BASE_URL`).
- **OpenAI-Compatible API:** Set `LLM_API_KEY` (and optionally `LLM_BASE_URL`, `LLM_MODEL`) and select `api` in the UI.