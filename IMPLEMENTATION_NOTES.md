# Implementation Notes — Task Decomposition Assistant (GAI-035)

## 1. Approach & Architecture
The prototype converts a plain-text feature brief into a validated dependency graph of engineering tasks without inventing unsupported facts. Processing follows a four-stage pipeline:

1. **Input Guard (`src/validator.py`):** Rejects empty, control-character, or symbol-heavy gibberish inputs with `MALFORMED_INPUT`, and blocks prompt-injection attempts (such as instruction overrides or XML tag breakouts) with `PROMPT_INJECTION_DETECTED`.
2. **Instruction & Data Separation (`src/engine.py`, `prompts/`):** System instructions are stored in versioned files (`v1.0.txt`, `v1.1.txt`). User input is wrapped inside `<feature_brief>...</feature_brief>` delimiters and explicitly treated as untrusted data rather than instructions.
3. **Model Execution (`src/engine.py`):** Supports an offline deterministic `mock` backend for reproducible local evaluation alongside `ollama` and OpenAI-compatible `api` backends.
4. **Output Contract & Fallback (`src/schema.py`, `src/validator.py`):** Model output is parsed as JSON and validated against the Pydantic `DecompositionResponse` model, checking task IDs, grounded `source_evidence`, uncertainty exposure for `incomplete` inputs, and circular dependencies via 3-color DFS. Invalid outputs fall back cleanly to an explicit `MODEL_OUTPUT_INVALID` error.

## 2. Tools & Stack
- **Language:** Python 3
- **Schema & Validation:** Pydantic v2
- **UI:** Streamlit
- **HTTP Client:** `httpx`
- **Testing:** `pytest`
- **Version Control:** Git

## 3. Prompt Versioning (`v1.0` -> `v1.1`)
- **`v1.0.txt`:** Established source-data isolation tags, anti-hallucination rules (`source_evidence` + `uncertainties`), and JSON-only output format.
- **`v1.1.txt`:** Refined Rule 2 to require topological task ordering (dependencies only reference earlier task IDs) and verbatim `source_evidence` quotes.

## 4. Model Settings
- **Temperature:** `0.1` for low-variance, structured JSON generation in `ollama` and `api` modes.
- **Timeout:** `60.0` seconds per request.
- **Default Backend:** `mock` (offline deterministic clause-splitting simulator) so all five acceptance tests run reproducibly without external credentials.

## 5. Acceptance Verification
All 7 tests in `tests/test_acceptance.py` verify:
- Two valid feature briefs (`ok` status, grounded tasks, valid acyclic dependencies)
- One incomplete brief (`incomplete` status, `tasks=[]`, explicit missing-info questions in `uncertainties`)
- One malformed input (`error` status, `MALFORMED_INPUT`)
- One instruction-injection input (`rejected` status, `PROMPT_INJECTION_DETECTED`)
- Circular dependency rejection and malformed-JSON model fallback (`MODEL_OUTPUT_INVALID`)

## 6. Known Limitations
- Pre-flight regex guards catch common injection patterns but cannot guarantee protection against heavily obfuscated adversarial inputs without a dedicated classifier.
- The offline `mock` backend splits clauses syntactically rather than performing deep semantic reasoning; semantic decomposition improves when connected to Ollama or a live LLM API.
- Single-feature scope only; cross-team scheduling, effort estimation, and real project-tracker integrations are out of scope for this prototype.