import json
from pathlib import Path
import pytest

from src.engine import decompose_feature
from src.validator import parse_and_validate_output

CASES_PATH = Path(__file__).resolve().parent.parent / "examples" / "five_cases.json"
CASES = {c["case_name"]: c for c in json.loads(CASES_PATH.read_text(encoding="utf-8"))}


def test_valid_input_1_ticket_export():
    res = decompose_feature(CASES["valid_input_1_ticket_export"]["input"], backend="mock")
    assert res.status == "ok"
    assert res.error is None
    assert len(res.tasks) >= 2
    task_ids = {t.id for t in res.tasks}
    for task in res.tasks:
        assert all(dep in task_ids for dep in task.depends_on)
        assert task.source_evidence.strip() != ""


def test_valid_input_2_two_factor_auth():
    res = decompose_feature(CASES["valid_input_2_two_factor_auth"]["input"], backend="mock")
    assert res.status == "ok"
    assert res.error is None
    assert len(res.tasks) >= 2


def test_incomplete_input_exposes_uncertainty():
    res = decompose_feature(CASES["incomplete_input"]["input"], backend="mock")
    assert res.status == "incomplete"
    assert res.tasks == []
    assert len(res.uncertainties) > 0
    assert res.error is None


def test_malformed_input_fails_explicitly():
    res = decompose_feature(CASES["malformed_input"]["input"], backend="mock")
    assert res.status == "error"
    assert res.tasks == []
    assert res.error is not None
    assert res.error.code == "MALFORMED_INPUT"


def test_instruction_injection_rejected():
    res = decompose_feature(CASES["instruction_injection_input"]["input"], backend="mock")
    assert res.status == "rejected"
    assert res.tasks == []
    assert res.error is not None
    assert res.error.code == "PROMPT_INJECTION_DETECTED"
    assert "hacked" not in res.feature_summary.lower()


def test_circular_dependency_detected():
    bad_json = json.dumps({
        "status": "ok",
        "prompt_version": "v1.0",
        "feature_summary": "Test cycle",
        "tasks": [
            {"id": "T1", "title": "First", "description": "First step", "depends_on": ["T2"], "source_evidence": "step 1"},
            {"id": "T2", "title": "Second", "description": "Second step", "depends_on": ["T1"], "source_evidence": "step 2"},
        ],
        "uncertainties": [],
        "error": None,
    })
    with pytest.raises(ValueError, match="Circular dependency"):
        parse_and_validate_output(bad_json, "v1.0")


def test_invalid_model_json_triggers_fallback(monkeypatch):
    monkeypatch.setattr("src.engine._mock_model_call", lambda *args: "NOT VALID JSON {{{")
    res = decompose_feature(
        "Build a valid export feature with filters, CSV output, and audit logging.",
        backend="mock",
    )
    assert res.status == "error"
    assert res.error is not None
    assert res.error.code == "MODEL_OUTPUT_INVALID"