import json
from pathlib import Path
import streamlit as st

from src.engine import decompose_feature

st.set_page_config(page_title="Task Decomposition Assistant", page_icon="🧩", layout="wide")

st.title("🧩 Task Decomposition Assistant")
st.caption("Assessment GAI-035 | Splits a feature brief into small tasks with dependencies")

# Discover available prompt versions automatically
prompt_dir = Path(__file__).parent / "prompts"
prompt_versions = sorted(p.stem for p in prompt_dir.glob("*.txt")) or ["v1.0"]

# Load sample test cases for quick demo buttons
cases_path = Path(__file__).parent / "examples" / "five_cases.json"
sample_cases = json.loads(cases_path.read_text(encoding="utf-8")) if cases_path.exists() else []

with st.sidebar:
    st.header("Settings")
    backend = st.selectbox("Model Backend", ["mock", "ollama", "api"], index=0)
    prompt_version = st.selectbox("Prompt Version", prompt_versions, index=len(prompt_versions) - 1)
    st.markdown("---")
    st.subheader("Quick Demo Inputs")
    for case in sample_cases:
        if st.button(case["case_name"], use_container_width=True):
            st.session_state["feature_input"] = case["input"]

feature_input = st.text_area(
    "Enter Feature Brief (Source Data)",
    key="feature_input",
    height=140,
    placeholder="Example: Build a CSV export feature for support tickets with date and status filters...",
)

if st.button("Decompose Feature", type="primary"):
    result = decompose_feature(
        feature_brief=feature_input,
        prompt_version=prompt_version,
        backend=backend,
    )

    # Status Banner
    if result.status == "ok":
        st.success(f"Status: {result.status.upper()} | Prompt: {result.prompt_version}")
    elif result.status == "incomplete":
        st.warning(f"Status: {result.status.upper()} | More information needed")
    else:
        st.error(f"Status: {result.status.upper()} | Explicit failure handled")

    # Explicit Error
    if result.error:
        st.error(f"**{result.error.code}**: {result.error.message}")

    # Tasks & Dependencies
    if result.tasks:
        st.subheader(f"Decomposed Tasks ({len(result.tasks)})")
        for task in result.tasks:
            deps = ", ".join(task.depends_on) if task.depends_on else "None"
            with st.container(border=True):
                st.markdown(f"**{task.id}: {task.title}**")
                st.write(task.description)
                st.caption(f"Depends on: `{deps}` | Evidence: *\"{task.source_evidence}\"*")

    # Uncertainties
    if result.uncertainties:
        st.subheader("Uncertainties / Missing Information")
        for item in result.uncertainties:
            st.warning(item)

    # Raw JSON Output Contract
    with st.expander("View Raw JSON Output (Contract)"):
        st.code(result.model_dump_json(indent=2), language="json")