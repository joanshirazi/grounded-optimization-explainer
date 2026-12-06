"""Local-only research UI. Reading a run never performs an API call."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import yaml
from grounded_explainer import __version__
from grounded_explainer.pipeline import DEFAULT_RUNS_ROOT, run_pipeline, verify_run
from grounded_explainer.conversation import ask_conversation, lineage
from grounded_explainer.ui_service import PROJECT, store_upload, execute_once, analysis_label, session_tips
from grounded_explainer.views import prepare_analysis_view
from grounded_explainer.llm_runtime import load_config, BudgetLedger


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    st.set_page_config(page_title="Grounded LP/MILP Explainer", page_icon="🔎", layout="wide")
    st.title("Grounded optimization explanations")
    st.caption("LP and MILP · HiGHS mathematical evidence · Sol explanations · Luna dialogue")
    st.info("Verified fact cards and LLM paraphrases are separate. Passing registered prose checks is not a universal semantic guarantee.")
    st.session_state.setdefault("submission_token", uuid.uuid4().hex)
    st.session_state.setdefault("turn_token", uuid.uuid4().hex)
    st.session_state.setdefault("turns", [])
    inputs, analysis, evidence, dialogue = st.tabs(["Inputs", "Analysis", "Evidence", "Dialogue"])
    with inputs:
        mode = st.selectbox("Execution mode", ["ai", "deterministic"], index=1,
                            format_func=lambda value: "Manual · deterministic" if value == "deterministic" else "AI-assisted")
        config = load_config()
        # A local ledger read only; never query the API balance or expose the credential.
        budget = BudgetLedger(config).summary()
        st.caption(f"Local application allowance remaining: USD {budget['remaining_usd']:.3f} of USD 5. Includes prior attempts and unknown reservations; not the API account balance.")
        demo_suite = PROJECT / "code/examples/demos.yaml"
        if not demo_suite.is_file():
            demo_suite = PROJECT / "benchmarks/study_v3_1/suite.yaml"
        demos = {}
        if demo_suite.is_file():
            suite = yaml.safe_load(demo_suite.read_text(encoding="utf-8"))
            demos = {case["id"]: case for case in suite["instances"] if case.get("demo")}
        with st.form("new_analysis"):
            example = st.selectbox("Curated example (or upload your model)", ["Upload", *demos])
            uploaded = st.file_uploader("LP or MPS model", type=["lp", "mps"], max_upload_size=10)
            optional = {key: st.file_uploader(label, type=types, key=key, max_upload_size=10)
                        for key, label, types in [("metadata", "Metadata", ["yaml", "yml"]),
                                                  ("validation", "Validation", ["yaml", "yml"]),
                                                  ("questions", "Structured questions", ["yaml", "yml"]),
                                                  ("external_results", "External results", ["json"])]}
            submitted = st.form_submit_button("Run new analysis")
        if submitted:
            try:
                if uploaded:
                    paths = {"model_path": store_upload(uploaded.getvalue(), uploaded.name)}
                    paths.update({f"{key}_path": store_upload(value.getvalue(), value.name)
                                  for key, value in optional.items() if value})
                elif example in demos:
                    case = demos[example]
                    paths = {f"{key}_path": demo_suite.parent / case[key]
                             for key in ("model", "metadata", "questions", "validation", "external_results") if case.get(key)}
                else:
                    raise ValueError("Select a curated model or upload an LP/MPS file.")
                with st.spinner("Solving, auditing and generating explanations…"):
                    result = execute_once(st.session_state.submission_token,
                                          lambda: run_pipeline(**paths, mode=mode, build_retrieval_index=True))
                st.session_state.active_run = str(result)
                st.session_state.turns = []
                st.success(f"New immutable run: {result.name}")
            except Exception as exc:
                st.error(str(exc))
            finally:
                st.session_state.submission_token = uuid.uuid4().hex
        available = sorted([p.name for p in DEFAULT_RUNS_ROOT.iterdir()
                            if (p / "manifest.json").is_file() and (p / "report.md").is_file()], reverse=True) if DEFAULT_RUNS_ROOT.is_dir() else []
        selection = st.selectbox("Open a recorded analysis (no API call)", ["Select", *available],
                                 format_func=lambda name: name if name == 'Select' else analysis_label(DEFAULT_RUNS_ROOT / name))
        if st.button("Open selected run") and selection != "Select":
            st.session_state.active_run = str(DEFAULT_RUNS_ROOT / selection)
            st.session_state.turns = []
    active = st.session_state.get("active_run")
    if not active:
        with analysis:
            st.write("Select a model in Inputs, or open an existing analysis.")
        return
    directory = Path(active)
    try:
        verify_run(directory)
    except Exception as exc:
        st.error(f"Run integrity check failed: {exc}")
        return
    claims = read(directory / "claim_assessments.json")
    with analysis:
        st.caption(analysis_label(directory))
        if read(directory / 'manifest.json')['tool_version'] != __version__:
            st.info('Historical run: its saved report and evidence are unchanged. Prepare a current explanation view locally to add component documentation and current chat coverage.')
            if st.button('Prepare current explanation view (local; no API call or re-solve)'):
                try:
                    with st.spinner('Checking historical evidence and building a new local explanation view…'):
                        prepared = prepare_analysis_view(directory)
                    st.session_state.active_run = str(prepared)
                    st.session_state.turns = []
                    st.rerun()
                except Exception as exc:
                    st.error(f'Preparation unavailable: {exc}. Use Inputs to request an explicit new analysis.')
        report = (directory / 'report.md').read_text(encoding='utf-8')
        st.markdown(report.split('## Evidence and assessment details')[0])
        st.caption('Full assessment details and glossary are in the Markdown download; inspect any claim in Evidence.')
        st.download_button("Download report", (directory / "report.md").read_bytes(), file_name=f"{directory.name}_report.md")
    with evidence:
        st.subheader("Assessments and actual verification checks")
        selected_claim = st.selectbox("Claim", [c["claim_id"] for c in claims])
        c = next(c for c in claims if c["claim_id"] == selected_claim)
        st.write(f"Status: {c['status']}")
        st.write(c['explanation'])
        st.write('Verification rule:', c['verification_rule_id'] + '@' + c['verification_rule_version'])
        st.write('Actual comparisons:', c['actual_checks'])
        st.write('Absolute / relative tolerance:', c['absolute_tolerance'], c['relative_tolerance'])
        st.write('Evidence references:', c['evidence_references'])
        st.write('Assumptions:', c['assumptions'])
        st.write('Limitations:', c['limitations'])
        with st.expander('Complete machine-readable assessment'):
            st.json(c)
        st.download_button("Download evidence JSON", (directory / "evidence.json").read_bytes(), file_name="evidence.json")
        st.caption("Solver-reported infeasibility is numerical evidence, not an exact Farkas certificate.")
    with dialogue:
        st.caption("Relative changes use the audited root baseline. Ambiguous references require clarification.")
        tips = session_tips(directory.name, DEFAULT_RUNS_ROOT)
        selected_session = st.selectbox('Recorded conversation', ['New conversation', *tips])
        if st.button('Start new conversation'):
            st.session_state.turns = []
            st.session_state.turn_token = uuid.uuid4().hex
        if st.button('Resume selected conversation') and selected_session != 'New conversation':
            try:
                st.session_state.turns = [str(p) for p in reversed(lineage(DEFAULT_RUNS_ROOT, selected_session, directory.name))]
            except Exception as exc:
                st.error(f'Cannot resume conversation: {exc}')
        for turn in st.session_state.turns:
            saved = read(Path(turn) / "chat_answer.json")
            with st.chat_message("user"):
                context = read(Path(turn) / "session_context.json")
                st.write(context["original_question"])
            with st.chat_message("assistant"):
                reference = read(Path(turn) / 'parent_reference.json')
                selected_id = reference.get('selected_evidence_run_id', reference['parent_run_id'])
                if selected_id not in {Path(turn).name, reference['parent_run_id']}:
                    raise ValueError('Turn proof is outside its permitted parent/child evidence scope')
                proof_file = DEFAULT_RUNS_ROOT / selected_id / 'claim_assessments.json'
                proof_catalog = {c['claim_id']: c for c in read(proof_file)} if proof_file.is_file() else {}
                units = saved['explanation_units']
                if saved['routed_type'] in {'constraints', 'constraint_status', 'constraint_activity'} and units:
                    from grounded_explainer.reporting import constraint_cards
                    claim_ids = {identifier for unit in units for identifier in unit['claim_ids']}
                    cards = constraint_cards([claim for identifier, claim in proof_catalog.items() if identifier in claim_ids])
                    for card in cards:
                        if saved['routed_type'] == 'constraints':
                            with st.expander(card['name']):
                                st.write(card['summary'])
                        else:
                            st.write(card['name'])
                            st.write(card['summary'])
                    if not cards:
                        for unit in units:
                            st.markdown(unit['text'])
                else:
                    for unit in units:
                        st.markdown(unit['text'])
                    if saved['routed_type'] == 'why_not_value':
                        from grounded_explainer.reporting import counterfactual_details
                        scenario_ids = {identifier for unit in units for identifier in unit['claim_ids']}
                        for identifier in scenario_ids:
                            if identifier in proof_catalog:
                                for detail in counterfactual_details(proof_catalog[identifier]):
                                    st.write(detail)
                for limitation in saved['limitations']:
                    st.write(limitation)
                st.caption(f"Source: {saved.get('answer_source', 'historical')} · outcome: {saved.get('outcome', 'historical')} · repairs: {saved.get('repair_attempts', 0)}")
                st.caption(f"New typed analysis requested: {saved['counterfactual_triggered']} · turn {Path(turn).name}")
                if saved['counterfactual_triggered']:
                    st.caption("The analysis service includes domain checks; an invalid target need not invoke the solver.")
                with st.expander("Show evidence"):
                    st.write('Generation diagnostics:', saved.get('diagnostics', []))
                    st.json(read(Path(turn) / 'chat_route.json'))
                    for unit in saved['explanation_units']:
                        st.write(unit['text'])
                        st.write('Claim IDs:', unit['claim_ids'])
                        st.write('Evidence:', unit['evidence_references'])
                        st.write('Limitations:', unit['limitations'])
                        for identifier in unit['claim_ids']:
                            proof = proof_catalog.get(identifier)
                            if proof:
                                st.write('Assessment:', proof['status'], proof['explanation'])
                                st.write('Rule:', proof['verification_rule_id'] + '@' + proof['verification_rule_version'])
                                st.write('Actual comparisons:', proof['actual_checks'])
                                st.write('Absolute / relative tolerance:', proof['absolute_tolerance'], proof['relative_tolerance'])
                    st.json(saved)
        if question := st.chat_input("Ask about this model or a variable change", submit_mode="disable"):
            try:
                previous = Path(st.session_state.turns[-1]) if st.session_state.turns else None
                with st.spinner("Retrieving evidence; re-solving only when required…"):
                    turn = execute_once(st.session_state.turn_token, lambda: ask_conversation(directory, question,
                                             previous_turn=previous, mode=mode))
                st.session_state.turns.append(str(turn))
            except Exception as exc:
                st.error(str(exc))
            finally:
                st.session_state.turn_token = uuid.uuid4().hex
            st.rerun()


if __name__ == "__main__":
    main()
