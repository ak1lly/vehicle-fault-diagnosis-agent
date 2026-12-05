"""Streamlit UI for the COMP3106 automotive fault diagnosis models.

Run: streamlit run app.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from diagnostic_service import (
    diagnose, domain_symptoms, parse_synthetic_json,
    predict_random_forest, questionnaire_groups, read_catalogue,
    train_random_forest,
)
from src.bayesian_network import AutomotiveBayes
from src import rule_based

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

st.set_page_config(
    page_title="AutoDiagnose | AI Fault Diagnosis",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown("""
<style>
    .block-container {max-width: 990px; padding-top: 1.3rem;}
    div[data-testid="stMetric"] {padding: 0.6rem 0;}
    .small-note {font-size: .89rem; color: #64748b;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_bayes():
    return AutomotiveBayes()


model = get_bayes()
domains = list(model.graph)

st.title("🚘 AutoDiagnose")
st.caption("COMP 3106 · Automotive Fault Diagnosis · Research prototype")

domain = st.segmented_control(
    "Select a vehicle system",
    options=domains,
    format_func=lambda d: d.title(),
    default="electrical",
    key="domain",
)
if domain is None:
    domain = "electrical"

trained = st.session_state.get("rf_trained", {})

tab_diagnose, tab_train, tab_catalogue, tab_about = st.tabs([
    "Diagnose", "Train Random Forest", "Fault catalogue", "About"
])


def display_name(key: str) -> str:
    label = rule_based.QUESTIONS.get(key, key.replace("_", " ").capitalize())
    return label.rstrip("?")


CHOICES = ("yes", "no", "unknown")


def checklist_key(domain: str, observation: str, choice: str) -> str:
    return f"answer_{domain}_{observation}_{choice}"


def initialize_answer(domain: str, observation: str) -> None:
    """An unanswered observation defaults to Unknown, not No."""
    for choice in CHOICES:
        key = checklist_key(domain, observation, choice)
        if key not in st.session_state:
            st.session_state[key] = choice == "unknown"


def change_answer(domain: str, observation: str, selected: str) -> None:
    """Make three Streamlit checkboxes behave as a mutually exclusive group."""
    selected_key = checklist_key(domain, observation, selected)
    if st.session_state[selected_key]:
        for choice in CHOICES:
            if choice != selected:
                st.session_state[checklist_key(domain, observation, choice)] = False
    elif not any(st.session_state.get(checklist_key(domain, observation, c), False)
                 for c in CHOICES):
        st.session_state[checklist_key(domain, observation, "unknown")] = True


def clear_checklist(current_domain: str, names: list[str]) -> None:
    for observation in names:
        for choice in CHOICES:
            st.session_state[checklist_key(current_domain, observation, choice)] = (
                choice == "unknown"
            )
    st.session_state.pop(f"result_{current_domain}", None)


def render_criteria(heading: str, items: list[str], domain: str) -> None:
    if not items:
        return
    st.markdown(f"**{heading}**")
    for observation in items:
        initialize_answer(domain, observation)
        label_col, yes_col, no_col, unknown_col = st.columns([5, 1, 1, 1], vertical_alignment="center")
        with label_col:
            st.write(display_name(observation))
        for choice, column in zip(CHOICES, (yes_col, no_col, unknown_col)):
            with column:
                st.checkbox(
                    f"{choice.title()}: {display_name(observation)}",
                    key=checklist_key(domain, observation, choice),
                    label_visibility="collapsed",
                    on_change=change_answer,
                    args=(domain, observation, choice),
                )


with tab_diagnose:
    ordinary, diagnostic_tests = questionnaire_groups(domain, model)
    all_keys = ordinary + diagnostic_tests
    st.subheader(f"{domain.title()} diagnosis")
    st.caption("Choose exactly one answer for each criterion. Unknown is the default and is not treated as No.")

    header = st.columns([5, 1, 1, 1])
    for column, title in zip(header, ("Criteria", "Yes", "No", "Unknown")):
        with column:
            st.markdown(f"**{title}**")
    st.divider()
    render_criteria("Symptoms", ordinary, domain)
    if diagnostic_tests:
        st.divider()
        render_criteria("Diagnostic test findings", diagnostic_tests, domain)

    left, right = st.columns([3, 1])
    with left:
        submitted = st.button("Run diagnosis", type="primary", use_container_width=True,
                              key=f"run_{domain}")
    with right:
        st.button("Clear", key=f"clear_{domain}", use_container_width=True,
                  on_click=clear_checklist, args=(domain, all_keys))

    if submitted:
        evidence = {}
        for observation in all_keys:
            if st.session_state[checklist_key(domain, observation, "yes")]:
                evidence[observation] = True
            elif st.session_state[checklist_key(domain, observation, "no")]:
                evidence[observation] = False
            # Unknown does not enter evidence.
        try:
            st.session_state[f"result_{domain}"] = (evidence, diagnose(domain, evidence, model))
        except ValueError as exc:
            st.error(str(exc))

    stored = st.session_state.get(f"result_{domain}")
    if stored:
        observed, result = stored
        st.divider()
        st.subheader("Diagnosis results")
        rule_map = {r.fault: r for r in result["rules"]}
        rf_probs = None
        if domain in st.session_state.get("rf_trained", {}):
            rf_probs = predict_random_forest(st.session_state["rf_trained"][domain], observed)

        rows = []
        for f, p in sorted(result["bayesian"].items(), key=lambda pair: -pair[1]):
            entry = {"Fault": f.replace("_", " ").title(),
                     "Bayesian probability": round(p, 4),
                     "Rule score": rule_map[f].score}
            if rf_probs is not None:
                entry["RF probability"] = round(rf_probs[f], 4)
            rows.append(entry)
        df = pd.DataFrame(rows)
        if not observed:
            st.info("No findings selected: Bayesian values are unchanged prior probabilities.")
        st.caption(f"{len(observed)} reported finding(s) · {result['known_count']} Bayesian observations")
        st.dataframe(df.style.format({"Bayesian probability": "{:.1%}",
                                     **({"RF probability": "{:.1%}"} if rf_probs is not None else {})}),
                     hide_index=True, use_container_width=True)
        st.caption("Bayesian values use assumed probabilities; rule scores are points, not probabilities.")

        if result["action"]:
            st.success("Flowchart recommendation: " + result["action"])
        elif result["next_test"]:
            st.info("Next diagnostic check: " + display_name(result["next_test"]))

        with st.expander("See reasoning and model details"):
            st.markdown("**Bayesian probabilities**")
            st.bar_chart(df.set_index("Fault")[["Bayesian probability"]], horizontal=True)
            st.markdown("**Rule explanations**")
            for r in result["rules"]:
                st.markdown(f"**{r.fault.replace('_', ' ').title()} · {r.score:+d} points**")
                if r.reasons:
                    for why in r.reasons:
                        st.write("• " + why.replace("_", " "))
                else:
                    st.caption("No matching reported observations")
            st.markdown("**Flowchart trace**")
            for step in result["trace"]:
                st.write("✓ " + step.replace("_", " "))
            if not result["trace"]:
                st.caption("No flowchart checks completed.")

        report = {
            "domain": domain, "observations": observed,
            "bayesian": result["bayesian"],
            "rule_based": [{"fault": r.fault, "score": r.score, "reasons": list(r.reasons)}
                           for r in result["rules"]],
            "flowchart_trace": result["trace"],
            "recommended_action": result["action"],
            "next_test": result["next_test"],
        }
        if rf_probs is not None:
            report["random_forest"] = rf_probs
        st.download_button("Download results (JSON)", data=json.dumps(report, indent=2),
                           file_name=f"diagnosis_{domain}.json", mime="application/json")
        st.caption("Educational prototype only; verify fault diagnoses and repairs independently.")

with tab_train:
    st.subheader("Optional Random Forest training")
    st.write("Upload a **vehicle-level labelled** JSON file containing `synthetic_cases`. "
             "Each case must include `domain`, a Boolean `faults` mapping, and a Boolean `symptoms` mapping.")
    st.warning("The expanded fault catalogue contains descriptions, not labelled vehicle cases, "
               "so it cannot train the Random Forest directly.")
    uploaded = st.file_uploader("Vehicle cases JSON", type=["json"], key="rf_upload")
    if uploaded is not None:
        try:
            cases = parse_synthetic_json(uploaded.getvalue())
            matching = sum(c.get("domain") == domain for c in cases if isinstance(c, dict))
            st.caption(f"{len(cases)} case records uploaded · {matching} in {domain}")
            if st.button("Train Random Forest", type="primary"):
                trained = train_random_forest(cases, domain)
                st.session_state.setdefault("rf_trained", {})[domain] = trained
                st.success(f"Trained on {trained['n_cases']} labelled {domain} examples. "
                           "Return to Diagnose and run a case to compare predictions.")
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            st.error(f"Cannot use this file: {exc}")

    if domain in st.session_state.get("rf_trained", {}):
        current = st.session_state["rf_trained"][domain]
        st.info(f"Random Forest loaded for {domain}: {current['n_cases']} training examples. "
                "This training screen does not calculate held-out model accuracy.")

with tab_catalogue:
    st.subheader("Fault knowledge catalogue")
    selected_file = st.radio("Source", ["Original catalogue", "Expanded catalogue"],
                             horizontal=True)
    fname = ("automotive_faults_aktc_obike_et_al.json" if selected_file == "Original catalogue"
             else "automotive_faults_expanded.json")
    records = read_catalogue(DATA_DIR / fname)
    st.metric("Diagnostic descriptions", len(records))
    categories = sorted({str(r.get("category", "Unknown")) for r in records})
    category = st.selectbox("Filter category", ["All"] + categories)
    search = st.text_input("Search symptoms, subcategories, and diagnostic steps")
    filtered = [r for r in records
                if (category == "All" or r.get("category") == category)
                and (not search or search.casefold() in json.dumps(r, ensure_ascii=False).casefold())]
    st.caption(f"Showing {len(filtered)} entries")
    for record in filtered[:50]:
        with st.expander(f"{record.get('subcategory','Unknown')} · {record.get('category','Unknown')}"):
            st.write("**Symptoms:** " + ", ".join(record.get("symptoms", [])))
            for step in record.get("diagnosis_steps", []):
                st.write("**Check:** " + str(step.get("step", "")))
                st.caption("Possible outcomes: " + ", ".join(map(str, step.get("result", []))))
    if len(filtered) > 50:
        st.caption("Showing the first 50 matches; refine the search to see more.")
    st.caption("Catalogue entries are not automatically loaded as Bayesian edges or rule definitions.")

with tab_about:
    st.subheader("How your models work")
    st.markdown("""
**Bayesian Network:** Enumerates binary fault configurations and applies assumed prior,
link, and leak probabilities to calculate posterior fault probabilities using noisy-OR CPTs.

**Rule-Based Expert System:** Applies weighted IF–THEN associations, produces a transparent
score per fault, and walks the curated diagnostic flowchart. A high score is **not** a probability.

**Random Forest (optional):** Learns patterns from labelled *vehicle-level cases* you upload.
It does not train from the narrative JSON fault catalogue. Without training data,
this model is deliberately unavailable.

**Unknown evidence:** Not included in Bayesian likelihoods. It adds no score to the rule
engine and can prevent completion of the flowchart. For Random Forest, missing inputs are
represented by a special `-1` value; this is a convenience, not verified missing-data robustness.

**Data provenance:** The 300 additional catalogue examples are synthetic variations of fault
knowledge, not 300 independent real-world vehicle diagnoses. Generated vehicle cases from the
Bayesian model are also synthetic and may favor Bayesian inference in evaluation.

This is an educational demonstration, not an automotive safety or repair tool.
""")
