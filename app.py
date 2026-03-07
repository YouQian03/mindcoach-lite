import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from pipeline import (
    run_multi_subject,
    run_single_subject,
    MI_RUNS_3,
    MI_RUNS_6,
    DEFAULT_BANDS_2,
    DEFAULT_BANDS_4,
    MOTOR_CH,
)
from session_summary import (
    SessionResult,
    generate_session_summary,
    generate_multi_subject_summary,
)

st.set_page_config(page_title="MindCoach-Lite", layout="wide")

st.title("MindCoach-Lite")
st.caption("A lab-oriented BCI training analysis tool — interpretable session-level feedback for researchers and trainees")

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Configuration")

    # Subject mode
    subject_mode = st.radio("Subject mode", ["Single (User Feedback)", "Range (Experiment)"], horizontal=True)
    if "Single" in subject_mode:
        subject_single = st.number_input(
            "Subject ID (1-109)", min_value=1, max_value=109, value=1, step=1
        )
        subjects = [subject_single]
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            subj_start = st.number_input("From", min_value=1, max_value=109, value=1, step=1)
        with col_b:
            subj_end = st.number_input("To", min_value=1, max_value=109, value=10, step=1)
        subjects = list(range(subj_start, subj_end + 1))

    st.divider()

    # Runs
    run_option = st.radio(
        "MI runs",
        ["3 runs (recommended)", "6 runs (exec+imagery)"],
        horizontal=True,
    )
    runs = MI_RUNS_3 if "3" in run_option else MI_RUNS_6

    # Channel selection
    ch_option = st.radio(
        "Channels",
        ["Motor cortex 19ch (recommended)", "All 64ch"],
        horizontal=True,
    )
    channels = MOTOR_CH if "19ch" in ch_option else None

    # Band config
    band_option = st.radio(
        "Frequency bands",
        ["4 sub-bands (recommended)", "2 bands (original)"],
        horizontal=True,
    )
    bands = DEFAULT_BANDS_4 if "4" in band_option else DEFAULT_BANDS_2

    # Log-bandpower
    log_transform = st.checkbox("Log-bandpower", value=True)

    st.divider()

    # Epoch timing
    tmin = st.number_input("Epoch start (tmin, sec)", value=-1.0, step=0.5)
    tmax = st.number_input("Epoch end (tmax, sec)", value=4.0, step=0.5)
    w1 = st.number_input("Train window start (sec)", value=0.5, step=0.5)
    w2 = st.number_input("Train window end (sec)", value=3.5, step=0.5)

    st.divider()

    # Models
    models = st.multiselect(
        "Models",
        options=["LDA", "LogReg", "SVM", "CSP+LDA", "CSP+SVM", "Majority"],
        default=["LDA", "LogReg", "SVM", "CSP+LDA", "CSP+SVM", "Majority"],
    )

    # CV repeats
    n_repeats = st.slider("CV repeats", min_value=1, max_value=10, value=5)
    n_folds = 5

    st.divider()
    run_btn = st.button("Run analysis", type="primary")


# ── Cached pipeline wrapper ──────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _run_cached(
    subjects_tuple,
    runs_tuple,
    bands_tuple,
    log_transform,
    models_tuple,
    n_folds,
    n_repeats,
    train_window_tuple,
    tmin,
    tmax,
    channels_tuple,
):
    """Wrapper that converts hashable tuples back to lists for pipeline."""
    return run_multi_subject(
        subjects=list(subjects_tuple),
        runs=list(runs_tuple),
        tmin=tmin,
        tmax=tmax,
        train_window=train_window_tuple,
        bands=[tuple(b) for b in bands_tuple],
        log_transform=log_transform,
        models=list(models_tuple),
        n_folds=n_folds,
        n_repeats=n_repeats,
        channels=list(channels_tuple) if channels_tuple else None,
    )


# ── Main area ────────────────────────────────────────────────────────────────

if run_btn:
    if not models:
        st.error("Please select at least one model.")
        st.stop()
    if not subjects:
        st.error("Please configure at least one subject.")
        st.stop()
    if w2 <= w1:
        st.error("Train window end must be greater than start.")
        st.stop()

    progress_bar = st.progress(0, text="Running EEG analysis...")

    # Run without cache first time, using progress bar
    results = run_multi_subject(
        subjects=subjects,
        runs=runs,
        tmin=tmin,
        tmax=tmax,
        train_window=(w1, w2),
        bands=bands,
        log_transform=log_transform,
        models=models,
        n_folds=n_folds,
        n_repeats=n_repeats,
        channels=channels,
        progress_callback=lambda i, total, subj: progress_bar.progress(
            i / total, text=f"Subject {subj} done ({i}/{total})"
        ),
    )
    progress_bar.empty()

    # Save results
    Path("results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    st.success(f"Done! Evaluated {len(subjects)} subject(s) with {len(models)} model(s).")

    # Store in session state for tab rendering
    st.session_state["results"] = results

if "results" not in st.session_state:
    st.info("Set inputs on the left, then click **Run analysis**.")
    st.stop()

results = st.session_state["results"]
per_subject = results["per_subject"]
summary = results["summary"]
config = results["config"]
model_names = list(summary.keys())
subject_keys = sorted(per_subject.keys(), key=lambda x: int(x))

# ── Tabs ─────────────────────────────────────────────────────────────────────

tab_overview, tab_details, tab_report = st.tabs([
    "Overall Summary", "Per-Subject Details", "Session Report"
])

# ── Tab 1: Overall Summary ───────────────────────────────────────────────────

with tab_overview:
    st.subheader("Model Comparison")

    # Summary table
    summary_rows = []
    for m in model_names:
        summary_rows.append({
            "Model": m,
            "Mean Accuracy": f"{summary[m]['mean_accuracy']:.3f}",
            "Std": f"{summary[m]['std_accuracy']:.3f}",
            "Mean +/- Std": f"{summary[m]['mean_accuracy']:.3f} +/- {summary[m]['std_accuracy']:.3f}",
        })
    st.table(pd.DataFrame(summary_rows))

    # Bar chart
    if len(model_names) > 0:
        chart_df = pd.DataFrame({
            "Model": model_names,
            "Mean Accuracy": [summary[m]["mean_accuracy"] for m in model_names],
        }).set_index("Model")
        st.bar_chart(chart_df)

    # Per-subject accuracy table
    st.subheader("Per-Subject Accuracies")
    acc_rows = []
    for sk in subject_keys:
        row = {"Subject": f"S{sk.zfill(3)}"}
        for m in model_names:
            if m in per_subject[sk]["models"]:
                row[m] = round(per_subject[sk]["models"][m]["accuracy"], 3)
            else:
                row[m] = None
        row["Trials"] = per_subject[sk]["n_trials"]
        acc_rows.append(row)
    st.dataframe(pd.DataFrame(acc_rows), use_container_width=True)

    # Download results.json
    st.download_button(
        "Download results.json",
        data=json.dumps(results, indent=2),
        file_name="results.json",
        mime="application/json",
    )

# ── Tab 2: Per-Subject Details ───────────────────────────────────────────────

with tab_details:
    selected_subject = st.selectbox(
        "Select subject",
        options=subject_keys,
        format_func=lambda x: f"S{x.zfill(3)}",
    )
    subj_data = per_subject[selected_subject]

    st.write(
        f"**Trials:** {subj_data['n_trials']} "
        f"(left={subj_data['n_left']}, right={subj_data['n_right']})"
    )

    # Band importance chart
    if "band_importance" in subj_data and subj_data["band_importance"]:
        st.subheader("Frequency Band Discriminability")
        bi = subj_data["band_importance"]
        band_df = pd.DataFrame({
            "Band": [b["band"] for b in bi],
            "Importance": [b["importance"] for b in bi],
        }).set_index("Band")
        st.bar_chart(band_df)

    for m in model_names:
        if m not in subj_data["models"]:
            continue
        mres = subj_data["models"][m]
        with st.expander(f"{m} — Accuracy: {mres['accuracy']:.3f}", expanded=True):
            col1, col2, col3 = st.columns(3)
            col1.metric("Accuracy", f"{mres['accuracy']:.3f}")
            col2.metric("F1 (left)", f"{mres['f1_left']:.3f}")
            col3.metric("F1 (right)", f"{mres['f1_right']:.3f}")

            st.write("**Confusion Matrix** [[left->left, left->right], [right->left, right->right]]:")
            st.table(mres["confusion_matrix"])

            if "per_seed_accuracies" in mres and len(mres["per_seed_accuracies"]) > 1:
                accs = mres["per_seed_accuracies"]
                st.write(
                    f"**Per-seed accuracies:** "
                    f"{', '.join(f'{a:.3f}' for a in accs)} "
                    f"(std={np.std(accs):.4f})"
                )

# ── Tab 3: Session Report ────────────────────────────────────────────────────

with tab_report:
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        rpt_subject = st.selectbox(
            "Subject",
            options=subject_keys,
            format_func=lambda x: f"S{x.zfill(3)}",
            key="rpt_subject",
        )
    with col_sel2:
        rpt_model = st.selectbox("Model", options=model_names, key="rpt_model")

    rpt_subj_data = per_subject[rpt_subject]
    if rpt_model in rpt_subj_data["models"]:
        rpt_mres = rpt_subj_data["models"][rpt_model]
        res_obj = SessionResult(
            subject=int(rpt_subject),
            runs=config["runs"],
            n_trials=rpt_subj_data["n_trials"],
            n_left=rpt_subj_data["n_left"],
            n_right=rpt_subj_data["n_right"],
            accuracy=rpt_mres["accuracy"],
            f1_left=rpt_mres["f1_left"],
            f1_right=rpt_mres["f1_right"],
            confusion_matrix=rpt_mres["confusion_matrix"],
            model=rpt_model,
            bands=config["bands"],
            cv_folds=config["cv_folds"],
            cv_repeats=config["cv_repeats"],
            per_seed_accuracies=rpt_mres.get("per_seed_accuracies"),
            band_importance=rpt_subj_data.get("band_importance"),
        )
        report_text = generate_session_summary(res_obj)
        st.text_area("Session Report", report_text, height=550)

        st.download_button(
            "Download session_report.txt",
            data=report_text,
            file_name=f"session_report_S{rpt_subject.zfill(3)}_{rpt_model}.txt",
            mime="text/plain",
        )

    # Multi-subject summary
    if len(subject_keys) > 1:
        st.divider()
        st.subheader("Multi-Subject Summary")
        multi_text = generate_multi_subject_summary(results)
        st.text_area("Cross-Subject Summary", multi_text, height=350)

        st.download_button(
            "Download multi_subject_summary.txt",
            data=multi_text,
            file_name="multi_subject_summary.txt",
            mime="text/plain",
        )
