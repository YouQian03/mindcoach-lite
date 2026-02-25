from dataclasses import dataclass, field
from typing import List, Optional
import json
from pathlib import Path


@dataclass
class SessionResult:
    subject: int
    runs: List[int]
    n_trials: int
    n_left: int
    n_right: int
    accuracy: float
    f1_left: float
    f1_right: float
    confusion_matrix: list  # [[tn, fp], [fn, tp]]
    model: str = "LDA"
    bands: Optional[list] = None
    cv_folds: int = 5
    cv_repeats: int = 1
    per_seed_accuracies: Optional[List[float]] = None


def generate_session_summary(res: SessionResult) -> str:
    level = "good" if res.accuracy >= 0.70 else ("moderate" if res.accuracy >= 0.55 else "needs improvement")

    # Failure pattern from confusion matrix
    tn, fp = res.confusion_matrix[0]
    fn, tp = res.confusion_matrix[1]

    if fp > fn:
        failure_pattern = "Right-hand imagery is often predicted as left (model confuses right -> left)."
    elif fn > fp:
        failure_pattern = "Left-hand imagery is often predicted as right (model confuses left -> right)."
    else:
        failure_pattern = "Errors are fairly balanced between left and right imagery."

    # Band description
    if res.bands:
        band_str = ", ".join(f"{lo}-{hi}Hz" for lo, hi in res.bands)
    else:
        band_str = "mu/beta"

    # CV description
    cv_str = f"{res.cv_folds}-fold CV"
    if res.cv_repeats > 1:
        cv_str += f" x {res.cv_repeats} repeats"

    # Seed stability
    seed_line = ""
    if res.per_seed_accuracies and len(res.per_seed_accuracies) > 1:
        import numpy as np
        accs = res.per_seed_accuracies
        seed_line = f"\n- Per-seed accuracies: {', '.join(f'{a:.2f}' for a in accs)} (std={np.std(accs):.3f})"

    next_steps = [
        "Keep imagery strategy consistent (same imagined movement every trial; avoid switching strategies).",
        "Reduce artifacts: relax jaw/forehead, minimize blinking during trials, and sit still.",
        "Run a short warm-up session and focus on a stable rhythm (steady imagined fist opening/closing).",
    ]

    summary = f"""
MindCoach-Lite Session Summary
--------------------------------
Dataset: PhysioNet EEG Motor Movement/Imagery (EEGMMIDB)
Subject: S{res.subject:03d}
Runs (MI left/right): {res.runs}

Data
- Trials used: {res.n_trials} (left={res.n_left}, right={res.n_right})

Model performance (bandpower [{band_str}] + {res.model}, {cv_str})
- Accuracy: {res.accuracy:.2f} ({level})
- F1 (left/T1): {res.f1_left:.2f}
- F1 (right/T2): {res.f1_right:.2f}
- Confusion matrix [[left->left, left->right], [right->left, right->right]]:
  {res.confusion_matrix}{seed_line}

Likely failure pattern
- {failure_pattern}

Next-step training suggestions
1) {next_steps[0]}
2) {next_steps[1]}
3) {next_steps[2]}

Note
- This output is for research/educational purposes and is not a medical diagnosis.
""".strip()

    return summary


def generate_multi_subject_summary(results: dict) -> str:
    """Generate a cross-subject text table from the new results.json schema."""
    config = results["config"]
    per_subject = results["per_subject"]
    summary = results["summary"]
    models = list(summary.keys())

    lines = []
    lines.append("MindCoach-Lite Multi-Subject Summary")
    lines.append("=" * 50)
    lines.append(f"Subjects: {config['subjects_evaluated']}")
    lines.append(f"Runs: {config['runs']}")
    lines.append(f"Bands: {config['bands']}")
    lines.append(f"Log-transform: {config['log_transform']}")
    lines.append(f"CV: {config['cv_folds']}-fold x {config['cv_repeats']} repeats")
    lines.append("")

    # Header row
    header = f"{'Subject':>8s}"
    for m in models:
        header += f"  {m:>10s}"
    header += f"  {'Trials':>6s}"
    lines.append(header)
    lines.append("-" * len(header))

    # Per-subject rows
    for subj_key in sorted(per_subject.keys(), key=lambda x: int(x)):
        res = per_subject[subj_key]
        row = f"{'S' + subj_key.zfill(3):>8s}"
        for m in models:
            if m in res["models"]:
                acc = res["models"][m]["accuracy"]
                row += f"  {acc:>10.3f}"
            else:
                row += f"  {'N/A':>10s}"
        row += f"  {res['n_trials']:>6d}"
        lines.append(row)

    # Summary row
    lines.append("-" * len(header))
    mean_row = f"{'Mean':>8s}"
    std_row = f"{'Std':>8s}"
    for m in models:
        mean_row += f"  {summary[m]['mean_accuracy']:>10.3f}"
        std_row += f"  {summary[m]['std_accuracy']:>10.3f}"
    mean_row += f"  {'':>6s}"
    std_row += f"  {'':>6s}"
    lines.append(mean_row)
    lines.append(std_row)

    return "\n".join(lines)


if __name__ == "__main__":
    data = json.loads(Path("results.json").read_text(encoding="utf-8"))

    # Detect new vs legacy JSON format
    if "per_subject" in data:
        # New multi-subject format
        print(generate_multi_subject_summary(data))
        print()
        # Also print individual summaries for first subject
        first_key = sorted(data["per_subject"].keys(), key=lambda x: int(x))[0]
        subj_data = data["per_subject"][first_key]
        models = list(subj_data["models"].keys())
        for m in models:
            mres = subj_data["models"][m]
            demo = SessionResult(
                subject=int(first_key),
                runs=data["config"]["runs"],
                n_trials=subj_data["n_trials"],
                n_left=subj_data["n_left"],
                n_right=subj_data["n_right"],
                accuracy=mres["accuracy"],
                f1_left=mres["f1_left"],
                f1_right=mres["f1_right"],
                confusion_matrix=mres["confusion_matrix"],
                model=m,
                bands=data["config"]["bands"],
                cv_folds=data["config"]["cv_folds"],
                cv_repeats=data["config"]["cv_repeats"],
                per_seed_accuracies=mres.get("per_seed_accuracies"),
            )
            print(generate_session_summary(demo))
            print()
    else:
        # Legacy flat format
        demo = SessionResult(
            subject=int(data["subject"]),
            runs=list(data["runs"]),
            n_trials=int(data["n_trials"]),
            n_left=int(data["n_left"]),
            n_right=int(data["n_right"]),
            accuracy=float(data["accuracy"]),
            f1_left=float(data["f1_left"]),
            f1_right=float(data["f1_right"]),
            confusion_matrix=data["confusion_matrix"],
        )
        print(generate_session_summary(demo))
