"""
pipeline.py — Shared EEG motor-imagery classification pipeline.

Centralises loading, preprocessing, feature extraction, classification,
and evaluation so that both the CLI script (02_bandpower_lda.py) and the
Streamlit app (app.py) use identical logic.
"""

import numpy as np
import json
from pathlib import Path

import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf

from mne.decoding import CSP

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Models that operate on raw 3D epoch data (via CSP) rather than bandpower features
CSP_MODELS = {"CSP+LDA", "CSP+SVM"}

# ── Constants ────────────────────────────────────────────────────────────────

DEFAULT_BANDS_2 = [(8, 13), (13, 30)]  # mu, beta
DEFAULT_BANDS_4 = [(8, 10), (10, 13), (13, 18), (18, 30)]  # 4 sub-bands

MI_RUNS_3 = [4, 8, 12]  # imagery-only left/right fist
MI_RUNS_6 = [3, 4, 7, 8, 11, 12]  # execution + imagery, left/right fist

MOTOR_CH = [
    'FC5', 'FC3', 'FC1', 'FC2', 'FC4', 'FC6',
    'C5',  'C3',  'C1',  'Cz',  'C2',  'C4', 'C6',
    'CP5', 'CP3', 'CP1', 'CP2', 'CP4', 'CP6',
]


# ── Data loading ─────────────────────────────────────────────────────────────

def load_raw(subject: int, runs: list):
    """Load PhysioNet EEGBCI data, standardise channel names, set montage."""
    fnames = eegbci.load_data(subject, runs)
    raws = []
    for fname in fnames:
        r = read_raw_edf(fname, preload=True, verbose=False)
        eegbci.standardize(r)
        raws.append(r)
    raw = mne.concatenate_raws(raws)
    raw.set_montage("standard_1005", on_missing="ignore")
    return raw


# ── Preprocessing & epoching ─────────────────────────────────────────────────

def preprocess_and_epoch(raw, tmin=-1.0, tmax=4.0, train_window=(0.5, 3.5),
                         channels=None):
    """Bandpass 8-30 Hz, extract T1/T2 events, epoch, crop.

    Parameters
    ----------
    channels : list of str or None
        Channel names to keep (e.g. MOTOR_CH). None = all EEG channels.

    Returns
    -------
    X : ndarray (n_epochs, n_channels, n_times)
    y : ndarray (n_epochs,)  — 0 = left (T1), 1 = right (T2)
    sfreq : float
    """
    raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)

    # Optional channel selection
    if channels is not None:
        avail = [ch for ch in channels if ch in raw.ch_names]
        raw.pick_channels(avail)

    events, event_id = mne.events_from_annotations(
        raw, event_id=dict(T1=1, T2=2)
    )
    picks = mne.pick_types(
        raw.info, eeg=True, eog=False, stim=False, meg=False, exclude="bads"
    )

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        picks=picks,
        baseline=None,
        preload=True,
        verbose=False,
    )
    epochs_train = epochs.copy().crop(tmin=train_window[0], tmax=train_window[1])

    X = epochs_train.get_data()  # (n_epochs, n_channels, n_times)
    y_raw = epochs_train.events[:, -1]
    y = (y_raw == 2).astype(int)  # T1→0, T2→1
    sfreq = raw.info["sfreq"]
    return X, y, sfreq


# ── Feature extraction ───────────────────────────────────────────────────────

def bandpower_features(epoch_data, sfreq, bands, log_transform=True):
    """Compute bandpower feature vector for a single epoch.

    Parameters
    ----------
    epoch_data : ndarray (n_channels, n_times)
    sfreq : float
    bands : list of (fmin, fmax) tuples
    log_transform : bool — apply log(bp + 1e-12) for stability

    Returns
    -------
    feats : ndarray (n_channels * len(bands),)
    """
    n_times = epoch_data.shape[-1]
    n_fft = min(256, n_times)  # higher resolution when window allows

    psd, freqs = mne.time_frequency.psd_array_welch(
        epoch_data,
        sfreq=sfreq,
        fmin=8,
        fmax=30,
        n_fft=n_fft,
        average="mean",
        verbose=False,
    )  # (n_channels, n_freqs)

    feats = []
    for fmin, fmax in bands:
        idx = (freqs >= fmin) & (freqs <= fmax)
        bp = np.trapezoid(psd[:, idx], freqs[idx], axis=1)
        if log_transform:
            bp = np.log(bp + 1e-12)
        feats.append(bp)
    return np.concatenate(feats, axis=0)


def extract_features(X, sfreq, bands, log_transform=True):
    """Apply bandpower_features to every epoch.

    Parameters
    ----------
    X : ndarray (n_epochs, n_channels, n_times)

    Returns
    -------
    X_feat : ndarray (n_epochs, n_channels * len(bands))
    """
    return np.stack(
        [bandpower_features(ep, sfreq, bands, log_transform) for ep in X],
        axis=0,
    )


# ── Band importance (Fisher criterion) ──────────────────────────────────────

def compute_band_importance(X_feat, y, n_channels, bands):
    """Compute per-band discriminability using Fisher's criterion.

    For each band, average Fisher score across its channels:
        F = (mu_0 - mu_1)^2 / (var_0 + var_1)

    Returns list of dicts with band range, fisher score, and rank.
    """
    n_bands = len(bands)
    band_scores = []
    for b_idx, (fmin, fmax) in enumerate(bands):
        col_start = b_idx * n_channels
        col_end = (b_idx + 1) * n_channels
        feats_band = X_feat[:, col_start:col_end]

        x0 = feats_band[y == 0]
        x1 = feats_band[y == 1]
        mu0, mu1 = x0.mean(axis=0), x1.mean(axis=0)
        var0, var1 = x0.var(axis=0), x1.var(axis=0)
        fisher = ((mu0 - mu1) ** 2) / (var0 + var1 + 1e-12)
        score = float(fisher.mean())
        band_scores.append({
            "band": f"{fmin}-{fmax} Hz",
            "fmin": fmin,
            "fmax": fmax,
            "fisher_score": score,
        })

    # Normalize to relative importance (sum = 1)
    total = sum(b["fisher_score"] for b in band_scores)
    for b in band_scores:
        b["importance"] = b["fisher_score"] / total if total > 0 else 1.0 / n_bands

    # Rank (1 = most discriminative)
    ranked = sorted(band_scores, key=lambda x: x["fisher_score"], reverse=True)
    for rank, b in enumerate(ranked, 1):
        for bs in band_scores:
            if bs["band"] == b["band"]:
                bs["rank"] = rank
    return band_scores


# ── Classifier construction ──────────────────────────────────────────────────

def build_classifier(model_name: str):
    """Return a sklearn Pipeline (or None for Majority baseline).

    Supported: "LDA", "LogReg", "SVM", "CSP+LDA", "CSP+SVM", "Majority".
    """
    if model_name == "LDA":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis()),
        ])
    elif model_name == "LogReg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, solver="lbfgs")),
        ])
    elif model_name == "SVM":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ])
    elif model_name == "CSP+LDA":
        return Pipeline([
            ("csp", CSP(n_components=6, reg="ledoit_wolf", log=True)),
            ("lda", LinearDiscriminantAnalysis(shrinkage="auto", solver="lsqr")),
        ])
    elif model_name == "CSP+SVM":
        return Pipeline([
            ("csp", CSP(n_components=6, reg="ledoit_wolf", log=True)),
            ("svm", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ])
    elif model_name == "Majority":
        return None  # handled separately
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ── Majority baseline ────────────────────────────────────────────────────────

def majority_baseline(y):
    """Predict all-majority-class.

    Returns dict with accuracy, f1_left, f1_right, confusion_matrix.
    """
    majority_class = int(np.bincount(y).argmax())
    y_pred = np.full_like(y, majority_class)

    cm = confusion_matrix(y, y_pred).tolist()
    report = classification_report(
        y, y_pred, target_names=["left(T1)", "right(T2)"], output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(report["accuracy"]),
        "f1_left": float(report["left(T1)"]["f1-score"]),
        "f1_right": float(report["right(T2)"]["f1-score"]),
        "confusion_matrix": cm,
        "per_seed_accuracies": [float(report["accuracy"])],
    }


# ── Repeated cross-validation ────────────────────────────────────────────────

def evaluate_repeated_cv(X_feat, y, model, n_folds=5, n_repeats=5):
    """Run repeated stratified CV.

    Returns dict with accuracy, f1_left, f1_right, confusion_matrix,
    per_seed_accuracies.
    """
    min_class = int(min((y == 0).sum(), (y == 1).sum()))
    actual_folds = min(n_folds, max(2, min_class))

    all_true, all_pred = [], []
    per_seed_accs = []

    for seed in range(n_repeats):
        cv = StratifiedKFold(
            n_splits=actual_folds, shuffle=True, random_state=42 + seed
        )
        seed_true, seed_pred = [], []
        for tr, te in cv.split(X_feat, y):
            clf = build_classifier(model) if isinstance(model, str) else model
            clf.fit(X_feat[tr], y[tr])
            pred = clf.predict(X_feat[te])
            seed_true.append(y[te])
            seed_pred.append(pred)
            all_true.append(y[te])
            all_pred.append(pred)
        seed_true = np.concatenate(seed_true)
        seed_pred = np.concatenate(seed_pred)
        per_seed_accs.append(float(accuracy_score(seed_true, seed_pred)))

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)

    cm = confusion_matrix(all_true, all_pred).tolist()
    report = classification_report(
        all_true, all_pred, target_names=["left(T1)", "right(T2)"],
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(report["accuracy"]),
        "f1_left": float(report["left(T1)"]["f1-score"]),
        "f1_right": float(report["right(T2)"]["f1-score"]),
        "confusion_matrix": cm,
        "per_seed_accuracies": per_seed_accs,
    }


# ── Single-subject pipeline ──────────────────────────────────────────────────

def run_single_subject(
    subject,
    runs=MI_RUNS_3,
    tmin=-1.0,
    tmax=4.0,
    train_window=(0.5, 3.5),
    bands=DEFAULT_BANDS_4,
    log_transform=True,
    models=("LDA", "LogReg", "Majority"),
    n_folds=5,
    n_repeats=5,
    channels=None,
):
    """Full pipeline for one subject, all requested models.

    Returns
    -------
    dict with keys: subject, runs, n_trials, n_left, n_right, models
    """
    raw = load_raw(subject, runs)
    X, y, sfreq = preprocess_and_epoch(raw, tmin, tmax, train_window,
                                        channels=channels)
    X_feat = extract_features(X, sfreq, bands, log_transform)
    n_channels = X.shape[1]
    band_importance = compute_band_importance(X_feat, y, n_channels, bands)

    model_results = {}
    for m in models:
        if m == "Majority":
            model_results[m] = majority_baseline(y)
        elif m in CSP_MODELS:
            model_results[m] = evaluate_repeated_cv(
                X, y, m, n_folds=n_folds, n_repeats=n_repeats
            )
        else:
            model_results[m] = evaluate_repeated_cv(
                X_feat, y, m, n_folds=n_folds, n_repeats=n_repeats
            )

    return {
        "subject": int(subject),
        "runs": list(runs),
        "n_trials": int(len(y)),
        "n_left": int((y == 0).sum()),
        "n_right": int((y == 1).sum()),
        "models": model_results,
        "band_importance": band_importance,
    }


# ── Multi-subject pipeline ───────────────────────────────────────────────────

def run_multi_subject(
    subjects,
    runs=MI_RUNS_3,
    tmin=-1.0,
    tmax=4.0,
    train_window=(0.5, 3.5),
    bands=DEFAULT_BANDS_4,
    log_transform=True,
    models=("LDA", "LogReg", "Majority"),
    n_folds=5,
    n_repeats=5,
    progress_callback=None,
    channels=None,
):
    """Loop over subjects → per-subject results + summary.

    Parameters
    ----------
    progress_callback : callable(i, total, subject) or None
        Called after each subject completes, useful for progress bars.

    Returns
    -------
    dict with keys: config, per_subject, summary
    """
    per_subject = {}
    total = len(subjects)

    for i, subj in enumerate(subjects):
        per_subject[str(subj)] = run_single_subject(
            subject=subj,
            runs=runs,
            tmin=tmin,
            tmax=tmax,
            train_window=train_window,
            bands=bands,
            log_transform=log_transform,
            models=models,
            n_folds=n_folds,
            n_repeats=n_repeats,
            channels=channels,
        )
        if progress_callback is not None:
            progress_callback(i + 1, total, subj)

    # Build summary per model
    summary = {}
    for m in models:
        accs = []
        for subj_key, res in per_subject.items():
            if m in res["models"]:
                accs.append(res["models"][m]["accuracy"])
        summary[m] = {
            "mean_accuracy": float(np.mean(accs)) if accs else 0.0,
            "std_accuracy": float(np.std(accs)) if accs else 0.0,
            "per_subject_accuracies": accs,
        }

    bands_serializable = [list(b) for b in bands]

    return {
        "config": {
            "subjects_evaluated": list(subjects),
            "runs": list(runs),
            "bands": bands_serializable,
            "train_window": list(train_window),
            "cv_folds": n_folds,
            "cv_repeats": n_repeats,
            "log_transform": log_transform,
            "channels": channels,
        },
        "per_subject": per_subject,
        "summary": summary,
    }
