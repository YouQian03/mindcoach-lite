"""
plot_cm.py — Read results.json, print summary, generate cm.png per subject.

Spec:
A. Read results.json, extract and display (rounded):
   subject (SXXX), runs, n_trials, n_left, n_right,
   cv_folds, train_window, accuracy (2dp), f1_left (2dp),
   f1_right (2dp), confusion_matrix (2x2)

B. Generate cm_SXXX.png per subject (dpi>=200):
   2x2 confusion matrix heatmap
   x-axis: Pred Left / Pred Right
   y-axis: True Left / True Right
   Cell values centred
   Title: Confusion Matrix (SXXX, K-fold CV)
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── A. Read and display ──────────────────────────────────────────────────────

with open("results.json", "r") as f:
    results = json.load(f)

config = results["config"]
per_subject = results["per_subject"]
cv_folds = config["cv_folds"]
train_window = config["train_window"]
runs = config["runs"]

for sk in sorted(per_subject.keys(), key=int):
    subj = per_subject[sk]
    label = f"S{sk.zfill(3)}"
    lda = subj["models"]["LDA"]

    print(f"{'='*50}")
    print(f"  subject:          {label}")
    print(f"  runs:             {runs}")
    print(f"  n_trials:         {subj['n_trials']}")
    print(f"  n_left:           {subj['n_left']}")
    print(f"  n_right:          {subj['n_right']}")
    print(f"  cv_folds:         {cv_folds}")
    print(f"  train_window:     {train_window[0]}\u2013{train_window[1]} s")
    print(f"  accuracy:         {lda['accuracy']:.2f}")
    print(f"  f1_left:          {lda['f1_left']:.2f}")
    print(f"  f1_right:         {lda['f1_right']:.2f}")
    print(f"  confusion_matrix: {lda['confusion_matrix']}")


# ── B. Generate cm.png per subject ───────────────────────────────────────────

for sk in sorted(per_subject.keys(), key=int):
    subj = per_subject[sk]
    label = f"S{sk.zfill(3)}"
    lda = subj["models"]["LDA"]
    cm = np.array(lda["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Cell values
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    fontsize=28, fontweight="bold", color="white")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Left", "Pred Right"], fontsize=12)
    ax.set_yticklabels(["True Left", "True Right"], fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=8)
    ax.set_ylabel("True Label", fontsize=13, labelpad=8)
    ax.set_title(f"Confusion Matrix ({label}, {cv_folds}-fold CV)",
                 fontsize=14, fontweight="bold", pad=10)

    # Metrics below
    metrics = (
        f"Accuracy: {lda['accuracy']:.2f}\n"
        f"  \u2022 F1-left (T1): {lda['f1_left']:.2f}\n"
        f"  \u2022 F1-right (T2): {lda['f1_right']:.2f}"
    )
    fig.text(0.13, 0.01, metrics, fontsize=11, verticalalignment="bottom",
             fontfamily="monospace")

    plt.tight_layout(rect=[0, 0.1, 1, 1])
    outpath = f"cm_{label}.png"
    fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {outpath}")

print("\nDone.")
