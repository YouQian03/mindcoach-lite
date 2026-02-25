"""
02_bandpower_lda.py — Multi-subject EEG motor-imagery classification.

Thin config script that delegates all logic to pipeline.py.
Evaluates subjects 1-10 with LDA, LogReg, and Majority baseline,
using 6 MI runs, 4 sub-bands, and log-bandpower features.
"""

import json
from pathlib import Path

from pipeline import (
    run_multi_subject,
    MI_RUNS_3,
    DEFAULT_BANDS_4,
    MOTOR_CH,
)

# --------------------------
# Config
# --------------------------
subjects = list(range(1, 11))  # subjects 1-10
runs = MI_RUNS_3              # [4, 8, 12] imagery-only left/right fist
bands = DEFAULT_BANDS_4       # [(8,10), (10,13), (13,18), (18,30)]
models = ["LDA", "LogReg", "Majority"]
n_folds = 5
n_repeats = 5
log_transform = True
train_window = (0.5, 3.5)     # extended window for better PSD
channels = MOTOR_CH           # 19 motor cortex channels

# --------------------------
# Run
# --------------------------
def progress(i, total, subject):
    print(f"  [{i}/{total}] Subject {subject} done.")

print(f"Running {len(models)} models on {len(subjects)} subjects "
      f"({len(runs)} runs, {len(bands)} bands, log={log_transform}, "
      f"{n_folds}-fold x {n_repeats} repeats)")

results = run_multi_subject(
    subjects=subjects,
    runs=runs,
    bands=bands,
    log_transform=log_transform,
    models=models,
    n_folds=n_folds,
    n_repeats=n_repeats,
    train_window=train_window,
    channels=channels,
    progress_callback=progress,
)

# --------------------------
# Save
# --------------------------
Path("results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\nSaved results.json")

# --------------------------
# Print summary
# --------------------------
print("\n=== Summary ===")
for model_name, stats in results["summary"].items():
    accs = stats["per_subject_accuracies"]
    print(f"  {model_name:8s}: {stats['mean_accuracy']:.3f} +/- {stats['std_accuracy']:.3f}  "
          f"(per-subject: {', '.join(f'{a:.2f}' for a in accs)})")
