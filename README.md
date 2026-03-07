# MindCoach-Lite

A lab-oriented BCI training analysis tool — interpretable session-level feedback for researchers and trainees.

Evaluates EEG motor imagery (left vs right hand) using frequency-domain (bandpower) and spatial (CSP) features on the [PhysioNet EEGBCI dataset](https://physionet.org/content/eegmmidb/1.0.0/) (109 subjects, 64-channel EEG). Designed for lab settings where researchers need systematic model evaluation and subjects need interpretable post-session feedback to understand and improve their MI performance.

## Quick Start

### 1. Environment Setup

```bash
conda create -n mindcoach python=3.11 -y
conda activate mindcoach
pip install mne scikit-learn numpy matplotlib streamlit pandas
```

### 2. Download & Verify Data

```bash
python 00_smoke_test_download.py
```

First run will automatically download EEG data from PhysioNet (~7 MB per subject).

### 3. Run Classification

```bash
python 02_bandpower_lda.py
```

Evaluates 10 subjects with LDA, Logistic Regression, and Majority baseline. Outputs `results.json`.

### 4. Generate Confusion Matrix Plots

```bash
python plot_cm.py
```

Reads `results.json`, prints per-subject summary, and generates `cm_SXXX.png` for each subject (dpi=200).

### 5. Launch Web App

```bash
streamlit run app.py
```

Interactive UI with two modes:
- **Single (User Feedback)**: Analyze one subject's session — view frequency band discriminability, error patterns, and receive adaptive training suggestions to guide the next session
- **Range (Experiment)**: Batch-evaluate multiple subjects — compare models (bandpower vs CSP), run ablation studies, and export cross-subject statistics for research reporting

## Project Structure

```
mindcoach-lite/
├── pipeline.py                 # Core pipeline: loading, preprocessing, feature extraction, classification
├── session_summary.py          # Adaptive session feedback generation
├── app.py                      # Streamlit web app
├── 00_smoke_test_download.py   # Data download & verification
├── 01_preprocess_epoch.py      # Standalone preprocessing demo
├── 02_bandpower_lda.py         # CLI batch evaluation (10 subjects)
├── plot_cm.py                  # Confusion matrix visualization
└── README.md
```

## Method

### Pipeline

Two feature extraction paths:

```
                                 ┌→ Welch PSD → Bandpower (4 sub-bands) → LDA / LogReg / SVM
Raw EEG (64ch) → Bandpass 8-30 Hz → Channel Selection (19ch) → Epoch & Crop (0.5-3.5s)
                                 └→ CSP (6 components, Ledoit-Wolf reg.) → LDA / SVM
```

### Models

| Model | Feature | Classifier |
|-------|---------|------------|
| Majority | — | Most frequent class (baseline) |
| Bandpower+LDA | Welch PSD bandpower | LDA |
| Bandpower+LogReg | Welch PSD bandpower | Logistic Regression |
| Bandpower+SVM | Welch PSD bandpower | SVM (RBF) |
| CSP+LDA | CSP spatial filtering | LDA (shrinkage) |
| CSP+SVM | CSP spatial filtering | SVM (RBF) |

### Key Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| MI runs | [4, 8, 12] | Imagery-only, left/right fist |
| Channels | 19 motor cortex (FC/C/CP) | Covers M1 and S1 regions |
| Time window | 0.5 - 3.5 s post-cue | Captures full ERD/ERS duration |
| Frequency bands | 8-10, 10-13, 13-18, 18-30 Hz | mu and beta sub-bands |
| n_fft | 256 | 0.625 Hz frequency resolution |
| CSP components | 6 (Ledoit-Wolf regularization) | Robust with limited trials |
| CV | 5-fold x 5 repeats | Stratified, seeds 42-46 |

### Results (7 Subjects)

| Model | Mean Accuracy | Std |
|-------|--------------|-----|
| Majority (baseline) | 0.517 | 0.010 |
| Bandpower+LDA | 0.557 | 0.062 |
| Bandpower+SVM | 0.538 | 0.098 |
| **CSP+LDA** | **0.648** | 0.198 |
| **CSP+SVM** | **0.646** | 0.200 |

Best individual: S007, CSP+LDA accuracy = 0.97.

### Interpretability Features

- **Frequency band discriminability**: Fisher criterion analysis showing per-band contribution (mu vs beta sub-bands)
- **Adaptive session feedback**: Data-driven suggestions based on F1 imbalance, confusion patterns, band importance, and CV stability
- **Error pattern analysis**: Identifies laterality bias (left vs right hand classification asymmetry)

## Ablation Study

Three preprocessing improvements explored (7 subjects):

| Config | Channels | Window | n_fft | Mean Acc |
|--------|----------|--------|-------|----------|
| Baseline | 64ch | 1.0-2.0s | 128 | 0.538 |
| + Channel selection | 19ch | 1.0-2.0s | 128 | 0.517 |
| + Time window | 19ch | 0.5-3.5s | 128 | 0.535 |
| **+ n_fft 256** | **19ch** | **0.5-3.5s** | **256** | **0.575** |

**Key finding**: increasing n_fft from 128 to 256 was the single most impactful change (+3.7%). Adding motor execution runs decreased accuracy by 4.4% due to EMG artifact contamination.

## Limitations

- **Inter-subject variability**: CSP achieves 0.97 on S007 but near chance on S005/S009 (BCI illiteracy)
- **Offline analysis only**: Session-level feedback, not real-time trial-by-trial guidance
- **Rule-based feedback**: Adaptive suggestions are heuristic-driven, not validated by user studies
- **Binary classification only**: Left/right hand; not extended to multi-class (feet, tongue)
- **Bandpower+LDA performance ceiling**: ~0.55-0.70 without spatial filtering

## License

MIT
