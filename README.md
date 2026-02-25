# MindCoach-Lite

EEG Motor Imagery Classification — left hand vs right hand, using bandpower features and classical machine learning.

Based on the [PhysioNet EEGBCI dataset](https://physionet.org/content/eegmmidb/1.0.0/) (109 subjects, 64-channel EEG).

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

Interactive UI for configuring subjects, channels, frequency bands, time window, and models.

## Project Structure

```
mindcoach-lite/
├── pipeline.py                 # Core pipeline: loading, preprocessing, feature extraction, classification
├── 00_smoke_test_download.py   # Data download & verification
├── 01_preprocess_epoch.py      # Standalone preprocessing demo
├── 02_bandpower_lda.py         # CLI batch evaluation (10 subjects)
├── plot_cm.py                  # Confusion matrix visualization
├── app.py                      # Streamlit web app
├── session_summary.py          # Text report generation
└── README.md
```

## Method

### Pipeline

```
Raw EEG (64ch) → Bandpass 8-30 Hz → Channel Selection (19ch) → Epoch & Crop (0.5-3.5s)
    → Welch PSD (n_fft=256) → Bandpower Features (4 sub-bands) → LDA / LogReg
```

### Key Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| MI runs | [4, 8, 12] | Imagery-only, left/right fist |
| Channels | 19 motor cortex (FC/C/CP) | Covers M1 and S1 regions |
| Time window | 0.5 - 3.5 s post-cue | Captures full ERD/ERS duration |
| Frequency bands | 8-10, 10-13, 13-18, 18-30 Hz | mu and beta sub-bands |
| n_fft | 256 | 0.625 Hz frequency resolution |
| Feature dim | 76 (19ch x 4 bands) | Reduced from 256 (64ch x 4 bands) |
| CV | 5-fold x 5 repeats | Stratified, seeds 42-46 |

### Results (10 Subjects)

| Model | Mean Accuracy | Std |
|-------|--------------|-----|
| LDA | 0.540 | 0.082 |
| LogReg | 0.556 | 0.091 |
| Majority (baseline) | 0.520 | 0.011 |

Best individual subject: S007, accuracy = 0.70.

## Optimization Notes

Three preprocessing improvements were explored via ablation study (7 subjects):

| Config | Channels | Window | n_fft | Mean Acc |
|--------|----------|--------|-------|----------|
| Baseline | 64ch | 1.0-2.0s | 128 | 0.538 |
| + Channel selection | 19ch | 1.0-2.0s | 128 | 0.517 |
| + Time window | 19ch | 0.5-3.5s | 128 | 0.535 |
| **+ n_fft 256** | **19ch** | **0.5-3.5s** | **256** | **0.575** |

**Key finding**: increasing n_fft from 128 to 256 was the single most impactful change (+3.7%). Channel selection and time window extension provide synergistic benefit when combined with higher frequency resolution, but are not effective alone.

Adding motor execution runs (actual hand movement) to imagery data was tested and found to **decrease** accuracy by 4.4%, likely due to EMG artifact contamination.

## Limitations

- Bandpower + LDA has a performance ceiling around 0.55-0.70 for this task
- Large inter-subject variability (S007: 0.70 vs S010: 0.43)
- To significantly improve, consider CSP spatial filtering or deep learning (EEGNet)

## License

MIT
