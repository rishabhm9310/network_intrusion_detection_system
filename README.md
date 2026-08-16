# Network Intrusion Detection System (UNSW-NB15)

A multi-class ML classifier that flags network connections as **Normal**
or one of nine attack categories (`Analysis`, `Backdoor`, `DoS`, `Exploits`,
`Fuzzers`, `Generic`, `Reconnaissance`, `Shellcode`, `Worms`) using the
UNSW-NB15 benchmark dataset.

## Project structure

```
nids-project/
├── data/
│   ├── raw_UNSW_NB15.csv          # full dataset (175,341 rows, 45 cols)
│   ├── UNSW_NB15_features.csv     # feature descriptions
│   └── sample_test_records.csv    # small sample for quick CLI testing
├── src/
│   ├── eda.py                     # exploratory data analysis -> reports/eda/
│   ├── preprocess.py              # cleaning, encoding, scaling, train/test split
│   ├── train_models.py            # trains + compares 5 models, saves best one
│   ├── inference.py                # shared feature-encoding logic for inference
│   ├── predict_cli.py             # command-line predictor
│   ├── app_flask.py               # Flask GUI
│   ├── templates/index.html       # Flask GUI template
│   └── app.py                     # Streamlit GUI (alternative)
├── models/                        # trained artifacts (scaler, encoders, models)
├── reports/                       # model comparison table, per-model reports, EDA plots
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Re-run EDA (optional — plots already in `reports/eda/`)
```bash
cd src
python eda.py
```

### 2. Re-train models (optional — trained artifacts already in `models/`)
```bash
cd src
python train_models.py
```
This trains Logistic Regression, Decision Tree, Random Forest, a linear
SVM (via SGD), and XGBoost, then saves the best one (by macro F1) as
`models/best_model.pkl`.

### 3. Predict from the command line
Interactive mode (prompts for the most informative fields, defaults the rest):
```bash
python predict_cli.py --interactive
```
Batch mode from a CSV in the raw UNSW-NB15 schema:
```bash
python predict_cli.py --csv ../data/sample_test_records.csv
```

### 4. Launch the GUI

**Flask (recommended if you've used Flask in your other projects):**
```bash
python app_flask.py
```
Then open http://localhost:5000 in your browser. Has the same two views:
single-connection classifier and batch CSV upload with a downloadable
results file.

**Streamlit (alternative):**
```bash
streamlit run app.py
```
Adds a third tab with a model-comparison dashboard.

## Results

| Model | Accuracy | F1 (macro) | Train time |
|---|---|---|---|
| **XGBoost (best)** | 83.7% | **0.616** | 45s |
| Decision Tree | 80.7% | 0.611 | 2s |
| Random Forest | 82.6% | 0.585 | 32s |
| Logistic Regression | 77.7% | 0.408 | 26s |
| Linear SVM (SGD) | 76.0% | 0.391 | 9s |

**Why macro F1, not accuracy:** the dataset is heavily imbalanced —
`Normal` has 56,000 rows, `Worms` has 130. A model can hit high accuracy
by ignoring rare attack types entirely, so macro F1 (which weighs every
class equally) is the metric used to pick the best model. Full
per-class precision/recall/F1 and confusion matrices are in
`reports/detailed_reports.json`.

## Dataset

UNSW-NB15, created by the Cyber Range Lab of the Australian Centre for
Cyber Security (ACCS) using the IXIA PerfectStorm tool — a mix of real
normal traffic and synthetic modern attacks. Citation:

> N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for
> network intrusion detection systems," 2015 Military Communications
> and Information Systems Conference (MilCIS), 2015, pp. 1–6.

## Notes for extending this project

- **Feature importance**: `ct_dst_sport_ltm`, `sttl`, `dttl`, and
  `service_dns`/`proto_udp` dominate the trained XGBoost model's
  importances — worth highlighting in a report or viva.
- **Class imbalance**: could be addressed further with SMOTE/class
  weighting if you want to push macro F1 higher, particularly for
  `Worms`, `Shellcode`, and `Backdoor`.
- **Random Forest artifact** was excluded from this package (it
  serializes to ~390MB); re-run `train_models.py` to regenerate it
  locally if needed.
