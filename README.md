# Credit Card Fraud Detection

End-to-end machine learning pipeline that flags fraudulent credit card transactions on the highly imbalanced [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, 0.172% fraud).

Trains and compares **Logistic Regression**, **Random Forest**, and **XGBoost**, with **SMOTE** oversampling applied only on the training split. The best model is selected by **PR-AUC** — the right metric when the positive class is rare — and saved for batch scoring.

---

## Project structure

```
projrct2.1/
├── data/                  # drop creditcard.csv here (gitignored)
├── models/                # best_model.joblib written here (gitignored)
├── reports/               # EDA + ROC/PR plots + model_comparison.csv (gitignored)
├── src/
│   ├── data_loader.py     # loads + validates dataset path
│   ├── eda.py             # class balance, amount distribution, correlation heatmap
│   ├── preprocess.py      # RobustScaler on Amount/Time → stratified split → SMOTE
│   ├── train.py           # LogReg + RandomForest + XGBoost
│   └── evaluate.py        # precision / recall / F1 / ROC-AUC / PR-AUC + plots
├── main.py                # orchestrator
├── predict.py             # batch inference: outputs fraud_probability + risk_score
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/AVIRALUTTAM/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Then download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/`.

---

## Usage

### Train and evaluate

```bash
python main.py                 # full pipeline: EDA + SMOTE + train + evaluate
python main.py --no-smote      # rely on class weighting only (XGBoost uses scale_pos_weight)
python main.py --skip-eda      # skip EDA plots if already generated
python main.py --seed 7        # change the random seed
```

Outputs:
- EDA plots → `reports/class_distribution.png`, `amount_distribution.png`, `correlation_heatmap.png`
- Per-model ROC + PR curves → `reports/roc_<model>.png`, `reports/pr_<model>.png`
- Metric comparison table → `reports/model_comparison.csv`
- Best model bundle → `models/best_model.joblib` (model + scaler + feature names)

### Score new transactions

```bash
python predict.py new_transactions.csv --out predictions.csv
```

Adds three columns to the input: `fraud_probability`, `risk_score` (0–100), and `prediction` (0/1).

---

## Design choices

| Decision | Why |
|---|---|
| SMOTE on **train only** (after split) | Applying it before splitting leaks synthetic minority neighbours into the test set and inflates metrics. |
| `RobustScaler` on `Amount` / `Time` | V1–V28 are already PCA components; only the raw columns need scaling, and `RobustScaler` resists the heavy-tailed `Amount` distribution. |
| Best model picked by **PR-AUC** | ROC-AUC looks great even on near-trivial classifiers when positives are 0.17%; PR-AUC is a much more honest signal. |
| `scale_pos_weight` auto-computed for XGBoost | When `--no-smote` is used, the class ratio is plugged in automatically so the model still learns from the minority class. |
| `stratify=y` in the split | Keeps the fraud rate identical in train and test partitions. |

---

## Evaluation metrics

Accuracy is ignored — a model that predicts "legit" every time scores 99.83%. The pipeline reports:

- **Precision** — of flagged transactions, how many were actually fraud
- **Recall** — of all frauds, how many we caught
- **F1** — harmonic mean of the two
- **ROC-AUC** — ranking quality across thresholds
- **PR-AUC** — ranking quality weighted toward the minority class (primary selection metric)

Plus the full confusion matrix (TN/FP/FN/TP) per model.

---

## Tech stack

Python • pandas • NumPy • scikit-learn • imbalanced-learn • XGBoost • matplotlib • seaborn • joblib

---

## License

MIT
