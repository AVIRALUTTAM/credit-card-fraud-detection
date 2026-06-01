from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def evaluate_model(name: str, model, X_test, y_test, out_dir: Path = REPORTS_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)

    metrics = {
        "model": name,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
        "pr_auc": average_precision_score(y_test, y_score),
    }

    cm = confusion_matrix(y_test, y_pred)
    metrics["true_negative"] = int(cm[0, 0])
    metrics["false_positive"] = int(cm[0, 1])
    metrics["false_negative"] = int(cm[1, 0])
    metrics["true_positive"] = int(cm[1, 1])

    fpr, tpr, _ = roc_curve(y_test, y_score)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC – {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"roc_{name}.png", dpi=120)
    plt.close()

    prec, rec, _ = precision_recall_curve(y_test, y_score)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, label=f"AP = {metrics['pr_auc']:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall – {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / f"pr_{name}.png", dpi=120)
    plt.close()

    return metrics


def evaluate_all(models: dict, X_test, y_test, out_dir: Path = REPORTS_DIR) -> pd.DataFrame:
    rows = [evaluate_model(name, m, X_test, y_test, out_dir) for name, m in models.items()]
    df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    df.to_csv(out_dir / "model_comparison.csv", index=False)
    return df
