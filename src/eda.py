from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def run_eda(df: pd.DataFrame, out_dir: Path = REPORTS_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    n_total = len(df)
    n_fraud = int(df["Class"].sum())
    fraud_rate = n_fraud / n_total

    summary = {
        "rows": n_total,
        "columns": df.shape[1],
        "fraud_count": n_fraud,
        "legit_count": n_total - n_fraud,
        "fraud_rate_pct": round(fraud_rate * 100, 4),
        "missing_values": int(df.isna().sum().sum()),
    }

    plt.figure(figsize=(5, 4))
    sns.countplot(x="Class", data=df)
    plt.title(f"Class distribution (fraud rate = {fraud_rate:.4%})")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=120)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(df.loc[df["Class"] == 0, "Amount"], bins=80, label="Legit", stat="density", alpha=0.5)
    sns.histplot(df.loc[df["Class"] == 1, "Amount"], bins=80, label="Fraud", stat="density", alpha=0.7)
    plt.xlim(0, df["Amount"].quantile(0.99))
    plt.legend()
    plt.title("Transaction amount distribution")
    plt.tight_layout()
    plt.savefig(out_dir / "amount_distribution.png", dpi=120)
    plt.close()

    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Feature correlation")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=120)
    plt.close()

    return summary
