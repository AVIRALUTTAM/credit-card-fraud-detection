from pathlib import Path
import argparse
import joblib
import numpy as np

from src.data_loader import load_data
from src.eda import run_eda
from src.preprocess import prepare
from src.train import build_models, fit_models
from src.evaluate import evaluate_all

MODELS_DIR = Path(__file__).resolve().parent / "models"


def main(use_smote: bool, skip_eda: bool, random_state: int) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading data ...")
    df = load_data()
    print(f"      shape = {df.shape}")

    if not skip_eda:
        print("[2/5] Running EDA ...")
        summary = run_eda(df)
        for k, v in summary.items():
            print(f"      {k}: {v}")
    else:
        print("[2/5] EDA skipped.")

    print("[3/5] Preprocessing (scale → split → SMOTE)" if use_smote else "[3/5] Preprocessing (scale → split, no SMOTE)")
    data = prepare(df, use_smote=use_smote, random_state=random_state)
    print(f"      X_train={data.X_train.shape}  X_test={data.X_test.shape}")
    print(f"      train fraud rate = {np.mean(data.y_train):.4f}")

    n_neg = int((data.y_train == 0).sum())
    n_pos = int((data.y_train == 1).sum())
    scale_pos_weight = (n_neg / max(n_pos, 1)) if not use_smote else 1.0

    print("[4/5] Training models ...")
    models = build_models(random_state=random_state, scale_pos_weight=scale_pos_weight)
    fitted = fit_models(models, data.X_train, data.y_train)

    print("[5/5] Evaluating ...")
    results = evaluate_all(fitted, data.X_test, data.y_test)
    print(results.to_string(index=False))

    best_name = results.iloc[0]["model"]
    best_model = fitted[best_name]
    joblib.dump({"model": best_model, "scaler": data.scaler, "features": data.feature_names},
                MODELS_DIR / "best_model.joblib")
    print(f"\nSaved best model ({best_name}) → {MODELS_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit card fraud detection pipeline")
    parser.add_argument("--no-smote", action="store_true", help="Disable SMOTE; rely on class weighting")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA plots")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(use_smote=not args.no_smote, skip_eda=args.skip_eda, random_state=args.seed)
