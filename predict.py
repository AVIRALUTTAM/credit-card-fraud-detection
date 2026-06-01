from pathlib import Path
import argparse
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.joblib"


def predict(csv_path: Path, model_path: Path = MODEL_PATH) -> pd.DataFrame:
    bundle = joblib.load(model_path)
    model, scaler, features = bundle["model"], bundle["scaler"], bundle["features"]

    df = pd.read_csv(csv_path)
    df[["Amount", "Time"]] = scaler.transform(df[["Amount", "Time"]])
    X = df[features].values

    proba = model.predict_proba(X)[:, 1]
    df_out = df.copy()
    df_out["fraud_probability"] = proba
    df_out["risk_score"] = (proba * 100).round(1)
    df_out["prediction"] = (proba >= 0.5).astype(int)
    return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()

    result = predict(args.input_csv)
    result.to_csv(args.out, index=False)
    print(f"Wrote {len(result)} predictions → {args.out}")
    print(result[["fraud_probability", "risk_score", "prediction"]].head())
