"""
DATA 624 Project 2 - Predicting Beverage pH
Group 3 Python modeling support script

This script supports the optional Python comparison section in the report.
It uses the same clean CSV files as the R Markdown workflow, compares the
same three model types, and writes a Python rerun prediction file.

Main professor submission file remains:
StudentEvaluation-PH-Predictions.xlsx
"""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = BASE_DIR / "DATA624_Project2_ModelData_CLEAN.csv"
EVAL_FILE = BASE_DIR / "DATA624_Project2_EvaluationData_CLEAN.csv"
OUT_FILE = BASE_DIR / "StudentEvaluation-PH-Predictions_PYTHON.csv"
COMPARISON_FILE = BASE_DIR / "DATA624_Project2_Python_Model_Comparison.csv"
IMPORTANCE_FILE = BASE_DIR / "DATA624_Project2_Python_Feature_Importance.csv"


def make_unique(columns):
    seen = {}
    out = []
    for col in columns:
        name = str(col).replace("\u00A0", " ").strip()
        name = re.sub(r"\s+", " ", name)
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key == "ph":
            name = "PH"
        elif key == "brandcode":
            name = "Brand Code"
        if not name:
            name = "Column"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def read_clean_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path.name}")
    df = pd.read_csv(path)
    df.columns = make_unique(df.columns)
    if df.columns.duplicated().sum() > 0:
        raise ValueError(f"Duplicate columns found in {path.name}")
    return df


def mape(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return np.mean(np.abs((actual - pred) / actual)) * 100


def build_preprocess(X):
    cat_cols = ["Brand Code"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", onehot),
        ]), cat_cols),
    ])


def main():
    train = read_clean_csv(TRAIN_FILE)
    eval_data = read_clean_csv(EVAL_FILE)

    for col in ["PH", "Brand Code"]:
        if col not in train.columns:
            raise ValueError(f"{col} column is missing from training data.")
    if "Brand Code" not in eval_data.columns:
        raise ValueError("Brand Code column is missing from evaluation data.")

    input_rows = len(train)
    train = train.dropna(subset=["PH"]).copy()
    print(f"Input modeling rows in clean CSV: {input_rows}")
    print(f"Training rows used: {len(train)}")
    print(f"Evaluation rows: {len(eval_data)}")

    features = [c for c in train.columns if c != "PH"]
    X = train[features].copy()
    y = train["PH"].astype(float)
    X_eval = eval_data.reindex(columns=features).copy()

    models = {
        "Linear Regression": LinearRegression(),
        "PLS": PLSRegression(n_components=min(8, max(2, len(features) - 1))),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=1, min_samples_leaf=2
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", build_preprocess(X)), ("model", estimator)])
        pred = cross_val_predict(pipe, X, y, cv=cv, n_jobs=1)
        pred = np.asarray(pred).ravel()
        rows.append({
            "Model": name,
            "RMSE": mean_squared_error(y, pred) ** 0.5,
            "MAE": mean_absolute_error(y, pred),
            "MAPE (%)": mape(y, pred),
            "R2": r2_score(y, pred),
        })

    comparison = pd.DataFrame(rows).sort_values("MAPE (%)").reset_index(drop=True)
    comparison.to_csv(COMPARISON_FILE, index=False)
    print("\nCross-validated model comparison:")
    print(comparison.round(4).to_string(index=False))

    final = Pipeline([
        ("preprocess", build_preprocess(X)),
        ("model", RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=1, min_samples_leaf=2
        )),
    ])
    final.fit(X, y)

    preprocess = final.named_steps["preprocess"]
    feature_names = preprocess.get_feature_names_out()
    importances = final.named_steps["model"].feature_importances_
    importance = pd.DataFrame({
        "Variable": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False)
    importance.to_csv(IMPORTANCE_FILE, index=False)

    eval_out = eval_data.copy()
    eval_out["PH"] = np.round(final.predict(X_eval), 3)
    eval_out.to_csv(OUT_FILE, index=False)
    print(f"\nWrote {OUT_FILE.name}: {eval_out.shape}")
    print(f"Missing pH predictions: {int(eval_out['PH'].isna().sum())}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
