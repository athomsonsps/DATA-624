"""
DATA 624 Project 2 - Group 3
Python data cleaning script

Run this script from the project folder. It reads the original Excel files,
cleans the column names, protects against duplicate headers, and writes the
clean CSV and Excel files used by the R Markdown report.
"""
from pathlib import Path
import re
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

MODEL_INPUT_CANDIDATES = [
    "StudentData - TO MODEL.xlsx",
    "StudentData - TO MODEL(1).xlsx",
    "StudentData - TO MODEL(2).xlsx",
]
EVAL_INPUT_CANDIDATES = [
    "StudentEvaluation- TO PREDICT.xlsx",
    "StudentEvaluation- TO PREDICT(1).xlsx",
    "StudentEvaluation- TO PREDICT(2).xlsx",
]

MODEL_CSV_OUT = BASE_DIR / "DATA624_Project2_ModelData_CLEAN.csv"
EVAL_CSV_OUT = BASE_DIR / "DATA624_Project2_EvaluationData_CLEAN.csv"
PREDICTION_TEMPLATE_CSV_OUT = BASE_DIR / "StudentEvaluation-PH-Predictions_TEMPLATE.csv"
PREDICTION_TEMPLATE_XLSX_OUT = BASE_DIR / "StudentEvaluation-PH-Predictions_TEMPLATE.xlsx"
CLEAN_WORKBOOK_OUT = BASE_DIR / "DATA624_Project2_CLEAN_WORKBOOK_FROM_CLEANING.xlsx"


def find_file(candidates):
    for name in candidates:
        path = BASE_DIR / name
        if path.exists():
            return path
    raise FileNotFoundError("Missing input file. Checked: " + ", ".join(candidates))


def make_unique(columns):
    seen = {}
    cleaned = []
    for col in columns:
        name = str(col).replace("\u00A0", " ").strip()
        name = re.sub(r"\s+", " ", name)
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key == "ph":
            name = "PH"
        elif key == "brandcode":
            name = "Brand Code"
        if name == "" or name.lower() == "nan":
            name = "Column"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned.append(name)
    return cleaned


def clean_frame(df):
    df = df.copy()
    df.columns = make_unique(df.columns)
    return df


def validate(model_df, eval_df):
    for label, df in [("model", model_df), ("evaluation", eval_df)]:
        if df.columns.duplicated().sum() > 0:
            raise ValueError(f"Duplicate columns remain in {label} data.")
    if "PH" not in model_df.columns:
        raise ValueError("PH column is missing from model data.")
    if "Brand Code" not in model_df.columns:
        raise ValueError("Brand Code column is missing from model data.")
    if "Brand Code" not in eval_df.columns:
        raise ValueError("Brand Code column is missing from evaluation data.")


def main():
    model_path = find_file(MODEL_INPUT_CANDIDATES)
    eval_path = find_file(EVAL_INPUT_CANDIDATES)
    print(f"Using model file: {model_path.name}")
    print(f"Using evaluation file: {eval_path.name}")

    model_df = clean_frame(pd.read_excel(model_path, engine="openpyxl"))
    eval_df = clean_frame(pd.read_excel(eval_path, engine="openpyxl"))
    if "PH" not in eval_df.columns:
        eval_df["PH"] = pd.NA

    validate(model_df, eval_df)
    removed = int(model_df["PH"].isna().sum())
    model_df = model_df.dropna(subset=["PH"]).copy()

    model_df.to_csv(MODEL_CSV_OUT, index=False)
    eval_df.to_csv(EVAL_CSV_OUT, index=False)

    # Create a prediction template only. This does not overwrite the final submitted prediction file.
    pred_template = eval_df.copy()
    pred_template.to_csv(PREDICTION_TEMPLATE_CSV_OUT, index=False)

    with pd.ExcelWriter(PREDICTION_TEMPLATE_XLSX_OUT, engine="openpyxl") as writer:
        pred_template.to_excel(writer, sheet_name="Predictions", index=False)
        model_df.to_excel(writer, sheet_name="ModelData", index=False)
        eval_df.to_excel(writer, sheet_name="EvaluationData", index=False)

    with pd.ExcelWriter(CLEAN_WORKBOOK_OUT, engine="openpyxl") as writer:
        pred_template.to_excel(writer, sheet_name="Predictions", index=False)
        model_df.to_excel(writer, sheet_name="ModelData", index=False)
        eval_df.to_excel(writer, sheet_name="EvaluationData", index=False)

    print(f"Wrote {MODEL_CSV_OUT.name}: {model_df.shape}")
    print(f"Wrote {EVAL_CSV_OUT.name}: {eval_df.shape}")
    print(f"Removed rows with missing pH from training: {removed}")
    print(f"Wrote {PREDICTION_TEMPLATE_CSV_OUT.name}: {pred_template.shape}")
    print(f"Wrote {PREDICTION_TEMPLATE_XLSX_OUT.name}")
    print(f"Wrote {CLEAN_WORKBOOK_OUT.name}")
    print("Data cleaning complete. The final prediction file is created by the Rmd or modeling script, not by this cleaning script.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
