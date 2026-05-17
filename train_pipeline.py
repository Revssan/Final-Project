"""
Master Training Pipeline
Run: python train_pipeline.py
"""

from ml_models import train_severity_ml, train_risk_ml, build_comparison_table
from eda import run_full_eda
from data_preprocessing import preprocess_pipeline
import pandas as pd
import os
import sys

# ── Toggle these if PyTorch is not working ──────────────────
RUN_DL = False   # set True once torch is fixed
RUN_TRANSFORMER = False   # set True once torch is fixed
# ────────────────────────────────────────────────────────────


# Add src/ to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

# Also try importing from same folder (if src files are alongside train_pipeline.py)
sys.path.insert(0, BASE_DIR)


def find_csv():
    """Search common locations for airline_reviews.csv"""
    candidates = [
        # Same folder as train_pipeline.py
        os.path.join(BASE_DIR, "airline_reviews.csv"),
        # data/ subfolder
        os.path.join(BASE_DIR, "data", "airline_reviews.csv"),
        # One level up
        os.path.join(BASE_DIR, "..", "airline_reviews.csv"),
        # Current working directory
        os.path.join(os.getcwd(), "airline_reviews.csv"),
        os.path.join(os.getcwd(), "data", "airline_reviews.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    return None


def main():

    # ── STEP 1: Load raw data ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1 - Loading Data")
    print("=" * 60)

    csv_path = find_csv()

    if csv_path is None:
        print("\nERROR: airline_reviews.csv not found!")
        print("Searched in:")
        print(f"  {BASE_DIR}\\airline_reviews.csv          <-- put it HERE")
        print(f"  {BASE_DIR}\\data\\airline_reviews.csv")
        print(f"  {os.getcwd()}\\airline_reviews.csv")
        print("\nJust place airline_reviews.csv in the same folder as train_pipeline.py")
        sys.exit(1)

    print(f"Found CSV at: {csv_path}")
    df_raw = pd.read_csv(csv_path)
    print(f"Raw data shape  : {df_raw.shape}")
    print(f"Columns found   : {df_raw.columns.tolist()}")
    print(df_raw.head(2).to_string())

    # ── STEP 2: Preprocessing ──────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2 - Preprocessing & Label Construction")
    print("=" * 60)

    df, label_encoder = preprocess_pipeline(df_raw)

    out_dir = os.path.join(BASE_DIR, "data")
    os.makedirs(out_dir, exist_ok=True)
    processed_path = os.path.join(out_dir, "airline_reviews_processed.csv")
    df.to_csv(processed_path, index=False)

    label_names = list(label_encoder.classes_)
    print(f"Label classes   : {label_names}")
    print(f"Processed shape : {df.shape}")
    print(f"Saved to        : {processed_path}")

    # ── STEP 3: EDA ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3 - Exploratory Data Analysis")
    print("=" * 60)

    df = run_full_eda(df)

    # ── STEP 4: ML Models ──────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4 - Traditional ML Models (No GPU needed)")
    print("=" * 60)

    sev_ml_results = train_severity_ml(df, label_names)
    risk_ml_results, _, _ = train_risk_ml(df)
    comparison = build_comparison_table(sev_ml_results, risk_ml_results)

    print("\nML Model Comparison:")
    print(comparison.to_string(index=False))

    # ── STEP 5: Deep Learning (optional) ──────────────────
    if RUN_DL:
        print("\n" + "=" * 60)
        print("STEP 5 - Deep Learning Models (BiLSTM / CNN)")
        print("=" * 60)
        try:
            from dl_models import run_severity_dl, run_risk_dl
            run_severity_dl(df, label_names)
            run_risk_dl(df)
        except Exception as e:
            print(f"  [SKIPPED] DL models failed: {e}")
    else:
        print("\n[SKIPPED] Deep Learning -- set RUN_DL=True once PyTorch is fixed.")

    # ── STEP 6: Transformers (optional) ───────────────────
    if RUN_TRANSFORMER:
        print("\n" + "=" * 60)
        print("STEP 6 - Transformer Models (DistilBERT / BERT)")
        print("=" * 60)
        try:
            from transformer_models import run_all_transformers
            run_all_transformers(df, label_names)
        except Exception as e:
            print(f"  [SKIPPED] Transformer models failed: {e}")
    else:
        print(
            "\n[SKIPPED] Transformers -- set RUN_TRANSFORMER=True once PyTorch is fixed.")

    # ── Summary ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print("Processed data  --> data/airline_reviews_processed.csv")
    print("EDA plots       --> outputs/eda/")
    print("ML models       --> outputs/models/ml/")
    print("\nTo launch the app run:")
    print("  streamlit run app.py")

    if not RUN_DL or not RUN_TRANSFORMER:
        print("\n" + "-" * 60)
        print("TO FIX PYTORCH (Windows):")
        print("  1. pip uninstall torch torchvision torchaudio -y")
        print("  2. pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu")
        print("  3. python -c \"import torch; print(torch.__version__)\"")
        print("  4. Set RUN_DL=True and RUN_TRANSFORMER=True at top of this file")
        print("-" * 60)


if __name__ == "__main__":
    main()
