"""
Data Preprocessing - Airline Complaint Severity Detection
Columns: Airline Name, Overall_Rating, Review_Title, Review Date, Verified,
         Review, Aircraft, Type Of Traveller, Seat Type, Route, Date Flown,
         Seat Comfort, Cabin Staff Service, Food & Beverages, Ground Service,
         Inflight Entertainment, Wifi & Connectivity, Value For Money, Recommended
"""

import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.preprocessing import LabelEncoder

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── Exact column names from your CSV ────────────────────────
RATING_COL = "Overall_Rating"
TITLE_COL = "Review_Title"
REVIEW_COL = "Review"
DATE_COL = "Review Date"
AIRLINE_COL = "Airline Name"
REC_COL = "Recommended"

ASPECT_COLS = [
    "Seat Comfort",
    "Cabin Staff Service",
    "Food & Beverages",
    "Ground Service",
    "Inflight Entertainment",
    "Wifi & Connectivity",
    "Value For Money",
]

UPGRADE_KEYWORDS = [
    "cancelled", "lost baggage", "refund denied", "unsafe",
    "rude staff", "never again", "stranded", "overbooked", "overbooking",
]

RISK_KEYWORDS = [
    "delay", "cancellation", "cancel", "overbooking",
    "overbook", "refund", "stranded",
]


# ─────────────────────────────────────────────
# 2.1 Structured Data Cleaning
# ─────────────────────────────────────────────

def clean_structured(df):
    df = df.copy()

    # Convert rating columns to numeric
    all_numeric = [RATING_COL] + ASPECT_COLS
    for col in all_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Impute missing aspect ratings with median, add missing flag
    for col in ASPECT_COLS:
        if col in df.columns:
            df[col + "_missing"] = df[col].isna().astype(int)
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # Normalise text categoricals
    for col in ["Type Of Traveller", "Seat Type", REC_COL]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # Remove duplicates
    subset = [c for c in [AIRLINE_COL, TITLE_COL, DATE_COL, REVIEW_COL]
              if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=subset)
    print(f"  Removed {before - len(df)} duplicate rows.")

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 2.2 Text Cleaning
# ─────────────────────────────────────────────

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"[!?]{2,}", "!", text)
    text = re.sub(r"[^\w\s.,!?'\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def clean_text_for_transformer(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ─────────────────────────────────────────────
# 2.3 Tokenisation & Lemmatisation
# ─────────────────────────────────────────────

lemmatizer = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english"))


def tokenize_and_lemmatize(text, remove_stopwords=True):
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return [lemmatizer.lemmatize(t) for t in tokens]


# ─────────────────────────────────────────────
# 3.1 Severity Label Construction
# ─────────────────────────────────────────────

def build_severity_label(row):
    try:
        rating = float(row.get(RATING_COL, np.nan))
    except (ValueError, TypeError):
        rating = np.nan

    rec_val = str(row.get(REC_COL, "yes")).strip().lower()
    text = str(row.get("full_review_text", "")).lower()

    poor_aspects = 0
    for col in ASPECT_COLS:
        if col in row:
            try:
                val = float(row[col])
                if not np.isnan(val) and val <= 2:
                    poor_aspects += 1
            except (ValueError, TypeError):
                pass

    # Base severity rule
    if (not np.isnan(rating) and rating <= 2) or (
        rec_val == "no" and any(kw in text for kw in [
                                "terrible", "awful", "worst", "never"])
    ):
        severity = "Critical"
    elif (not np.isnan(rating) and 3 <= rating <= 4) or poor_aspects >= 2:
        severity = "High"
    elif not np.isnan(rating) and 5 <= rating <= 6:
        severity = "Medium"
    else:
        severity = "Low"

    # Keyword upgrade
    if any(kw in text for kw in UPGRADE_KEYWORDS):
        upgrade = {"Low": "Medium", "Medium": "High",
                   "High": "Critical", "Critical": "Critical"}
        severity = upgrade[severity]

    return severity


# ─────────────────────────────────────────────
# 3.2 Service Risk Flag
# ─────────────────────────────────────────────

def build_risk_flag(row):
    rec_val = str(row.get(REC_COL, "yes")).strip().lower()
    try:
        rating = float(row.get(RATING_COL, 10))
    except (ValueError, TypeError):
        rating = 10

    text = str(row.get("full_review_text", "")).lower()

    poor_aspects = 0
    for col in ASPECT_COLS:
        if col in row:
            try:
                val = float(row[col])
                if not np.isnan(val) and val <= 2:
                    poor_aspects += 1
            except (ValueError, TypeError):
                pass

    if (rec_val == "no" or rating <= 4 or poor_aspects >= 2
            or any(kw in text for kw in RISK_KEYWORDS)):
        return 1
    return 0


# ─────────────────────────────────────────────
# Master preprocessing pipeline
# ─────────────────────────────────────────────

def preprocess_pipeline(df):
    print("Step 1: Structured cleaning ...")
    df = clean_structured(df)

    print("Step 2: Text cleaning ...")
    df[REVIEW_COL] = df[REVIEW_COL].fillna(
        "") if REVIEW_COL in df.columns else ""
    df[TITLE_COL] = df[TITLE_COL].fillna("") if TITLE_COL in df.columns else ""

    df["clean_review"] = df[REVIEW_COL].apply(clean_text)
    df["clean_title"] = df[TITLE_COL].apply(clean_text)

    df["full_review_text"] = (
        df["clean_title"] + " " + df["clean_review"]).str.strip()
    df["transformer_text"] = (
        df[TITLE_COL].apply(clean_text_for_transformer)
        + " "
        + df[REVIEW_COL].apply(clean_text_for_transformer)
    ).str.strip()

    print("Step 3: Label construction ...")
    df["severity_label"] = df.apply(build_severity_label, axis=1)
    df["risk_flag"] = df.apply(build_risk_flag, axis=1)

    le = LabelEncoder()
    df["severity_id"] = le.fit_transform(df["severity_label"])

    print("Step 4: Feature engineering ...")
    df["review_length"] = df["full_review_text"].apply(
        lambda x: len(str(x).split()))
    df["keyword_count"] = df["full_review_text"].apply(
        lambda x: sum(1 for kw in UPGRADE_KEYWORDS if kw in str(x))
    )

    print(f"Pipeline complete. Shape: {df.shape}")
    print(f"Severity distribution:\n{df['severity_label'].value_counts()}")
    print(f"Risk distribution:\n{df['risk_flag'].value_counts()}")

    return df, le


if __name__ == "__main__":
    df = pd.read_csv("airline_reviews.csv")
    df_clean, label_encoder = preprocess_pipeline(df)
    df_clean.to_csv("data/airline_reviews_processed.csv", index=False)
    print("Saved processed data.")
