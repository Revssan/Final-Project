"""
Step 5.1 & 5.2 - Traditional ML Baselines
Exact columns: Airline Name, Overall_Rating, Seat Comfort, Cabin Staff Service,
               Food & Beverages, Ground Service, Inflight Entertainment,
               Wifi & Connectivity, Value For Money, Recommended
"""

import seaborn as sns
import matplotlib.pyplot as plt
import os
import pickle
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

import matplotlib
matplotlib.use("Agg")

# Exact column names
RATING_COL = "Overall_Rating"
ASPECT_COLS = [
    "Seat Comfort", "Cabin Staff Service", "Food & Beverages",
    "Ground Service", "Inflight Entertainment",
    "Wifi & Connectivity", "Value For Money",
]

SAVE_DIR = "outputs/models/ml"
os.makedirs(SAVE_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Feature builders
# ─────────────────────────────────────────────

def build_text_features(X_train_text, X_test_text, method="tfidf"):
    if method == "bow":
        vec = CountVectorizer(max_features=30000, ngram_range=(1, 2))
    else:
        vec = TfidfVectorizer(max_features=30000,
                              ngram_range=(1, 2), sublinear_tf=True)
    X_tr = vec.fit_transform(X_train_text)
    X_te = vec.transform(X_test_text)
    return X_tr, X_te, vec


def build_numeric_features(df_train, df_test):
    num_cols = [RATING_COL, "review_length", "keyword_count"] + ASPECT_COLS
    num_cols = [c for c in num_cols if c in df_train.columns]
    scaler = MinMaxScaler()
    tr = scaler.fit_transform(df_train[num_cols].fillna(0))
    te = scaler.transform(df_test[num_cols].fillna(0))
    return csr_matrix(tr), csr_matrix(te), scaler, num_cols


def combine_features(text_feat, num_feat):
    return hstack([text_feat, num_feat])


# ─────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────

def evaluate_classification(y_true, y_pred, label_names=None):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Macro P  : {prec:.4f}  R: {rec:.4f}  F1: {f1:.4f}")
    print(classification_report(y_true, y_pred,
          target_names=label_names, zero_division=0))
    return {"accuracy": acc, "macro_precision": prec, "macro_recall": rec, "macro_f1": f1}


def plot_confusion_matrix(y_true, y_pred, label_names, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names)
    plt.title(title)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, fname), dpi=150)
    plt.close()


# ─────────────────────────────────────────────
# 5.1 Severity Classification
# ─────────────────────────────────────────────

SEVERITY_MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
    "LinearSVM":          LinearSVC(max_iter=2000, class_weight="balanced", C=1.0),
    "MultinomialNB":      MultinomialNB(alpha=0.1),
}


def train_severity_ml(df, label_names):
    print("\n" + "=" * 60)
    print("TASK 5.1 - Severity Classification (ML Baselines)")
    print("=" * 60)

    X_tr_txt, X_te_txt, df_tr, df_te = train_test_split(
        df["full_review_text"], df,
        test_size=0.2, random_state=42, stratify=df["severity_id"]
    )
    y_tr = df_tr["severity_id"]
    y_te = df_te["severity_id"]

    results = {}
    for feat_method in ["bow", "tfidf"]:
        print(f"\n-- Feature: {feat_method.upper()} --")
        txt_tr, txt_te, vec = build_text_features(
            X_tr_txt, X_te_txt, feat_method)
        num_tr, num_te, scaler, num_cols = build_numeric_features(df_tr, df_te)
        X_train = combine_features(txt_tr, num_tr)
        X_test = combine_features(txt_te, num_te)

        for name, clf in SEVERITY_MODELS.items():
            print(f"\n  Model: {name}")
            # MNB needs non-negative, text only
            if isinstance(clf, MultinomialNB):
                clf.fit(txt_tr, y_tr)
                y_pred = clf.predict(txt_te)
            else:
                clf.fit(X_train, y_tr)
                y_pred = clf.predict(X_test)

            metrics = evaluate_classification(y_te, y_pred, label_names)
            plot_confusion_matrix(
                y_te, y_pred, label_names,
                f"{name} ({feat_method}) - Severity",
                f"severity_{name}_{feat_method}_cm.png",
            )
            key = f"{feat_method}_{name}"
            results[key] = {
                "model": clf, "vectorizer": vec, "scaler": scaler,
                "metrics": metrics, "feature_method": feat_method,
            }
            with open(os.path.join(SAVE_DIR, f"severity_{key}.pkl"), "wb") as f:
                pickle.dump({"model": clf, "vectorizer": vec,
                             "scaler": scaler, "num_cols": num_cols}, f)

    return results


# ─────────────────────────────────────────────
# 5.2 Risk Classification
# ─────────────────────────────────────────────

def train_risk_ml(df):
    print("\n" + "=" * 60)
    print("TASK 5.2 - Service Risk Classification (ML Baselines)")
    print("=" * 60)

    risk_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42),
    }

    try:
        from xgboost import XGBClassifier
        pos = (df["risk_flag"] == 1).sum()
        neg = (df["risk_flag"] == 0).sum()
        risk_models["XGBoost"] = XGBClassifier(
            n_estimators=200, eval_metric="logloss",
            scale_pos_weight=neg / pos, random_state=42,
        )
        print("  XGBoost loaded.")
    except ImportError:
        print("  XGBoost not installed - skipping.")

    X_tr_txt, X_te_txt, df_tr, df_te = train_test_split(
        df["full_review_text"], df,
        test_size=0.2, random_state=42, stratify=df["risk_flag"]
    )
    y_tr = df_tr["risk_flag"]
    y_te = df_te["risk_flag"]

    txt_tr, txt_te, vec = build_text_features(X_tr_txt, X_te_txt, "tfidf")
    num_tr, num_te, scaler, num_cols = build_numeric_features(df_tr, df_te)
    X_train = combine_features(txt_tr, num_tr)
    X_test = combine_features(txt_te, num_te)

    results = {}
    for name, clf in risk_models.items():
        print(f"\n  Model: {name}")
        clf.fit(X_train, y_tr)
        y_pred = clf.predict(X_test)

        if hasattr(clf, "predict_proba"):
            y_prob = clf.predict_proba(X_test)[:, 1]
        elif hasattr(clf, "decision_function"):
            y_prob = clf.decision_function(X_test)
        else:
            y_prob = y_pred

        auc = roc_auc_score(y_te, y_prob)
        pr_auc = average_precision_score(y_te, y_prob)
        _, rec, f1, _ = precision_recall_fscore_support(
            y_te, y_pred, average="binary", zero_division=0)
        print(
            f"  ROC-AUC={auc:.4f}  PR-AUC={pr_auc:.4f}  Recall(Risk)={rec:.4f}")

        results[name] = {"model": clf, "roc_auc": auc,
                         "pr_auc": pr_auc, "recall": rec, "f1": f1}
        with open(os.path.join(SAVE_DIR, f"risk_{name}.pkl"), "wb") as f:
            pickle.dump({"model": clf, "vectorizer": vec,
                         "scaler": scaler, "num_cols": num_cols}, f)

    return results, vec, scaler


# ─────────────────────────────────────────────
# Comparison table
# ─────────────────────────────────────────────

def build_comparison_table(severity_results, risk_results):
    rows = []
    for key, val in severity_results.items():
        m = val["metrics"]
        rows.append({
            "Task": "Severity", "Model": key,
            "Feature": val["feature_method"].upper(),
            "Accuracy": round(m["accuracy"], 4),
            "Macro F1": round(m["macro_f1"], 4),
            "ROC-AUC": "---",
        })
    for name, val in risk_results.items():
        rows.append({
            "Task": "Risk", "Model": name, "Feature": "TF-IDF",
            "Accuracy": "---",
            "Macro F1": round(val["f1"], 4),
            "ROC-AUC": round(val["roc_auc"], 4),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(
        SAVE_DIR, "ml_comparison_table.csv"), index=False)
    print("\nML comparison table saved.")
    return table


if __name__ == "__main__":
    from data_preprocessing import preprocess_pipeline
    df = pd.read_csv("airline_reviews.csv")
    df, le = preprocess_pipeline(df)
    label_names = list(le.classes_)
    sev_results = train_severity_ml(df, label_names)
    risk_results, _, _ = train_risk_ml(df)
    table = build_comparison_table(sev_results, risk_results)
    print(table.to_string(index=False))
