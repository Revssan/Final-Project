"""
Step 4: Exploratory Data Analysis (EDA)
Exact columns: Airline Name, Overall_Rating, Review_Title, Review Date,
               Verified, Review, Aircraft, Type Of Traveller, Seat Type,
               Route, Date Flown, Seat Comfort, Cabin Staff Service,
               Food & Beverages, Ground Service, Inflight Entertainment,
               Wifi & Connectivity, Value For Money, Recommended
"""

import os
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")


SEVERITY_ORDER = ["Low", "Medium", "High", "Critical"]
SEVERITY_PALETTE = {
    "Low": "#4CAF50", "Medium": "#FFC107",
    "High": "#FF5722", "Critical": "#B71C1C"
}

# Exact column names from CSV
RATING_COL = "Overall_Rating"
AIRLINE_COL = "Airline Name"
DATE_COL = "Review Date"
REC_COL = "Recommended"
ASPECT_COLS = [
    "Seat Comfort", "Cabin Staff Service", "Food & Beverages",
    "Ground Service", "Inflight Entertainment",
    "Wifi & Connectivity", "Value For Money",
]

SAVE_DIR = "outputs/eda"
os.makedirs(SAVE_DIR, exist_ok=True)


def save_fig(name):
    path = os.path.join(SAVE_DIR, name + ".png")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ─────────────────────────────────────────────
# Severity & Risk plots
# ─────────────────────────────────────────────

def plot_severity_distribution(df):
    counts = df["severity_label"].value_counts().reindex(
        SEVERITY_ORDER, fill_value=0)
    plt.figure(figsize=(8, 5))
    bars = plt.bar(counts.index, counts.values,
                   color=[SEVERITY_PALETTE[s] for s in counts.index], edgecolor="black")
    for bar, val in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 5, str(val), ha="center", fontsize=11, fontweight="bold")
    plt.title("Complaint Severity Distribution", fontsize=14)
    plt.xlabel("Severity Level")
    plt.ylabel("Count")
    save_fig("severity_distribution")


def plot_risk_distribution(df):
    counts = df["risk_flag"].value_counts()
    labels = ["No Risk" if k == 0 else "Risk" for k in counts.index]
    plt.figure(figsize=(6, 5))
    plt.bar(labels, counts.values, color=[
            "#4CAF50", "#B71C1C"], edgecolor="black")
    plt.title("Service Risk Distribution", fontsize=14)
    plt.xlabel("Risk Class")
    plt.ylabel("Count")
    save_fig("risk_distribution")


def plot_severity_by_airline(df, top_n=10):
    if AIRLINE_COL not in df.columns:
        print(f"  [SKIP] '{AIRLINE_COL}' column not found.")
        return
    pivot = (
        df[df["severity_label"].isin(["High", "Critical"])]
        .groupby(AIRLINE_COL)["severity_label"]
        .count()
        .nlargest(top_n)
    )
    if pivot.empty:
        print("  [SKIP] No High/Critical rows to plot.")
        return
    plt.figure(figsize=(12, 6))
    pivot.plot(kind="barh", color="#B71C1C")
    plt.title(f"Top {top_n} Airlines by High/Critical Complaints", fontsize=14)
    plt.xlabel("Count")
    save_fig("severity_by_airline")


def plot_review_length_per_severity(df):
    if "review_length" not in df.columns:
        print("  [SKIP] review_length column missing.")
        return
    plt.figure(figsize=(9, 5))
    for sev in SEVERITY_ORDER:
        data = df[df["severity_label"] == sev]["review_length"]
        plt.hist(data, bins=30, alpha=0.5, label=sev,
                 color=SEVERITY_PALETTE[sev])
    plt.title("Review Length Distribution per Severity Level", fontsize=14)
    plt.xlabel("Word Count")
    plt.ylabel("Frequency")
    plt.legend()
    save_fig("review_length_per_severity")


def plot_rating_vs_severity(df):
    if RATING_COL not in df.columns:
        print(f"  [SKIP] '{RATING_COL}' not found.")
        return
    df_plot = df[df["severity_label"].isin(SEVERITY_ORDER)].copy()
    df_plot[RATING_COL] = pd.to_numeric(df_plot[RATING_COL], errors="coerce")
    df_plot = df_plot.dropna(subset=[RATING_COL])
    if df_plot.empty:
        print("  [SKIP] No valid rating data.")
        return
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df_plot, x="severity_label", y=RATING_COL,
                order=SEVERITY_ORDER, palette=SEVERITY_PALETTE)
    plt.title(f"{RATING_COL} vs Severity Level", fontsize=14)
    save_fig("rating_vs_severity_boxplot")


def plot_recommended_vs_severity(df):
    if REC_COL not in df.columns:
        print(f"  [SKIP] '{REC_COL}' not found.")
        return
    pivot = (
        df.groupby(["severity_label", REC_COL])
        .size()
        .unstack(fill_value=0)
        .reindex(SEVERITY_ORDER, fill_value=0)
    )
    pivot.plot(kind="bar", stacked=True, figsize=(9, 5))
    plt.title("Recommended vs Severity Level", fontsize=14)
    plt.xlabel("Severity Level")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.legend(title="Recommended")
    save_fig("recommended_vs_severity")


def plot_traveller_type_vs_severity(df):
    trav_col = "Type Of Traveller"
    if trav_col not in df.columns:
        print(f"  [SKIP] '{trav_col}' not found.")
        return
    pivot = (
        df.groupby([trav_col, "severity_label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SEVERITY_ORDER, fill_value=0)
    )
    pivot.plot(kind="bar", figsize=(10, 5),
               color=[SEVERITY_PALETTE[s] for s in SEVERITY_ORDER])
    plt.title("Traveller Type vs Severity", fontsize=14)
    plt.xlabel("Type Of Traveller")
    plt.ylabel("Count")
    plt.xticks(rotation=30)
    plt.legend(title="Severity")
    save_fig("traveller_type_vs_severity")


def plot_seat_type_vs_severity(df):
    seat_col = "Seat Type"
    if seat_col not in df.columns:
        print(f"  [SKIP] '{seat_col}' not found.")
        return
    pivot = (
        df.groupby([seat_col, "severity_label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SEVERITY_ORDER, fill_value=0)
    )
    pivot.plot(kind="bar", figsize=(10, 5),
               color=[SEVERITY_PALETTE[s] for s in SEVERITY_ORDER])
    plt.title("Seat Type vs Severity", fontsize=14)
    plt.xlabel("Seat Type")
    plt.ylabel("Count")
    plt.xticks(rotation=30)
    plt.legend(title="Severity")
    save_fig("seat_type_vs_severity")


def plot_aspect_heatmap(df):
    available = [c for c in ASPECT_COLS if c in df.columns]
    if not available:
        print("  [SKIP] No aspect columns found for heatmap.")
        return
    avg = df.groupby("severity_label")[
        available].mean().reindex(SEVERITY_ORDER)
    plt.figure(figsize=(12, 4))
    sns.heatmap(avg, annot=True, fmt=".2f", cmap="RdYlGn",
                vmin=1, vmax=5, linewidths=0.5)
    plt.title("Average Aspect Ratings by Severity Level", fontsize=14)
    plt.ylabel("Severity")
    plt.xticks(rotation=30, ha="right")
    save_fig("aspect_heatmap")


# ─────────────────────────────────────────────
# Text EDA
# ─────────────────────────────────────────────

def plot_review_length_distribution(df):
    if "review_length" not in df.columns or "full_review_text" not in df.columns:
        print("  [SKIP] review_length or full_review_text missing.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["review_length"], bins=40,
                 color="#2196F3", edgecolor="black")
    axes[0].set_title("Review Length (Words)")
    axes[0].set_xlabel("Word Count")
    char_lengths = df["full_review_text"].apply(len)
    axes[1].hist(char_lengths, bins=40, color="#FF9800", edgecolor="black")
    axes[1].set_title("Review Length (Characters)")
    axes[1].set_xlabel("Character Count")
    plt.suptitle("Review Length Distribution", fontsize=14)
    save_fig("review_length_distribution")


def plot_wordclouds(df):
    if "full_review_text" not in df.columns:
        print("  [SKIP] full_review_text missing for word clouds.")
        return
    for sev in ["Low", "Critical"]:
        texts = df[df["severity_label"] == sev]["full_review_text"]
        if texts.empty:
            continue
        text = " ".join(texts.dropna().astype(str)).strip()
        if not text:
            continue
        wc = WordCloud(width=800, height=400, background_color="white",
                       colormap="RdYlGn" if sev == "Low" else "Reds",
                       max_words=100).generate(text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Word Cloud - {sev} Severity", fontsize=14)
        save_fig(f"wordcloud_{sev.lower()}")


def plot_top_tfidf_keywords(df, top_n=15):
    if "full_review_text" not in df.columns:
        print("  [SKIP] full_review_text missing for TF-IDF plot.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    for idx, sev in enumerate(SEVERITY_ORDER):
        texts = df[df["severity_label"] ==
                   sev]["full_review_text"].dropna().tolist()
        if len(texts) < 5:
            axes[idx].set_title(f"Top Keywords - {sev} (not enough data)")
            continue
        try:
            tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
            X = tfidf.fit_transform(texts)
            scores = X.mean(axis=0).A1
            vocab = tfidf.get_feature_names_out()
            top_idx = scores.argsort()[-top_n:][::-1]
            top_words = [vocab[i] for i in top_idx]
            top_scores = [scores[i] for i in top_idx]
            axes[idx].barh(top_words[::-1], top_scores[::-1],
                           color=SEVERITY_PALETTE[sev])
            axes[idx].set_title(f"Top Keywords - {sev}", fontsize=12)
            axes[idx].set_xlabel("Mean TF-IDF Score")
        except Exception as e:
            axes[idx].set_title(f"Top Keywords - {sev} (error)")
            print(f"  [WARN] TF-IDF failed for {sev}: {e}")
    plt.suptitle("Top TF-IDF Keywords per Severity Level", fontsize=14)
    save_fig("top_tfidf_keywords")


# ─────────────────────────────────────────────
# Sentiment EDA
# ─────────────────────────────────────────────

def add_sentiment(df):
    if "full_review_text" not in df.columns:
        df["sentiment_polarity"] = 0.0
        return df
    df = df.copy()
    df["sentiment_polarity"] = df["full_review_text"].apply(
        lambda x: TextBlob(str(x)).sentiment.polarity
    )
    return df


def plot_sentiment_distribution(df):
    if "sentiment_polarity" not in df.columns:
        return
    plt.figure(figsize=(9, 5))
    plt.hist(df["sentiment_polarity"], bins=50,
             color="#673AB7", edgecolor="black", alpha=0.8)
    plt.title("Sentiment Polarity Distribution", fontsize=14)
    plt.xlabel("Polarity (-1 Negative to +1 Positive)")
    plt.ylabel("Count")
    save_fig("sentiment_distribution")


def plot_sentiment_vs_severity(df):
    if "sentiment_polarity" not in df.columns:
        return
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="severity_label", y="sentiment_polarity",
                order=SEVERITY_ORDER, palette=SEVERITY_PALETTE)
    plt.title("Sentiment Polarity vs Severity Level", fontsize=14)
    save_fig("sentiment_vs_severity")


def plot_sentiment_vs_recommended(df):
    if REC_COL not in df.columns or "sentiment_polarity" not in df.columns:
        return
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x=REC_COL, y="sentiment_polarity")
    plt.title("Sentiment Polarity: Recommended vs Not Recommended", fontsize=14)
    save_fig("sentiment_vs_recommended")


# ─────────────────────────────────────────────
# Temporal EDA
# ─────────────────────────────────────────────

def plot_temporal_trends(df):
    if DATE_COL not in df.columns:
        print(f"  [SKIP] '{DATE_COL}' not found.")
        return
    df = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL])
    if df.empty:
        print("  [SKIP] No valid dates found.")
        return
    df["YearMonth"] = df[DATE_COL].dt.to_period("M")
    monthly = df.groupby("YearMonth").size()

    plt.figure(figsize=(14, 5))
    monthly.plot(kind="line", color="#2196F3", linewidth=2)
    plt.title("Monthly Complaint Volume Trend", fontsize=14)
    plt.xlabel("Year-Month")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=45)
    save_fig("monthly_complaint_trend")

    critical = df[df["severity_label"] ==
                  "Critical"].groupby("YearMonth").size()
    if not critical.empty:
        plt.figure(figsize=(14, 5))
        critical.plot(kind="line", color="#B71C1C", linewidth=2)
        plt.title("Monthly Critical Severity Trend", fontsize=14)
        plt.xlabel("Year-Month")
        plt.ylabel("Critical Complaint Count")
        plt.xticks(rotation=45)
        save_fig("critical_severity_trend")


# ─────────────────────────────────────────────
# Master EDA runner
# ─────────────────────────────────────────────

def run_full_eda(df):
    print("Running EDA ...")
    df = add_sentiment(df)

    plot_severity_distribution(df)
    plot_risk_distribution(df)
    plot_severity_by_airline(df)
    plot_review_length_per_severity(df)
    plot_rating_vs_severity(df)
    plot_recommended_vs_severity(df)
    plot_traveller_type_vs_severity(df)
    plot_seat_type_vs_severity(df)
    plot_aspect_heatmap(df)

    plot_review_length_distribution(df)
    plot_wordclouds(df)
    plot_top_tfidf_keywords(df)

    plot_sentiment_distribution(df)
    plot_sentiment_vs_severity(df)
    plot_sentiment_vs_recommended(df)

    plot_temporal_trends(df)

    print("EDA complete. All plots saved to outputs/eda/")
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/airline_reviews_processed.csv")
    run_full_eda(df)
