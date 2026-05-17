"""
Step 7: Streamlit Multi-Page Application
AI-Based Airline Complaint Severity Detection & Service Risk Classification System
Run: streamlit run app.py
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from wordcloud import WordCloud
from textblob import TextBlob

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Airline Complaint AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEVERITY_COLORS = {"Low": "#4CAF50", "Medium": "#FFC107", "High": "#FF5722", "Critical": "#B71C1C"}
ASPECT_COLS = [
    "Seat Comfort", "Cabin Staff Service", "Food & Beverages",
    "Ground Service", "Inflight Entertainment", "Wifi & Connectivity", "Value For Money",
]
UPGRADE_KEYWORDS = [
    "cancelled", "lost baggage", "refund denied", "unsafe",
    "rude staff", "never again", "stranded", "overbooking",
]
RISK_KEYWORDS = ["delay", "cancellation", "cancel", "overbooking", "overbook", "refund", "stranded"]

# ─────────────────────────────────────────────
# Model loading (cached)
# ─────────────────────────────────────────────

@st.cache_resource
def load_ml_severity_model():
    path = "outputs/models/ml/severity_tfidf_LogisticRegression.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_resource
def load_ml_risk_model():
    path = "outputs/models/ml/risk_LogisticRegression.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_resource
def load_transformer_severity():
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        path = "outputs/models/transformer/severity_distilbert-base-uncased"
        if os.path.exists(path):
            tok = AutoTokenizer.from_pretrained(path)
            mdl = AutoModelForSequenceClassification.from_pretrained(path)
            mdl.eval()
            return tok, mdl
    except Exception:
        pass
    return None, None


# ─────────────────────────────────────────────
# Preprocessing helpers (lightweight for inference)
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"[!?]{2,}", "!", text)
    text = re.sub(r"[^\w\s.,!?'-]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def rule_based_predict(text: str, overall_rating: float = None, aspect_ratings: dict = None):
    """Lightweight rule-based fallback when models aren't loaded."""
    text_lower = text.lower()
    poor_aspects = 0
    if aspect_ratings:
        poor_aspects = sum(1 for v in aspect_ratings.values() if v and v <= 2)

    if overall_rating and overall_rating <= 2:
        severity = "Critical"
    elif overall_rating and 3 <= overall_rating <= 4 or poor_aspects >= 2:
        severity = "High"
    elif overall_rating and 5 <= overall_rating <= 6:
        severity = "Medium"
    else:
        severity = "Low"

    if any(kw in text_lower for kw in UPGRADE_KEYWORDS):
        upgrade = {"Low": "Medium", "Medium": "High", "High": "Critical", "Critical": "Critical"}
        severity = upgrade[severity]

    risk = 1 if (
        (overall_rating and overall_rating <= 4)
        or poor_aspects >= 2
        or any(kw in text_lower for kw in RISK_KEYWORDS)
    ) else 0

    polarity = TextBlob(text).sentiment.polarity
    confidence = max(0.5, min(0.99, 0.7 + abs(polarity) * 0.3))
    return severity, risk, confidence, polarity


def highlight_keywords(text: str) -> str:
    """Return HTML with highlighted complaint phrases."""
    all_kw = UPGRADE_KEYWORDS + RISK_KEYWORDS
    highlighted = text
    for kw in all_kw:
        pattern = re.compile(re.escape(kw), re.IGNORECASE)
        highlighted = pattern.sub(
            f'<mark style="background-color:#FFEB3B;padding:2px 4px;border-radius:3px;">{kw}</mark>',
            highlighted,
        )
    return highlighted


def predict_with_ml(text: str, model_bundle, num_features=None):
    if model_bundle is None:
        return None, None
    try:
        vec = model_bundle["vectorizer"]
        clf = model_bundle["model"]
        X = vec.transform([clean_text(text)])
        if num_features is not None and hasattr(clf, "predict"):
            from scipy.sparse import hstack, csr_matrix
            X = hstack([X, csr_matrix(num_features)])
        pred = clf.predict(X)[0]
        if hasattr(clf, "predict_proba"):
            prob = clf.predict_proba(X)[0].max()
        elif hasattr(clf, "decision_function"):
            prob = 0.75
        else:
            prob = 0.75
        return pred, prob
    except Exception:
        return None, None


# ─────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────

page = st.sidebar.selectbox(
    "Navigation",
    ["🏠 Introduction", "📊 EDA Dashboard", "🔍 Severity & Risk Prediction"],
)

# ═══════════════════════════════════════════════════════
# PAGE 1 – Introduction
# ═══════════════════════════════════════════════════════

if page == "🏠 Introduction":
    st.title("✈️ AI-Based Airline Complaint Severity Detection")
    st.subheader("& Service Risk Classification System")

    st.markdown("""
    This application uses **Natural Language Processing (NLP)** and **Machine Learning** to 
    automatically analyze airline customer reviews and:
    - Classify complaint **severity** as *Low / Medium / High / Critical*
    - Flag reviews that represent **service risk** to the airline
    - Provide **explainable highlights** of key complaint phrases
    - Surface **aspect-level insights** across service dimensions
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.info("### Dataset Summary\n"
                "- Source: airlinequality.com\n"
                "- Fields: Airline, Rating, Review, Seat Comfort, Cabin Staff, Food & Beverages, "
                "Ground Service, Inflight Entertainment, WiFi, Value for Money, Recommended\n"
                "- Task: Multi-class severity + Binary risk classification")
    with col2:
        st.success("### Business Use Cases\n"
                   "✅ Airline Service Quality Monitoring\n\n"
                   "✅ Customer Experience & Retention Analytics\n\n"
                   "✅ Operational Risk & Reputation Management\n\n"
                   "✅ Aspect-Level Service Improvement Insights\n\n"
                   "✅ Decision Support for Airline Management")

    st.markdown("---")
    st.markdown("### Model Architecture")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("ML Baselines", "LR · SVM · NB · RF · XGB")
    col_b.metric("Deep Learning", "BiLSTM · CNN (Word2Vec)")
    col_c.metric("Transformers", "DistilBERT · BERT")


# ═══════════════════════════════════════════════════════
# PAGE 2 – EDA Dashboard
# ═══════════════════════════════════════════════════════

elif page == "📊 EDA Dashboard":
    st.title("📊 Exploratory Data Analysis Dashboard")

    uploaded = st.file_uploader("Upload processed airline reviews CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
    elif os.path.exists("data/airline_reviews_processed.csv"):
        df = pd.read_csv("data/airline_reviews_processed.csv")
        st.info("Loaded pre-processed dataset.")
    else:
        st.warning("Please upload a processed CSV file or run the preprocessing pipeline first.")
        st.stop()

    # Add sentiment if missing
    if "sentiment_polarity" not in df.columns:
        df["sentiment_polarity"] = df["full_review_text"].apply(
            lambda x: TextBlob(str(x)).sentiment.polarity
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Severity & Risk", "Text Analysis", "Sentiment", "Temporal"]
    )

    SEVERITY_ORDER = ["Low", "Medium", "High", "Critical"]

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Severity Distribution")
            counts = df["severity_label"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
            fig, ax = plt.subplots()
            ax.bar(counts.index, counts.values,
                   color=[SEVERITY_COLORS.get(s, "#999") for s in counts.index])
            ax.set_ylabel("Count")
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("Risk Distribution")
            risk_counts = df["risk_flag"].value_counts()
            labels = ["No Risk" if k == 0 else "Risk" for k in risk_counts.index]
            fig, ax = plt.subplots()
            ax.pie(risk_counts.values, labels=labels,
                   colors=["#4CAF50", "#B71C1C"], autopct="%1.1f%%")
            st.pyplot(fig)
            plt.close()

        if "Airline Name" in df.columns:
            st.subheader("Top Airlines by High/Critical Complaints")
            top_airlines = (
                df[df["severity_label"].isin(["High", "Critical"])]
                .groupby("Airline Name")
                .size()
                .nlargest(10)
            )
            fig, ax = plt.subplots(figsize=(10, 4))
            top_airlines.sort_values().plot(kind="barh", color="#B71C1C", ax=ax)
            st.pyplot(fig)
            plt.close()

    with tab2:
        st.subheader("Word Clouds by Severity")
        sev_pick = st.selectbox("Select Severity", SEVERITY_ORDER)
        texts = " ".join(df[df["severity_label"] == sev_pick]["full_review_text"].dropna())
        if texts:
            wc = WordCloud(width=800, height=300, background_color="white").generate(texts)
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)
            plt.close()

        st.subheader("Review Length Distribution per Severity")
        if "review_length" in df.columns:
            fig, ax = plt.subplots(figsize=(10, 4))
            for sev in SEVERITY_ORDER:
                data = df[df["severity_label"] == sev]["review_length"]
                ax.hist(data, bins=30, alpha=0.5, label=sev,
                        color=SEVERITY_COLORS.get(sev, "#999"))
            ax.legend()
            ax.set_xlabel("Word Count")
            st.pyplot(fig)
            plt.close()

    with tab3:
        st.subheader("Sentiment Polarity vs Severity")
        fig, ax = plt.subplots(figsize=(8, 4))
        df_plot = df[df["severity_label"].isin(SEVERITY_ORDER)]
        sns.boxplot(data=df_plot, x="severity_label", y="sentiment_polarity",
                    order=SEVERITY_ORDER, ax=ax,
                    palette={s: SEVERITY_COLORS[s] for s in SEVERITY_ORDER})
        st.pyplot(fig)
        plt.close()

        st.subheader("Aspect Rating Heatmap")
        aspect_avgs = df[ASPECT_COLS].mean().dropna()
        fig, ax = plt.subplots(figsize=(10, 2))
        sns.heatmap(aspect_avgs.values.reshape(1, -1),
                    annot=True, fmt=".2f", xticklabels=aspect_avgs.index,
                    yticklabels=["Avg Rating"], cmap="RdYlGn", vmin=1, vmax=5, ax=ax)
        st.pyplot(fig)
        plt.close()

    with tab4:
        if "Review Date" in df.columns:
            st.subheader("Monthly Complaint Volume Trend")
            df_t = df.copy()
            df_t["Review Date"] = pd.to_datetime(df_t["Review Date"], errors="coerce")
            df_t = df_t.dropna(subset=["Review Date"])
            df_t["YearMonth"] = df_t["Review Date"].dt.to_period("M")
            monthly = df_t.groupby("YearMonth").size()
            fig, ax = plt.subplots(figsize=(12, 4))
            monthly.plot(kind="line", ax=ax, color="#2196F3")
            ax.set_xlabel("Month")
            ax.set_ylabel("Reviews")
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()
        else:
            st.info("No 'Review Date' column found for temporal analysis.")


# ═══════════════════════════════════════════════════════
# PAGE 3 – Severity & Risk Prediction
# ═══════════════════════════════════════════════════════

elif page == "🔍 Severity & Risk Prediction":
    st.title("🔍 Severity & Risk Prediction")

    # Load models
    sev_bundle = load_ml_severity_model()
    risk_bundle = load_ml_risk_model()

    label_map = {0: "Critical", 1: "High", 2: "Low", 3: "Medium"}  # LabelEncoder alphabetical

    input_mode = st.radio("Input mode", ["Single Review", "Bulk CSV Upload"])

    # ── Single Review ──
    if input_mode == "Single Review":
        st.subheader("Enter Review Details")
        col1, col2 = st.columns([2, 1])
        with col1:
            title = st.text_input("Review Title", "Terrible experience on long-haul flight")
            review = st.text_area(
                "Review Text",
                "The flight was delayed for 3 hours without any explanation. "
                "Staff were rude and unhelpful. Baggage was lost and refund denied. "
                "Never flying with this airline again.",
                height=150,
            )
        with col2:
            overall_rating = st.slider("Overall Rating", 1, 10, 2)
            seat_comfort = st.slider("Seat Comfort", 1, 5, 2)
            cabin_staff = st.slider("Cabin Staff Service", 1, 5, 1)
            food_bev = st.slider("Food & Beverages", 1, 5, 2)
            ground_svc = st.slider("Ground Service", 1, 5, 1)
            value = st.slider("Value For Money", 1, 5, 1)
            recommended = st.selectbox("Recommended?", ["no", "yes"])

        if st.button("🚀 Predict", use_container_width=True):
            full_text = title + " " + review
            aspect_ratings = {
                "Seat Comfort": seat_comfort,
                "Cabin Staff Service": cabin_staff,
                "Food & Beverages": food_bev,
                "Ground Service": ground_svc,
                "Value For Money": value,
            }

            # ML model prediction
            sev_pred_id, sev_conf = predict_with_ml(full_text, sev_bundle)
            risk_pred_id, risk_conf = predict_with_ml(full_text, risk_bundle)

            # Fallback to rule-based
            sev_rule, risk_rule, conf_rule, polarity = rule_based_predict(
                full_text, overall_rating, aspect_ratings
            )
            severity = label_map.get(sev_pred_id, sev_rule) if sev_pred_id is not None else sev_rule
            risk_flag = risk_pred_id if risk_pred_id is not None else risk_rule
            confidence = sev_conf if sev_conf else conf_rule

            # ── Display results ──
            st.markdown("---")
            col_a, col_b, col_c = st.columns(3)
            col_a.markdown(
                f"<div style='background:{SEVERITY_COLORS[severity]};padding:20px;"
                f"border-radius:10px;text-align:center;'>"
                f"<h2 style='color:white;margin:0'>⚠️ {severity}</h2>"
                f"<p style='color:white'>Severity Level</p></div>",
                unsafe_allow_html=True,
            )
            risk_color = "#B71C1C" if risk_flag == 1 else "#4CAF50"
            risk_label = "🚨 RISK" if risk_flag == 1 else "✅ NO RISK"
            col_b.markdown(
                f"<div style='background:{risk_color};padding:20px;"
                f"border-radius:10px;text-align:center;'>"
                f"<h2 style='color:white;margin:0'>{risk_label}</h2>"
                f"<p style='color:white'>Service Risk Flag</p></div>",
                unsafe_allow_html=True,
            )
            sentiment_label = "Positive" if polarity > 0.05 else ("Negative" if polarity < -0.05 else "Neutral")
            col_c.metric("Sentiment", sentiment_label, f"Polarity: {polarity:.2f}")

            st.markdown(f"**Model Confidence:** {confidence:.1%}")

            st.subheader("Highlighted Complaint Phrases")
            st.markdown(highlight_keywords(full_text), unsafe_allow_html=True)

            # Aspect chart
            st.subheader("Aspect Ratings")
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.barh(list(aspect_ratings.keys()), list(aspect_ratings.values()),
                    color=["#F44336" if v <= 2 else "#FF9800" if v == 3 else "#4CAF50"
                           for v in aspect_ratings.values()])
            ax.set_xlim(0, 5)
            ax.axvline(2.5, color="gray", linestyle="--", alpha=0.5)
            st.pyplot(fig)
            plt.close()

    # ── Bulk CSV ──
    else:
        st.subheader("Upload CSV for Bulk Prediction")
        st.info("CSV should have at least a 'Review' column. Optional: 'Review Title', 'Overall Rating'.")
        csv_file = st.file_uploader("Upload CSV", type=["csv"])
        if csv_file:
            bulk_df = pd.read_csv(csv_file)
            st.write(f"Loaded {len(bulk_df)} rows. Preview:")
            st.dataframe(bulk_df.head())

            if st.button("🚀 Run Bulk Prediction"):
                results = []
                with st.spinner("Predicting..."):
                    for _, row in bulk_df.iterrows():
                        review_text = str(row.get("Review", ""))
                        title_text = str(row.get("Review Title", ""))
                        full_text = title_text + " " + review_text
                        overall = float(row.get("Overall Rating", 5)) if "Overall Rating" in row else None

                        sev, risk, conf, polarity = rule_based_predict(full_text, overall)
                        results.append({
                            "Review": review_text[:100] + "...",
                            "Predicted Severity": sev,
                            "Risk Flag": "Risk" if risk else "No Risk",
                            "Sentiment Polarity": round(polarity, 3),
                            "Confidence": f"{conf:.1%}",
                        })

                results_df = pd.DataFrame(results)
                st.dataframe(results_df)

                # Summary
                st.subheader("Prediction Summary")
                col1, col2 = st.columns(2)
                with col1:
                    sev_counts = results_df["Predicted Severity"].value_counts()
                    fig, ax = plt.subplots()
                    ax.bar(sev_counts.index, sev_counts.values,
                           color=[SEVERITY_COLORS.get(s, "#999") for s in sev_counts.index])
                    ax.set_title("Severity Distribution")
                    st.pyplot(fig)
                    plt.close()
                with col2:
                    risk_counts = results_df["Risk Flag"].value_counts()
                    fig, ax = plt.subplots()
                    ax.pie(risk_counts.values, labels=risk_counts.index,
                           colors=["#4CAF50", "#B71C1C"], autopct="%1.1f%%")
                    ax.set_title("Risk Distribution")
                    st.pyplot(fig)
                    plt.close()

                # Download
                csv_out = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    csv_out,
                    "airline_predictions.csv",
                    "text/csv",
                )
