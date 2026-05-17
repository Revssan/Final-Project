# ✈️ AI-Based Airline Complaint Severity Detection & Service Risk Classification

## Project Structure

```
airline_nlp/
├── data/                          # Raw & processed datasets
│   └── airline_reviews.csv        # Download from Google Drive (see below)
├── src/
│   ├── data_preprocessing.py      # Steps 1–3: Cleaning, labels, features
│   ├── eda.py                     # Step 4: All EDA visualisations
│   ├── ml_models.py               # Step 5.1/5.2 [1]: ML baselines
│   ├── dl_models.py               # Step 5.1/5.2 [2]: BiLSTM / CNN
│   ├── transformer_models.py      # Step 5.1/5.2 [3]: DistilBERT / BERT
│   └── aws_utils.py               # Step 8: S3, RDS, EC2 deployment
├── outputs/
│   ├── eda/                       # EDA plots (PNG)
│   └── models/
│       ├── ml/                    # Pickled ML models
│       ├── dl/                    # PyTorch DL model checkpoints
│       └── transformer/           # HuggingFace model directories
├── app.py                         # Streamlit multi-page application
├── train_pipeline.py              # Master training orchestrator
└── requirements.txt
```

## Dataset

Download from:  
https://drive.google.com/file/d/1scdaEHjbwl6EsjEYM5n_qHMkX54kHsDK/

Place as `data/airline_reviews.csv`.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m textblob.download_corpora
```

## Run Training Pipeline

```bash
python train_pipeline.py
```

This runs all 6 steps in order:
1. Data loading & validation  
2. Cleaning, feature engineering, label construction  
3. EDA (saves plots to `outputs/eda/`)  
4. ML baseline training (LR, SVM, NB, RF, XGB)  
5. Deep Learning training (BiLSTM, CNN with Word2Vec)  
6. Transformer fine-tuning (DistilBERT, BERT)

## Launch the App

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501`

## Severity Label Rules

| Severity | Criteria |
|----------|----------|
| Critical | Overall Rating ≤ 2, OR no recommendation + strong complaint language |
| High     | Rating 3–4, OR ≥2 aspect ratings ≤ 2 |
| Medium   | Rating 5–6 |
| Low      | Rating ≥ 7 and Recommended = yes |

**Upgrade triggers:** cancelled, lost baggage, refund denied, unsafe, rude staff, never again

## Risk Flag Rules

`risk_flag = 1` if:
- Recommended = "no", OR
- Overall Rating ≤ 4, OR
- ≥2 aspect ratings ≤ 2, OR
- Keywords: delay, cancellation, overbooking, refund, stranded

## AWS Deployment

### S3 – Model Storage
```python
from src.aws_utils import upload_all_models
upload_all_models()  # Uploads all trained models to S3
```

### RDS – Inference Logging
```python
from src.aws_utils import init_db, log_inference
init_db()  # Creates inference_logs table
log_inference(airline_name="Airline X", review_snippet="...", 
              model_family="ML", model_name="LogisticRegression",
              severity_pred="High", severity_conf=0.87,
              risk_pred=1, risk_conf=0.91, sentiment=-0.6)
```

### EC2 – Startup
See `src/aws_utils.py` for the full EC2 user-data startup script.

Required environment variables:
- `AWS_REGION`, `S3_BUCKET`
- `RDS_HOST`, `RDS_PORT`, `RDS_DB`, `RDS_USER`, `RDS_PASSWORD`

## Model Evaluation

| Family | Task | Key Metric |
|--------|------|-----------|
| ML (TF-IDF + LR) | Severity | Macro F1 |
| ML (TF-IDF + LR) | Risk | ROC-AUC + Recall(Risk) |
| DL (BiLSTM) | Severity | Macro F1 |
| DL (BiLSTM) | Risk | Recall(Risk) |
| DistilBERT | Severity | Macro F1 |
| DistilBERT | Risk | Recall(Risk), PR-AUC |

Critical severity recall and Risk class recall are the most important metrics.

## Tech Stack

Python · scikit-learn · PyTorch · HuggingFace Transformers · Gensim  
Streamlit · Matplotlib · Seaborn · WordCloud · TextBlob  
AWS EC2 · AWS S3 · AWS RDS · SQLAlchemy · boto3
