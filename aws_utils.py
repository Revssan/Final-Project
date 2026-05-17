"""
Step 8: AWS Deployment Utilities
- S3: upload/download trained model artifacts
- RDS: log inference activity
- EC2: startup script reference
"""

import os
import io
import pickle
import datetime
import logging
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from sqlalchemy import create_engine, text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Config (pulled from environment variables ONLY)
# ─────────────────────────────────────────────

AWS_REGION         = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET          = os.getenv("S3_BUCKET", "airline-nlp-artifacts")
RDS_HOST           = os.getenv("RDS_HOST", "")
RDS_PORT           = os.getenv("RDS_PORT", "5432")
RDS_DB             = os.getenv("RDS_DB", "airline_nlp")
RDS_USER           = os.getenv("RDS_USER", "")
RDS_PASSWORD       = os.getenv("RDS_PASSWORD", "")

S3_PREFIX_MAP = {
    "severity_ml":          "airline-nlp/models/severity/ml/",
    "severity_dl":          "airline-nlp/models/severity/dl/",
    "severity_transformer": "airline-nlp/models/severity/transformer/",
    "risk_ml":              "airline-nlp/models/risk/ml/",
    "risk_dl":              "airline-nlp/models/risk/dl/",
    "risk_transformer":     "airline-nlp/models/risk/transformer/",
    "preprocessing":        "airline-nlp/preprocessing/",
}


# ─────────────────────────────────────────────
# S3 Utilities
# ─────────────────────────────────────────────

def get_s3_client():
    """Return boto3 S3 client (uses IAM role when on EC2)."""
    return boto3.client("s3", region_name=AWS_REGION)


def upload_file_to_s3(local_path: str, s3_key: str) -> bool:
    """Upload a single file to S3."""
    s3 = get_s3_client()
    try:
        s3.upload_file(local_path, S3_BUCKET, s3_key)
        logger.info(f"Uploaded {local_path} → s3://{S3_BUCKET}/{s3_key}")
        return True
    except ClientError as e:
        logger.error(f"S3 upload failed: {e}")
        return False


def download_file_from_s3(s3_key: str, local_path: str) -> bool:
    """Download a single file from S3."""
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    s3 = get_s3_client()
    try:
        s3.download_file(S3_BUCKET, s3_key, local_path)
        logger.info(f"Downloaded s3://{S3_BUCKET}/{s3_key} → {local_path}")
        return True
    except ClientError as e:
        logger.error(f"S3 download failed: {e}")
        return False


def upload_model_directory(local_dir: str, model_type: str):
    """Upload all files in a local model directory to the correct S3 prefix."""
    prefix = S3_PREFIX_MAP.get(model_type, f"airline-nlp/{model_type}/")
    for fp in Path(local_dir).glob("**/*"):
        if fp.is_file():
            relative = fp.relative_to(local_dir)
            s3_key = prefix + str(relative).replace("\\", "/")
            upload_file_to_s3(str(fp), s3_key)


def download_model_directory(model_type: str, local_dir: str):
    """Download all model files from S3 prefix to local directory."""
    prefix = S3_PREFIX_MAP.get(model_type, f"airline-nlp/{model_type}/")
    s3 = get_s3_client()
    try:
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                relative = key[len(prefix):]
                local_path = os.path.join(local_dir, relative)
                download_file_from_s3(key, local_path)
    except ClientError as e:
        logger.error(f"Failed to list S3 objects: {e}")


def load_pickle_from_s3(s3_key: str):
    """Load a pickled object directly from S3 into memory."""
    s3 = get_s3_client()
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=s3_key)
        return pickle.loads(obj["Body"].read())
    except ClientError as e:
        logger.error(f"Failed to load pickle from S3: {e}")
        return None


# ─────────────────────────────────────────────
# Upload all trained models after training
# ─────────────────────────────────────────────

def upload_all_models():
    upload_model_directory("outputs/models/ml",          "severity_ml")
    upload_model_directory("outputs/models/ml",          "risk_ml")
    upload_model_directory("outputs/models/dl",          "severity_dl")
    upload_model_directory("outputs/models/dl",          "risk_dl")
    upload_model_directory("outputs/models/transformer", "severity_transformer")
    upload_model_directory("outputs/models/transformer", "risk_transformer")
    logger.info("All models uploaded to S3.")


# ─────────────────────────────────────────────
# RDS: Inference Logging
# ─────────────────────────────────────────────

def get_db_engine():
    url = (
        f"postgresql+psycopg2://{RDS_USER}:{RDS_PASSWORD}"
        f"@{RDS_HOST}:{RDS_PORT}/{RDS_DB}"
    )
    return create_engine(url, pool_pre_ping=True)


CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS inference_logs (
    id              SERIAL PRIMARY KEY,
    timestamp       TIMESTAMP DEFAULT NOW(),
    airline_name    VARCHAR(200),
    review_snippet  TEXT,
    model_family    VARCHAR(50),
    model_name      VARCHAR(100),
    severity_pred   VARCHAR(20),
    severity_conf   FLOAT,
    risk_pred       INT,
    risk_conf       FLOAT,
    sentiment       FLOAT
);
"""


def init_db():
    """Create the inference_logs table if it doesn't exist."""
    try:
        engine = get_db_engine()
        with engine.connect() as conn:
            conn.execute(text(CREATE_TABLE_SQL))
            conn.commit()
        logger.info("DB table 'inference_logs' ready.")
    except Exception as e:
        logger.error(f"DB init failed: {e}")


def log_inference(
    airline_name: str,
    review_snippet: str,
    model_family: str,
    model_name: str,
    severity_pred: str,
    severity_conf: float,
    risk_pred: int,
    risk_conf: float,
    sentiment: float,
):
    """Insert one row into inference_logs."""
    try:
        engine = get_db_engine()
        with engine.connect() as conn:
            conn.execute(
                text("""
                    INSERT INTO inference_logs
                    (airline_name, review_snippet, model_family, model_name,
                     severity_pred, severity_conf, risk_pred, risk_conf, sentiment)
                    VALUES (:an, :rs, :mf, :mn, :sp, :sc, :rp, :rc, :sent)
                """),
                {
                    "an": airline_name[:200] if airline_name else None,
                    "rs": review_snippet[:500] if review_snippet else None,
                    "mf": model_family,
                    "mn": model_name,
                    "sp": severity_pred,
                    "sc": severity_conf,
                    "rp": risk_pred,
                    "rc": risk_conf,
                    "sent": sentiment,
                },
            )
            conn.commit()
    except Exception as e:
        logger.warning(f"Inference log insert failed (non-fatal): {e}")


def get_inference_summary() -> dict:
    """Return aggregate stats from the log table."""
    try:
        engine = get_db_engine()
        with engine.connect() as conn:
            result = conn.execute(
                text("""
                    SELECT severity_pred, COUNT(*) as cnt
                    FROM inference_logs
                    GROUP BY severity_pred
                    ORDER BY cnt DESC
                """)
            )
            return {row[0]: row[1] for row in result}
    except Exception as e:
        logger.error(f"DB query failed: {e}")
        return {}


# ─────────────────────────────────────────────
# EC2 startup script (printed as reference)
# ─────────────────────────────────────────────

EC2_STARTUP_SCRIPT = """#!/bin/bash
# ─── EC2 User-Data / startup script ───

set -e
apt-get update -y
apt-get install -y python3-pip python3-venv git

# Clone your repo
git clone https://github.com/YOUR_USERNAME/airline-nlp.git /home/ubuntu/airline-nlp
cd /home/ubuntu/airline-nlp

# Virtual env
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Export secrets from AWS Secrets Manager (or set as launch template env vars)
export AWS_REGION="us-east-1"
export S3_BUCKET="airline-nlp-artifacts"
export RDS_HOST="your-rds-endpoint.us-east-1.rds.amazonaws.com"
export RDS_PORT="5432"
export RDS_DB="airline_nlp"
export RDS_USER="admin"
export RDS_PASSWORD="$(aws secretsmanager get-secret-value \
    --secret-id airline_nlp_db_password \
    --query SecretString --output text)"

# Initialise DB
python -c "from aws_utils import init_db; init_db()"

# Download models from S3
python -c "
from aws_utils import download_model_directory
download_model_directory('severity_ml', 'outputs/models/ml')
download_model_directory('risk_ml',     'outputs/models/ml')
"

# Launch Streamlit
nohup streamlit run app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    > /var/log/streamlit.log 2>&1 &

echo "Streamlit launched on port 8501"
"""


if __name__ == "__main__":
    print("EC2 startup script reference:")
    print(EC2_STARTUP_SCRIPT)
    print("\nTo upload all trained models to S3, call: upload_all_models()")
    print("To initialise RDS table, call: init_db()")
