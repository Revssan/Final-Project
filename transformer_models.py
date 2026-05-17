"""
Step 5.1 & 5.2 – [3] Pretrained Transformer Models
Fine-tuning DistilBERT / BERT for Severity & Risk Classification
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

SAVE_DIR = "outputs/models/transformer"
os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Transformer device: {DEVICE}")

# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────


class TransformerDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.encodings = tokenizer(
            texts.tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


# ─────────────────────────────────────────────
# Training & Evaluation
# ─────────────────────────────────────────────

def train_transformer(
    model,
    train_loader,
    val_loader,
    epochs=4,
    lr=2e-5,
    class_weights=None,
    save_path=None,
):
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    if class_weights is not None:
        criterion = torch.nn.CrossEntropyLoss(
            weight=torch.FloatTensor(class_weights).to(DEVICE)
        )
    else:
        criterion = torch.nn.CrossEntropyLoss()

    best_val_acc, best_state, patience_counter = 0.0, None, 0

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        tr_loss, correct, total = 0.0, 0, 0
        for batch in train_loader:
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=ids, attention_mask=mask)
            logits = outputs.logits
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tr_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

        tr_acc = correct / total

        # ── Validate ──
        model.eval()
        val_correct, val_total, all_preds, all_labels = 0, 0, [], []
        with torch.no_grad():
            for batch in val_loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)
                logits = model(input_ids=ids, attention_mask=mask).logits
                all_preds.extend(logits.argmax(1).cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += len(labels)

        val_acc = val_correct / val_total
        print(
            f"  Epoch {epoch}/{epochs}  tr_loss={tr_loss/total:.4f}  "
            f"tr_acc={tr_acc:.4f}  val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 2:
                print("  Early stopping.")
                break

    if best_state:
        model.load_state_dict(best_state)
    if save_path:
        model.save_pretrained(save_path)
        print(f"  Model saved to {save_path}")

    return model


@torch.no_grad()
def predict(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        ids = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"]
        logits = model(input_ids=ids, attention_mask=mask).logits.cpu()
        all_logits.append(logits)
        all_labels.append(labels)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    preds = logits.argmax(1).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    return preds, probs, labels.numpy()


# ─────────────────────────────────────────────
# 5.1 Severity – Transformer
# ─────────────────────────────────────────────

def run_severity_transformer(df, label_names, model_name="distilbert-base-uncased"):
    print("\n" + "=" * 60)
    print(f"TASK 5.1 – Severity Classification ({model_name})")
    print("=" * 60)

    num_classes = df["severity_id"].nunique()
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    texts = df["transformer_text"]
    labels = df["severity_id"].values

    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    X_tr_txt, X_val_txt, y_tr, y_val = train_test_split(
        X_tr_txt, y_tr, test_size=0.1, random_state=42, stratify=y_tr
    )

    train_ds = TransformerDataset(X_tr_txt, y_tr, tokenizer)
    val_ds = TransformerDataset(X_val_txt, y_val, tokenizer)
    test_ds = TransformerDataset(X_te_txt, y_te, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)

    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.unique(labels), y=labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_classes
    ).to(DEVICE)

    save_path = os.path.join(
        SAVE_DIR, f"severity_{model_name.replace('/', '_')}")
    model = train_transformer(
        model, train_loader, val_loader,
        epochs=4, lr=2e-5,
        class_weights=cw,
        save_path=save_path,
    )

    preds, probs, y_true = predict(model, test_loader)
    print(classification_report(y_true, preds,
          target_names=label_names, zero_division=0))
    acc = accuracy_score(y_true, preds)
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, preds, average="macro", zero_division=0)
    print(f"Test Accuracy: {acc:.4f}  Macro F1: {f1:.4f}")

    # Save tokenizer
    tokenizer.save_pretrained(save_path)

    return {"accuracy": acc, "macro_f1": f1, "preds": preds, "probs": probs}


# ─────────────────────────────────────────────
# 5.2 Risk – Transformer
# ─────────────────────────────────────────────

def run_risk_transformer(df, model_name="distilbert-base-uncased"):
    print("\n" + "=" * 60)
    print(f"TASK 5.2 – Risk Classification ({model_name})")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    texts = df["transformer_text"]
    labels = df["risk_flag"].values

    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    X_tr_txt, X_val_txt, y_tr, y_val = train_test_split(
        X_tr_txt, y_tr, test_size=0.1, random_state=42, stratify=y_tr
    )

    train_ds = TransformerDataset(X_tr_txt, y_tr, tokenizer)
    val_ds = TransformerDataset(X_val_txt, y_val, tokenizer)
    test_ds = TransformerDataset(X_te_txt, y_te, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)

    pos = (labels == 1).sum()
    neg = (labels == 0).sum()
    cw = np.array([1.0, neg / pos], dtype=np.float32)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    ).to(DEVICE)

    save_path = os.path.join(SAVE_DIR, f"risk_{model_name.replace('/', '_')}")
    model = train_transformer(
        model, train_loader, val_loader,
        epochs=4, lr=2e-5,
        class_weights=cw,
        save_path=save_path,
    )

    preds, probs, y_true = predict(model, test_loader)
    roc = roc_auc_score(y_true, probs[:, 1])
    pr = average_precision_score(y_true, probs[:, 1])
    _, rec, _, _ = precision_recall_fscore_support(
        y_true, preds, average="binary", zero_division=0)
    print(f"ROC-AUC={roc:.4f}  PR-AUC={pr:.4f}  Recall(Risk)={rec:.4f}")

    tokenizer.save_pretrained(save_path)
    return {"roc_auc": roc, "pr_auc": pr, "recall_risk": rec}


# ─────────────────────────────────────────────
# Run both models (DistilBERT + BERT)
# ─────────────────────────────────────────────

def run_all_transformers(df, label_names):
    results = {}
    for model_name in ["distilbert-base-uncased", "bert-base-uncased"]:
        sev = run_severity_transformer(df, label_names, model_name)
        risk = run_risk_transformer(df, model_name)
        results[model_name] = {"severity": sev, "risk": risk}
    return results


if __name__ == "__main__":
    from data_preprocessing import preprocess_pipeline
    df = pd.read_csv("airline_reviews.csv")
    df, le = preprocess_pipeline(df)
    label_names = list(le.classes_)
    run_all_transformers(df, label_names)
