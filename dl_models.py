"""
Step 5.1 & 5.2 – [2] Custom Deep Learning Models
BiLSTM and CNN-based classifiers with Word2Vec embeddings
"""

import os
import numpy as np
import pandas as pd
import pickle

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

SAVE_DIR = "outputs/models/dl"
os.makedirs(SAVE_DIR, exist_ok=True)

ASPECT_COLS = [
    "Seat Comfort", "Cabin Staff Service", "Food & Beverages",
    "Ground Service", "Inflight Entertainment", "Wifi & Connectivity", "Value For Money",
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ─────────────────────────────────────────────
# Vocabulary & Embedding utilities
# ─────────────────────────────────────────────

class Vocabulary:
    PAD, UNK = "<PAD>", "<UNK>"

    def __init__(self):
        self.token2idx = {self.PAD: 0, self.UNK: 1}
        self.idx2token = {0: self.PAD, 1: self.UNK}

    def build(self, tokenized_corpus, min_freq=2):
        from collections import Counter
        freq = Counter(tok for sent in tokenized_corpus for tok in sent)
        for tok, cnt in freq.items():
            if cnt >= min_freq and tok not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[tok] = idx
                self.idx2token[idx] = tok
        print(f"Vocabulary size: {len(self.token2idx)}")

    def encode(self, tokens, max_len):
        ids = [self.token2idx.get(t, 1) for t in tokens[:max_len]]
        ids += [0] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.token2idx)


def train_word2vec(tokenized_corpus, dim=128):
    model = Word2Vec(
        sentences=tokenized_corpus,
        vector_size=dim,
        window=5,
        min_count=2,
        workers=4,
        epochs=10,
    )
    return model


def build_embedding_matrix(vocab: Vocabulary, w2v_model, embed_dim=128):
    matrix = np.zeros((len(vocab), embed_dim), dtype=np.float32)
    for tok, idx in vocab.token2idx.items():
        if tok in w2v_model.wv:
            matrix[idx] = w2v_model.wv[tok]
        else:
            matrix[idx] = np.random.normal(0, 0.1, embed_dim)
    return matrix


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class ReviewDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len, numeric_features=None):
        self.encoded = [vocab.encode(t.split(), max_len) for t in texts]
        self.labels = labels
        self.numeric = numeric_features  # numpy array or None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x_text = torch.tensor(self.encoded[idx], dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.numeric is not None:
            x_num = torch.tensor(self.numeric[idx], dtype=torch.float)
            return x_text, x_num, y
        return x_text, y


# ─────────────────────────────────────────────
# Model Architectures
# ─────────────────────────────────────────────

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes,
                 embed_matrix=None, num_numeric=0, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if embed_matrix is not None:
            self.embedding.weight = nn.Parameter(
                torch.FloatTensor(embed_matrix))

        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True,
                            bidirectional=True, num_layers=2, dropout=dropout)
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)

        fc_in = hidden_dim * 2 + num_numeric
        self.fc = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_text, x_num=None):
        embedded = self.dropout(self.embedding(x_text))
        out, _ = self.lstm(embedded)
        attn_w = torch.softmax(self.attn(out), dim=1)
        context = (out * attn_w).sum(dim=1)
        if x_num is not None:
            context = torch.cat([context, x_num], dim=1)
        return self.fc(self.dropout(context))


class CNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes,
                 embed_matrix=None, num_numeric=0, dropout=0.4,
                 kernel_sizes=(2, 3, 4), num_filters=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if embed_matrix is not None:
            self.embedding.weight = nn.Parameter(
                torch.FloatTensor(embed_matrix))

        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)

        fc_in = num_filters * len(kernel_sizes) + num_numeric
        self.fc = nn.Sequential(
            nn.Linear(fc_in, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_text, x_num=None):
        x = self.embedding(x_text).permute(0, 2, 1)   # (B, E, L)
        pooled = [torch.relu(conv(x)).max(
            dim=-1).values for conv in self.convs]
        out = torch.cat(pooled, dim=1)
        if x_num is not None:
            out = torch.cat([out, x_num], dim=1)
        return self.fc(self.dropout(out))


# ─────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, has_numeric):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        if has_numeric:
            x_text, x_num, y = [b.to(DEVICE) for b in batch]
            logits = model(x_text, x_num)
        else:
            x_text, y = batch[0].to(DEVICE), batch[-1].to(DEVICE)
            logits = model(x_text)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, has_numeric):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for batch in loader:
        if has_numeric:
            x_text, x_num, y = [b.to(DEVICE) for b in batch]
            logits = model(x_text, x_num)
        else:
            x_text, y = batch[0].to(DEVICE), batch[-1].to(DEVICE)
            logits = model(x_text)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(y.cpu().tolist())
    acc = accuracy_score(all_labels, all_preds)
    return total_loss / len(all_labels), acc, all_preds, all_labels


def train_dl_model(model, train_loader, val_loader, epochs=15,
                   lr=1e-3, class_weights=None, has_numeric=True, save_path=None):
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(
            weight=torch.FloatTensor(class_weights).to(DEVICE))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    best_val_acc, patience_counter, best_state = 0.0, 0, None

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(
            model, train_loader, optimizer, criterion, has_numeric)
        val_loss, val_acc, _, _ = evaluate(
            model, val_loader, criterion, has_numeric)
        scheduler.step(val_loss)
        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 4:
                print("  Early stopping triggered.")
                break

    if best_state and save_path:
        model.load_state_dict(best_state)
        torch.save(model.state_dict(), save_path)
        print(f"  Best model saved to {save_path}")

    return model


# ─────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────

def prepare_dl_data(df, label_col, max_len=200, batch_size=64):
    tokenized = [text.split() for text in df["full_review_text"]]
    vocab = Vocabulary()
    vocab.build(tokenized)
    w2v = train_word2vec(tokenized, dim=128)
    embed_matrix = build_embedding_matrix(vocab, w2v, 128)

    num_cols = ["Overall Rating", "review_length",
                "keyword_count"] + ASPECT_COLS
    num_cols = [c for c in num_cols if c in df.columns]
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    numeric = scaler.fit_transform(
        df[num_cols].fillna(0).values).astype(np.float32)

    labels = df[label_col].values
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        idx, test_size=0.2, random_state=42, stratify=labels)
    tr_idx, val_idx = train_test_split(
        tr_idx, test_size=0.1, random_state=42, stratify=labels[tr_idx])

    def make_loader(idxs, shuffle):
        ds = ReviewDataset(
            df["full_review_text"].iloc[idxs].tolist(),
            labels[idxs],
            vocab, max_len,
            numeric[idxs],
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return (
        make_loader(tr_idx, True),
        make_loader(val_idx, False),
        make_loader(te_idx, False),
        vocab, embed_matrix, scaler, num_cols,
        labels[te_idx],
    )


def run_severity_dl(df, label_names):
    print("\n" + "=" * 60)
    print("TASK 5.1 – Severity Classification (Deep Learning)")
    print("=" * 60)
    num_classes = df["severity_id"].nunique()

    tr_loader, val_loader, te_loader, vocab, embed_mat, scaler, num_cols, y_te = \
        prepare_dl_data(df, "severity_id")

    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.unique(
        df["severity_id"]), y=df["severity_id"])

    num_numeric = len(num_cols)
    results = {}

    for arch_name, ModelClass in [("BiLSTM", BiLSTMClassifier), ("CNN", CNNClassifier)]:
        print(f"\n── {arch_name} Severity ──")
        if arch_name == "BiLSTM":
            model = BiLSTMClassifier(len(vocab), 128, 128, num_classes,
                                     embed_mat, num_numeric).to(DEVICE)
        else:
            model = CNNClassifier(len(vocab), 128, num_classes,
                                  embed_mat, num_numeric).to(DEVICE)

        save_path = os.path.join(SAVE_DIR, f"severity_{arch_name}.pt")
        model = train_dl_model(model, tr_loader, val_loader, epochs=15,
                               class_weights=cw, has_numeric=True, save_path=save_path)

        criterion = nn.CrossEntropyLoss()
        _, acc, y_pred, y_true = evaluate(model, te_loader, criterion, True)
        print(classification_report(y_true, y_pred,
              target_names=label_names, zero_division=0))
        results[arch_name] = {"accuracy": acc, "y_pred": y_pred}

    # Save vocab and scaler
    with open(os.path.join(SAVE_DIR, "vocab_severity.pkl"), "wb") as f:
        pickle.dump(vocab, f)
    with open(os.path.join(SAVE_DIR, "scaler_severity.pkl"), "wb") as f:
        pickle.dump({"scaler": scaler, "num_cols": num_cols}, f)

    return results


def run_risk_dl(df):
    print("\n" + "=" * 60)
    print("TASK 5.2 – Risk Classification (Deep Learning)")
    print("=" * 60)

    tr_loader, val_loader, te_loader, vocab, embed_mat, scaler, num_cols, y_te = \
        prepare_dl_data(df, "risk_flag")

    pos = (df["risk_flag"] == 1).sum()
    neg = (df["risk_flag"] == 0).sum()
    cw = np.array([1.0, neg / pos], dtype=np.float32)

    num_numeric = len(num_cols)
    results = {}

    for arch_name, ModelClass in [("BiLSTM", BiLSTMClassifier), ("CNN", CNNClassifier)]:
        print(f"\n── {arch_name} Risk ──")
        if arch_name == "BiLSTM":
            model = BiLSTMClassifier(len(vocab), 128, 128, 2,
                                     embed_mat, num_numeric).to(DEVICE)
        else:
            model = CNNClassifier(len(vocab), 128, 2,
                                  embed_mat, num_numeric).to(DEVICE)

        save_path = os.path.join(SAVE_DIR, f"risk_{arch_name}.pt")
        model = train_dl_model(model, tr_loader, val_loader, epochs=15,
                               class_weights=cw, has_numeric=True, save_path=save_path)

        criterion = nn.CrossEntropyLoss()
        _, acc, y_pred, y_true = evaluate(model, te_loader, criterion, True)
        rec = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0)[1]
        print(f"Accuracy={acc:.4f}  Recall(Risk)={rec:.4f}")
        results[arch_name] = {"accuracy": acc, "recall_risk": rec}

    return results


if __name__ == "__main__":
    from data_preprocessing import preprocess_pipeline
    df = pd.read_csv("airline_reviews.csv")
    df, le = preprocess_pipeline(df)
    label_names = list(le.classes_)
    run_severity_dl(df, label_names)
    run_risk_dl(df)
