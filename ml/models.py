"""The two models. Both expose `predict_proba(texts) -> {task: array (n, n_classes)}`."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .config import TASKS
from .preprocess import normalize_for_tfidf


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ClassicalModel:
    """TF-IDF (word unigrams + bigrams) -> one logistic regression per task."""

    name = "tfidf_logreg"

    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
        self.clf: dict[str, LogisticRegression] = {}
        self.classes: dict[str, list[str]] = {}

    def fit(self, texts, labels: dict[str, list[str]]):
        X = self.vec.fit_transform([normalize_for_tfidf(t) for t in texts])
        for task in TASKS:
            self.clf[task] = LogisticRegression(C=5, max_iter=3000, class_weight="balanced").fit(X, labels[task])
            self.classes[task] = list(self.clf[task].classes_)
        return self

    def predict_proba(self, texts) -> dict[str, np.ndarray]:
        X = self.vec.transform([normalize_for_tfidf(t) for t in texts])
        return {t: self.clf[t].predict_proba(X) for t in TASKS}

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model.joblib")

    @staticmethod
    def load(path: Path) -> "ClassicalModel":
        return joblib.load(path / "model.joblib")


class MultiTaskNet(nn.Module):
    """Pretrained encoder shared by two linear heads (queue, priority) on the [CLS] vector."""

    def __init__(self, base: str, n_classes: dict[str, int]):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({t: nn.Linear(h, n) for t, n in n_classes.items()})

    def forward(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        cls = self.dropout(cls)
        return {t: head(cls) for t, head in self.heads.items()}


class TransformerModel:
    name = "distilbert"
    max_len = 128

    def __init__(self, base: str, classes: dict[str, list[str]]):
        self.base, self.classes = base, classes
        self.tok = AutoTokenizer.from_pretrained(base)
        self.net = MultiTaskNet(base, {t: len(c) for t, c in classes.items()})
        self.dev = device()
        self.net.to(self.dev)

    def encode(self, texts):
        enc = self.tok(list(texts), truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 64) -> dict[str, np.ndarray]:
        self.net.eval()
        texts, out = list(texts), {t: [] for t in TASKS}
        for i in range(0, len(texts), batch_size):
            enc = {k: v.to(self.dev) for k, v in self.encode(texts[i:i + batch_size]).items()}
            for t, logits in self.net(**enc).items():
                out[t].append(torch.softmax(logits, dim=1).float().cpu().numpy())
        return {t: np.concatenate(v) for t, v in out.items()}

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / "weights.pt")
        (path / "meta.json").write_text(json.dumps({"base": self.base, "classes": self.classes}, indent=2))

    @staticmethod
    def load(path: Path) -> "TransformerModel":
        meta = json.loads((path / "meta.json").read_text())
        m = TransformerModel(meta["base"], meta["classes"])
        m.net.load_state_dict(torch.load(path / "weights.pt", map_location=m.dev))
        m.net.eval()
        return m
