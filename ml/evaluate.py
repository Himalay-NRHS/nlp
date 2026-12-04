"""Evaluate both models on the held-out test set -> reports/metrics.json.

Run: python -m ml.evaluate
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .config import ARTIFACTS, REPORTS, SPLITS, TASKS
from .models import ClassicalModel, TransformerModel

MODELS = {"tfidf_logreg": (ClassicalModel.load, ARTIFACTS / "classical"),
          "distilbert": (TransformerModel.load, ARTIFACTS / "transformer")}


def task_metrics(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, l in enumerate(labels)},
        "confusion": {"labels": labels, "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
    }


def main():
    test = pd.read_parquet(SPLITS["test"])
    labels = {t: sorted(test[t].unique()) for t in TASKS}
    report = {"n_test": len(test), "models": {}}
    for name, (load, path) in MODELS.items():
        if not path.exists():
            print(f"skip {name}: not trained")
            continue
        model = load(path)
        probs = model.predict_proba(test.text.tolist())
        report["models"][name] = {}
        for t in TASKS:
            pred = np.array(model.classes[t])[probs[t].argmax(1)]
            report["models"][name][t] = task_metrics(test[t], pred, labels[t])
        print(f"{name}: " + ", ".join(f"{t} acc {report['models'][name][t]['accuracy']:.3f} "
                                      f"macro-F1 {report['models'][name][t]['macro_f1']:.3f}" for t in TASKS))
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2))
    print("wrote reports/metrics.json")


if __name__ == "__main__":
    main()
