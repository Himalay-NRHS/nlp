"""Classify a ticket from the command line.

Run: python -m ml.predict "Subject" "Body text" [--model tfidf_logreg|distilbert]
"""
import argparse

from .config import ARTIFACTS, TASKS
from .models import ClassicalModel, TransformerModel
from .preprocess import clean

MODELS = {"tfidf_logreg": (ClassicalModel.load, ARTIFACTS / "classical"),
          "distilbert": (TransformerModel.load, ARTIFACTS / "transformer")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("body")
    ap.add_argument("--model", choices=MODELS, default="tfidf_logreg")
    args = ap.parse_args()

    load, path = MODELS[args.model]
    if not path.exists():
        raise SystemExit(f"{args.model} is not trained yet")
    model = load(path)
    probs = model.predict_proba([clean(args.subject, args.body)])
    for t in TASKS:
        p = probs[t][0]
        top = p.argsort()[::-1][:3]
        print(f"{t}: " + ", ".join(f"{model.classes[t][i]} ({p[i]:.2f})" for i in top))


if __name__ == "__main__":
    main()
