"""Train the TF-IDF + logistic regression baseline. Run: python -m ml.train_classical"""
import pandas as pd

from .config import ARTIFACTS, SPLITS, TASKS
from .models import ClassicalModel


def main():
    train = pd.read_parquet(SPLITS["train"])
    model = ClassicalModel().fit(train.text.tolist(), {t: train[t].tolist() for t in TASKS})
    model.save(ARTIFACTS / "classical")
    print(f"vocabulary size: {len(model.vec.vocabulary_)}, saved to artifacts/classical")


if __name__ == "__main__":
    main()
