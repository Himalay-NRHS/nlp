"""Fine-tune DistilBERT with two classification heads (queue + priority).

Run: python -m ml.train_transformer [--epochs 3]
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from transformers import get_linear_schedule_with_warmup

from .config import ARTIFACTS, SEED, SPLITS, TASKS, TRANSFORMER_NAME
from .models import TransformerModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    train, val = pd.read_parquet(SPLITS["train"]), pd.read_parquet(SPLITS["val"])
    classes = {t: sorted(train[t].unique()) for t in TASKS}
    y = {t: train[t].map({c: i for i, c in enumerate(classes[t])}).to_numpy() for t in TASKS}
    model = TransformerModel(TRANSFORMER_NAME, classes)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.net.parameters(), lr=args.lr, weight_decay=0.01)
    steps = (len(train) // args.batch) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    texts = train.text.tolist()

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.net.train()
        order, t0, total = rng.permutation(len(texts)), time.time(), 0.0
        for step, i in enumerate(range(0, len(order) - args.batch + 1, args.batch)):
            idx = order[i:i + args.batch]
            enc = {k: v.to(model.dev) for k, v in model.encode([texts[j] for j in idx]).items()}
            out = model.net(**enc)
            # multi-task loss = sum of the two cross-entropies
            loss = sum(loss_fn(out[t], torch.tensor(y[t][idx], device=model.dev)) for t in TASKS)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch} step {step} loss {total / (step + 1):.3f} ({time.time() - t0:.0f}s)", flush=True)

        probs = model.predict_proba(val.text.tolist())
        f1 = {t: f1_score(val[t], np.array(classes[t])[probs[t].argmax(1)], average="macro") for t in TASKS}
        print(f"epoch {epoch} val macro-F1 {f1}", flush=True)
        if np.mean(list(f1.values())) > best:   # keep the best epoch
            best = float(np.mean(list(f1.values())))
            model.save(ARTIFACTS / "transformer")
            print("saved to artifacts/transformer", flush=True)


if __name__ == "__main__":
    main()
