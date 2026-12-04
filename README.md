# Support-ticket classification

Predict the **queue** (which team) and **priority** of an English customer-support ticket from its
subject + body. Two models are compared: a TF-IDF + logistic regression baseline and a fine-tuned
DistilBERT with two classification heads.

```
ml/config.py             paths and settings
ml/preprocess.py         text cleaning (URL/email masking, whitespace, number masking for TF-IDF)
ml/data.py               download, filter to English, dedup, split 70/15/15
ml/models.py             ClassicalModel (TF-IDF + LogReg) and TransformerModel (DistilBERT, 2 heads)
ml/train_classical.py    train the baseline (~1 min)
ml/train_transformer.py  fine-tune DistilBERT
ml/evaluate.py           accuracy, macro-F1, per-class metrics, confusion matrices -> reports/metrics.json
ml/predict.py            classify one ticket from the command line
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install torch transformers huggingface_hub scikit-learn pandas numpy pyarrow joblib
```

## Run

```bash
.venv/bin/python -m ml.data
.venv/bin/python -m ml.train_classical
.venv/bin/python -m ml.train_transformer      # optional, slower
.venv/bin/python -m ml.evaluate
.venv/bin/python -m ml.predict "VPN down" "I can't connect to the VPN since this morning"
```

Only subject + body are used as input; the `answer` and tag columns are written after triage and
would leak the label.

## Dataset

[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
(synthetic, CC BY-NC 4.0 — non-commercial use only). Labels are noisy, which caps achievable accuracy.
