"""Download the dataset, keep English tickets, clean, deduplicate and split 70/15/15.

Run: python -m ml.data
"""
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, HF_DATASET, HF_FILE, RAW_CSV, REPORTS, SEED, SPLITS
from .preprocess import clean


def main() -> None:
    if not RAW_CSV.exists():
        hf_hub_download(HF_DATASET, HF_FILE, repo_type="dataset", local_dir=DATA_DIR)
    df = pd.read_csv(RAW_CSV)
    df = df[df.language == "en"]
    # Only subject + body are known when a ticket arrives (the answer would leak the label).
    df["text"] = [clean(s, b) for s, b in zip(df.subject.where(df.subject.notna(), None), df.body)]
    df = df[df.text.str.len() > 10].drop_duplicates("text")[["text", "queue", "priority"]].reset_index(drop=True)

    train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df.queue)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest.queue)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_parquet(SPLITS[name], index=False)

    summary = "\n".join([
        f"English tickets: {len(df)}  train/val/test: {len(train)}/{len(val)}/{len(test)}",
        "", df.queue.value_counts().to_string(), "", df.priority.value_counts().to_string(),
    ])
    (REPORTS / "data_summary.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
