"""Text preprocessing shared by training and inference."""
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NUM = re.compile(r"\b\d[\d.,:/-]*\b")
_WS = re.compile(r"\s+")


def clean(subject: str | None, body: str | None) -> str:
    """Join subject + body, remove literal '\\n', mask URLs/emails, collapse whitespace."""
    text = f"{subject or ''}. {body or ''}".strip(". ")
    text = text.replace("\\n", " ")
    text = _URL.sub(" <url> ", text)
    text = _EMAIL.sub(" <email> ", text)
    return _WS.sub(" ", text).strip()


def normalize_for_tfidf(text: str) -> str:
    """Extra normalization for bag-of-words: lowercase and mask numbers."""
    return _WS.sub(" ", _NUM.sub(" <num> ", text.lower())).strip()
