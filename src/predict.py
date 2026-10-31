"""Load trained model and expose prediction API + CLI demo."""

import pickle
from pathlib import Path

from src.preprocess import clean_bangla

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "sentiment_model.pkl"
VEC_PATH = ROOT / "models" / "tfidf_vectorizer.pkl"

_model = None
_vectorizer = None


def _load():
    global _model, _vectorizer
    if _model is None:
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        with open(VEC_PATH, "rb") as f:
            _vectorizer = pickle.load(f)
    return _model, _vectorizer


def predict_sentiment(text: str) -> dict:
    """Return label, confidence, probabilities."""
    model, vectorizer = _load()
    cleaned = clean_bangla(text)
    if not cleaned:
        raise ValueError("Empty or non-Bangla input.")

    vec = vectorizer.transform([cleaned])
    proba = model.predict_proba(vec)[0]
    pred = int(model.predict(vec)[0])

    return {
        "label": "positive" if pred == 1 else "negative",
        "confidence": float(max(proba)),
        "probabilities": {
            "negative": float(proba[0]),
            "positive": float(proba[1]),
        },
    }


if __name__ == "__main__":
    samples = [
        "এই ছবিটা দেখে খুব ভালো লাগলো",
        "সে খুব খারাপ ব্যবহার করেছে আমার সাথে",
        "আজকের আবহাওয়া কেমন যেন",
    ]
    for s in samples:
        r = predict_sentiment(s)
        print(f"{s}\n  -> {r['label']} ({r['confidence']:.2f})\n")
