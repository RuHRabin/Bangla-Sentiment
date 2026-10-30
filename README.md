# 💬 Bangla Sentiment Analyzer

A lightweight Bangla text sentiment classifier with an interactive Streamlit web app.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![Accuracy](https://img.shields.io/badge/Accuracy-81.6%25-brightgreen)

## Demo

## Features

- Classifies Bangla text as **positive** or **negative**
- Character n-gram TF-IDF (2–4 grams) — robust to Bangla morphology
- Fast, lightweight model (SGDClassifier with log-loss)
- Interactive Streamlit UI with confidence scores
- 100% offline after training — no API calls

## Results

| Model | Accuracy | Probability output |
|---|---|---|
| **SGDClassifier (log_loss)** | **81.64%** | ✅ |
| SGDClassifier (hinge) | 82.43% | ❌ |
| LinearSVC | 82.29% | ❌ |
| LogisticRegression | 81.14% | ✅ |
| MultinomialNB | 79.64% | ✅ |
| Word-level TF-IDF + LR | 71.79% | — |

**Key finding:** character-level n-grams beat word-level by ~10 points on this dataset.
Bangla is highly inflected — the same root word appears in many surface forms
(লাগছে, লাগলো, লাগেনি, লাগছিল). Character n-grams share character-level
patterns across inflections, which word-level features miss.

## Project Structure

    .
    ├── app.py
    ├── data/                   # pos.txt, neg.txt
    ├── models/                 # sentiment_model.pkl, tfidf_vectorizer.pkl
    ├── src/
    │   ├── preprocess.py
    │   ├── train.py
    │   └── predict.py
    ├── requirements.txt
    └── README.md

## Setup

    git clone https://github.com/<your-username>/bangla-sentiment.git
    cd bangla-sentiment
    pip install -r requirements.txt

## Train

    python -m src.train

## Run the app

    streamlit run app.py

Opens at http://localhost:8501

## CLI demo

    python -m src.predict

## Programmatic use

    from src.predict import predict_sentiment

    result = predict_sentiment("এই ছবিটা দেখে খুব ভালো লাগলো")
    # {'label': 'positive', 'confidence': 0.92, 'probabilities': {...}}

## Known Limitations

- **Negation is weak.** Sentences like "সে খুব খারাপ ব্যবহার করেছে, একদম ভালো লাগেনি"
  may be classified positive because the word "ভালো" dominates.
- **No neutral class.** Every input is forced into positive/negative.
- **Noisy labels.** Dataset was scraped from news/social media;
  this caps realistic accuracy at ~80–85%.
- **Short text is harder.** Single-word inputs classify with low confidence.

## Tech Stack

- **scikit-learn** — TF-IDF, SGDClassifier
- **pandas** — data handling
- **Streamlit** — web UI

## License

MIT — see [LICENSE](LICENSE).
