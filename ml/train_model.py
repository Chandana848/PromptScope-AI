"""Train reproducible TF-IDF + Logistic Regression educational classifier."""
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH, MODEL_DIR = ROOT / "data" / "prompts_dataset.csv", ROOT / "models"

def train_and_save(random_state=42):
    data = pd.read_csv(DATA_PATH)
    if not {"prompt", "label"}.issubset(data.columns): raise ValueError("Dataset needs prompt and label columns.")
    x_train, x_test, y_train, y_test = train_test_split(data.prompt, data.label, test_size=.25, random_state=random_state, stratify=data.label)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    model.fit(vectorizer.fit_transform(x_train), y_train)
    predictions = model.predict(vectorizer.transform(x_test))
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="weighted", zero_division=0)
    metrics = {"dataset_size": int(len(data)), "train_size": int(len(x_train)), "test_size": int(len(x_test)), "accuracy": round(float(accuracy_score(y_test, predictions)), 4), "precision_weighted": round(float(precision), 4), "recall_weighted": round(float(recall), 4), "f1_weighted": round(float(f1), 4), "labels": sorted(data.label.unique().tolist()), "random_state": random_state}
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.pkl")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

if __name__ == "__main__": print(json.dumps(train_and_save(), indent=2))
