"""Load saved ML artifacts and predict a prompt category."""
from pathlib import Path
import joblib
from nlp.text_analysis import validate_prompt

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
def artifacts_available(): return (MODEL_DIR / "model.pkl").exists() and (MODEL_DIR / "vectorizer.pkl").exists()
def predict_prompt(prompt):
    text = validate_prompt(prompt)
    if not artifacts_available(): raise FileNotFoundError("Model artifacts are missing. Run: python -m ml.train_model")
    model, vectorizer = joblib.load(MODEL_DIR / "model.pkl"), joblib.load(MODEL_DIR / "vectorizer.pkl")
    probabilities = model.predict_proba(vectorizer.transform([text]))[0]
    index = probabilities.argmax()
    return {"label": str(model.classes_[index]), "confidence": round(float(probabilities[index]), 4), "probabilities": {str(label): round(float(value), 4) for label, value in zip(model.classes_, probabilities)}}
