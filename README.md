# PromptScope AI

PromptScope AI is a local, explainable portfolio application that evaluates written prompts. It combines surface-level NLP statistics, transparent heuristic scoring, a saved TF-IDF + Logistic Regression classifier, targeted feedback, and a conditional prompt-improvement assistant. It uses no paid services and no external LLM API.

## Features

- Multiline prompt entry, validation, samples, reset, session history, and JSON report download.
- Linguistic statistics: words, characters, sentences, paragraphs, average lengths, vocabulary diversity, keywords, questions, and instruction terms.
- Separate explainable scores for clarity, specificity, context, task definition, constraints, actionability, and output format.
- Weaknesses explain why each gap matters and suggest an action.
- Conditional improvement template preserves the original request and adds only missing planning fields.
- Locally persisted ML model, category probabilities, Plotly gauge/chart, and before/after re-evaluation.

## Architecture

```text
app.py -> nlp/ -> scoring/ -> analysis/
       -> ml/predict.py -> models/{model,vectorizer}.pkl
ml/train_model.py <- data/prompts_dataset.csv
tests/ covers all main layers
```

## Installation and running (Windows)

Use Python 3.10+ from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m ml.train_model
py -m pytest -q
py -m streamlit run app.py
```

The app loads existing artifacts and only trains automatically if they are missing.

## ML workflow and dataset

`data/prompts_dataset.csv` contains 75 hand-authored educational examples (25 each of `Poor`, `Average`, and `Good`). Labels are instructional: Poor is underspecified, Average has a basic task, and Good has clear task/context/constraints/output expectations. Training uses a stratified 75/25 split, TF-IDF uni/bi-grams fit only to the training data, and balanced Logistic Regression. `models/metrics.json` is generated from the held-out split by `py -m ml.train_model`.

This deliberately small, synthetic dataset is useful for demonstrating the pipeline but is not a benchmark or a real-world quality judge. Do not treat confidence as a reliable truth signal; expand and independently label a diverse dataset before production use.

## Scoring methodology

The rule-based score is independent from the ML category. It is a 0–100 weighted sum: clarity 20%, task definition 18%, specificity 16%, context 14%, actionability 12%, constraints 10%, and output format 10%. Scores use inspectable linguistic cues (action verbs, format names, numbers, limits, audience/context phrases, and vague terms). These heuristics identify useful structural signals, not deep semantic intent.

## Folder responsibilities

- `nlp/text_analysis.py`: validation, tokenisation, and linguistic statistics.
- `nlp/feature_extraction.py`: interpretable dimension features.
- `scoring/quality_score.py`: weights and quality interpretation.
- `analysis/`: weakness rules and conditional improvement engine.
- `ml/`: train, load/predict, and read evaluation metrics.
- `app.py`: Streamlit dashboard.
- `tests/`: automated reliability checks.

## Limitations and future work

Regex tokenisation and phrase cues can miss meaning, domain context, irony, and non-English nuances. The improvement engine provides structured placeholders rather than pretending to rewrite with semantic comprehension. Future work could add a larger consented expert-labelled dataset, cross-validation, calibration, multilingual NLP, user-editable scoring weights, and manual review workflows.
