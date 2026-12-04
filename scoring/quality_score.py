"""Transparent rules-based score, independent of classifier probabilities."""
from nlp.feature_extraction import extract_prompt_features

WEIGHTS = {"clarity": .20, "specificity": .16, "context": .14, "task_definition": .18, "constraints": .10, "actionability": .12, "output_format": .10}

def quality_interpretation(score):
    if score >= 80: return "Strong prompt"
    if score >= 60: return "Usable prompt"
    if score >= 40: return "Needs refinement"
    return "Needs substantial detail"

def calculate_quality_score(prompt):
    features = extract_prompt_features(prompt)
    score = max(0, min(100, round(sum(features[name] * weight for name, weight in WEIGHTS.items()))))
    return {"overall_score": score, "interpretation": quality_interpretation(score), "dimension_scores": {name: features[name] for name in WEIGHTS}, "features": features, "weights": WEIGHTS}
