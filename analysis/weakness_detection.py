"""Map explainable feature gaps to actionable feedback."""
from nlp.feature_extraction import extract_prompt_features

RULES = {
 "context": ("Missing context", "Without audience, role, or background, responses may be poorly targeted.", "State who the response is for and any relevant background."),
 "task_definition": ("Unclear objective", "A response needs a clear task to perform.", "Start with a specific action such as Create, Explain, Compare, or Analyse."),
 "specificity": ("Limited specificity", "Concrete details reduce guesswork and make results more useful.", "Add scope, examples, quantities, or success criteria."),
 "constraints": ("Insufficient constraints", "Constraints help control length, tone, scope, and exclusions.", "Specify limits such as length, tone, required items, or what to avoid."),
 "output_format": ("Missing output format", "A format makes the result easier to use immediately.", "Request a suitable format, such as a table, checklist, JSON, or sections."),
 "clarity": ("Clarity could improve", "Very short or vague wording leaves important choices unspecified.", "Use direct sentences and name the desired result."),
}

def detect_weaknesses(prompt, features=None):
    features = features or extract_prompt_features(prompt)
    issues = []
    for dimension, (issue, why, recommendation) in RULES.items():
        if features[dimension] < (55 if dimension in {"clarity", "specificity"} else 50):
            issues.append({"dimension": dimension, "issue": issue, "why_it_matters": why, "recommendation": recommendation})
    if features["ambiguity"] >= 25:
        issues.append({"dimension": "ambiguity", "issue": "Potentially ambiguous wording", "why_it_matters": "Words such as 'better' or 'something' can mean different things to different readers.", "recommendation": "Replace vague terms with a measurable or descriptive requirement."})
    return issues
