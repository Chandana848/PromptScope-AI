"""Conditional, template-assisted improvement; no external model is used."""
from nlp.feature_extraction import extract_prompt_features
from analysis.weakness_detection import detect_weaknesses

def improve_prompt(prompt):
    original = prompt.strip()
    features = extract_prompt_features(original)
    issues = detect_weaknesses(original, features)
    additions = []
    if features["task_definition"] < 50: additions.append("Objective: clearly state the task you want completed.")
    if features["context"] < 50: additions.append("Audience and context: specify who will use this and any relevant background.")
    if features["specificity"] < 55: additions.append("Scope: include topic boundaries, key details, and success criteria.")
    if features["constraints"] < 50: additions.append("Constraints: set an appropriate length, tone, required elements, and exclusions.")
    if features["output_format"] < 50: additions.append("Output format: return a clear Markdown response with headings and bullet points.")
    if not additions:
        improved, improvements = original, ["The prompt already has a clear task, context, constraints, and output format; no generic content was added."]
    else:
        improved = "Task request:\n" + original.rstrip(". ") + ".\n\nAdditional details to confirm:\n" + "\n".join(f"- {item}" for item in additions)
        improvements = [issue["issue"] for issue in issues]
    return {"improved_prompt": improved, "improvements": improvements, "weaknesses_addressed": [i["dimension"] for i in issues]}
