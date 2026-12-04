"""Explainable heuristic dimension scoring; deliberately separate from ML."""
from __future__ import annotations
import re
from nlp.text_analysis import tokenize, analyse_text

DIMENSIONS = ("clarity", "specificity", "context", "task_definition", "constraints", "actionability", "output_format")
TASK_TERMS = {"create","write","explain","analyse","analyze","build","design","draft","generate","compare","summarize","summarise","list","plan","review","convert","produce","give","recommend","make","identify","evaluate","rewrite","develop"}
FORMAT_TERMS = {"table","json","csv","markdown","bullet","bullets","list","report","email","code","schema","outline","format","sections","paragraph","presentation","checklist"}
CONSTRAINT_TERMS = {"under","between","exactly","at least","at most","only","avoid","limit","maximum","minimum","do not","must","should","keep","without"}
CONTEXT_TERMS = {"audience","target","for","role","act as","background","context","beginner","student","customer","user","attached","following","provided"}
AMBIGUOUS_TERMS = {"something","things","stuff","better","nice","good","help","it","this","that","etc","various"}

def _ratio_score(hits: int, cap: int) -> int:
    return min(100, round(100 * hits / cap))

def extract_prompt_features(prompt: str) -> dict[str, int | list[str]]:
    stats = analyse_text(prompt)
    text = prompt.lower()
    words = tokenize(prompt)
    word_set = set(words)
    task_hits = sorted(word_set & TASK_TERMS)
    format_hits = sorted(word_set & FORMAT_TERMS)
    constraint_hits = sorted(t for t in CONSTRAINT_TERMS if t in text)
    context_hits = sorted(t for t in CONTEXT_TERMS if (t in text if " " in t else t in word_set))
    specificity_hits = len(re.findall(r"\b\d+(?:[.-]\d+)?\b", text)) + len(format_hits) + len(constraint_hits)
    ambiguity_hits = sorted(word_set & AMBIGUOUS_TERMS)
    length_score = 100 if 12 <= stats["word_count"] <= 180 else (60 if stats["word_count"] >= 5 else 20)
    clarity = max(0, min(100, round((length_score * .65) + (min(stats["vocabulary_diversity"], .8) / .8 * 25) + (10 if stats["average_sentence_length"] <= 32 else 0) - min(20, len(ambiguity_hits) * 8))))
    scores = {
        "clarity": clarity, "specificity": _ratio_score(specificity_hits, 4),
        "context": _ratio_score(len(context_hits), 3), "task_definition": _ratio_score(len(task_hits), 1),
        "constraints": _ratio_score(len(constraint_hits), 2), "actionability": min(100, _ratio_score(len(task_hits), 1) + (20 if any(w in word_set for w in {"include","return","provide","state"}) else 0)),
        "output_format": _ratio_score(len(format_hits), 1),
    }
    return {**scores, "ambiguity": min(100, len(ambiguity_hits) * 25), "task_hits": task_hits, "format_hits": format_hits, "constraint_hits": constraint_hits, "context_hits": context_hits, "ambiguity_hits": ambiguity_hits}
