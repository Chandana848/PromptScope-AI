"""Lightweight, dependency-free linguistic analysis.

Tokenisation is regex based so the application works without downloading NLTK data.
It provides useful surface-level signals, not semantic understanding.
"""
from __future__ import annotations
import re
from collections import Counter
from typing import Any

WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+(?=\S)")
STOPWORDS = {"a","an","and","are","as","at","be","by","for","from","in","is","it","of","on","or","that","the","to","with","your","you","this","these","into","my","me","i","we","our","their","they","do","does","please"}
INSTRUCTION_WORDS = {"create","write","explain","analyse","analyze","build","design","draft","generate","compare","summarize","summarise","list","plan","review","convert","produce","give","recommend","make"}

def validate_prompt(prompt: Any) -> str:
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be text.")
    text = prompt.strip()
    if not text:
        raise ValueError("Please enter a prompt before analysing it.")
    if len(text) > 20000:
        raise ValueError("Prompt is too long. Please keep it under 20,000 characters.")
    return text

def tokenize(text: str) -> list[str]:
    return [word.lower() for word in WORD_RE.findall(text)]

def analyse_text(prompt: str) -> dict[str, Any]:
    text = validate_prompt(prompt)
    words = tokenize(text)
    sentences = [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
    sentences = sentences or [text]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    keywords = [w for w in words if len(w) > 3 and w not in STOPWORDS]
    instruction_hits = sorted(set(words) & INSTRUCTION_WORDS)
    return {
        "word_count": len(words), "character_count": len(text),
        "sentence_count": len(sentences), "paragraph_count": len(paragraphs),
        "average_sentence_length": round(len(words) / len(sentences), 2),
        "average_word_length": round(sum(map(len, words)) / len(words), 2) if words else 0,
        "vocabulary_diversity": round(len(set(words)) / len(words), 3) if words else 0,
        "keyword_count": len(set(keywords)), "question_indicator": "?" in text or any(w in {"what","how","why","when","where","which"} for w in words),
        "instruction_indicator": bool(instruction_hits), "instruction_words": instruction_hits,
        "top_keywords": [word for word, _ in Counter(keywords).most_common(8)],
    }
