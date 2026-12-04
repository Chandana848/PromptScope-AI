import pytest
from nlp.text_analysis import analyse_text, validate_prompt
from nlp.feature_extraction import extract_prompt_features

def test_text_stats_are_meaningful():
    stats = analyse_text("Create a table. Include three examples.")
    assert stats["word_count"] == 6 and stats["sentence_count"] == 2
    assert stats["instruction_indicator"] is True

def test_empty_and_invalid_prompts_are_rejected():
    with pytest.raises(ValueError): validate_prompt("  ")
    with pytest.raises(ValueError): validate_prompt(None)

def test_features_detect_task_and_format():
    features = extract_prompt_features("Create a Markdown table with three examples.")
    assert features["task_definition"] == 100
    assert features["output_format"] == 100
