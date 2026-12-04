from analysis.improvement import improve_prompt
from analysis.weakness_detection import detect_weaknesses
def test_vague_prompt_gets_conditional_additions():
    result = improve_prompt("help me write something")
    assert "Additional details to confirm" in result["improved_prompt"]
    assert result["weaknesses_addressed"]
def test_well_structured_prompt_is_not_padded():
    text = "Act as a tutor for beginners. Explain recursion in under 300 words. Include two examples and return a Markdown table."
    assert improve_prompt(text)["improved_prompt"] == text
    assert isinstance(detect_weaknesses(text), list)
