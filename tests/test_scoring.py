from scoring.quality_score import calculate_quality_score
def test_detailed_prompt_scores_above_vague_prompt():
    vague = calculate_quality_score("help me")
    detailed = calculate_quality_score("Act as a tutor. Explain fractions for beginners in under 300 words. Include three examples and return a Markdown table.")
    assert detailed["overall_score"] > vague["overall_score"]
    assert 0 <= vague["overall_score"] <= 100
