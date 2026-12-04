from ml.predict import artifacts_available, predict_prompt
from ml.train_model import train_and_save
def test_prediction_is_valid_and_handles_unseen_prompt():
    if not artifacts_available(): train_and_save()
    result = predict_prompt("Create a concise accessibility checklist for a mobile application and return it as Markdown bullets.")
    assert result["label"] in {"Poor", "Average", "Good"}
    assert abs(sum(result["probabilities"].values()) - 1) < .01
