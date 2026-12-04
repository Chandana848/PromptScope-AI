"""Read persisted evaluation metrics."""
import json
from pathlib import Path
def load_metrics():
    path = Path(__file__).resolve().parents[1] / "models" / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
