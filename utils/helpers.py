"""Formatting helpers kept independent of Streamlit presentation."""
import json
from datetime import datetime, timezone

def build_json_report(result):
    """Return a portable, timestamped analysis report."""
    return json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "analysis": result}, indent=2, ensure_ascii=False)
