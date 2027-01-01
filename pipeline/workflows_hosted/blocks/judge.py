import json
import re


def _json(text):
    try:
        return json.loads(re.search(r"\{.*\}", str(text), re.S).group(0))
    except (AttributeError, ValueError):
        return {}


def run_read_judge(self, answer):
    """The judge's rows as it wrote them; workflows_run/contact_judge.py checks each. Empty if the answer is no JSON."""
    said = _json(answer)
    rows, same = said.get("rows"), said.get("same_contact_in_all_rows")
    return {"rows": rows if isinstance(rows, list) else [], "same_contact_in_all_rows": same if isinstance(same, bool) else None}
