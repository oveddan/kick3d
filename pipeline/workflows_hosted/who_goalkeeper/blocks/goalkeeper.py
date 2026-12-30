import json
import re

LONGEST_REASON = 300


def run_goalkeeper(self, answer, people):
    """The number the model names, if a person has it; no number is "not in this picture".

    `understood` is false if the answer could not be read: that says nothing about who is there."""
    found = re.search(r"\{.*\}", str(answer), re.S)
    try:
        said = json.loads(found.group(0))
        number, reason = said["goalkeeper"], str(said.get("reason", ""))[:LONGEST_REASON]
    except (AttributeError, KeyError, TypeError, ValueError):
        return {"number": None, "understood": False, "reason": "", "confidence": None}
    is_known = isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= int(people)
    return {"number": number if is_known else None, "understood": is_known or number is None,
            "reason": reason, "confidence": said.get("confidence")}
