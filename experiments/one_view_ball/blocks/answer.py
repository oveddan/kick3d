import json
import re


def run_answer(self, answer, count):
    """The places the model gives: [x, y, z] in metres or null, one a frame. `understood` is false if the answer could not be read."""
    empty = [None] * int(count)
    found = re.search(r"\{.*\}", str(answer), re.S)
    try:
        rows = json.loads(found.group(0))["ball"]
    except (AttributeError, KeyError, TypeError, ValueError):
        return {"places": empty, "understood": False}
    for row in rows:
        try:
            number = int(row["frame"])
            place = [float(row[axis]) for axis in ("x", "y", "z")]
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= number <= len(empty):
            empty[number - 1] = place
    return {"places": empty, "understood": True}
