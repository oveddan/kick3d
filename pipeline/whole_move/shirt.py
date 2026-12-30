"""Whether the scorer wears white: from his joints in the contact pictures of the live run.

pipeline/passer/long_follow.py tells the teams apart by that alone, and has it typed in for every clip.
"""
import json

import clip
import numpy as np
from long_follow import WHITE_SHIRT, shirt_brightness
from players import joints_at_shot
from shared import video


def look_at_shirt() -> None:
    """Writes `scorer_wears_white` and the brightness in each view into state.json."""
    state = json.loads(clip.STATE_FILE.read_text())
    source = video()
    brightness = {}
    for shot, (frame, joints) in joints_at_shot().items():
        picture = source.grab([frame])[frame]
        brightness[shot] = round(shirt_brightness(picture, joints))
    state["shirt_brightness"] = brightness
    state["scorer_wears_white"] = bool(np.median(list(brightness.values())) > WHITE_SHIRT)
    clip.STATE_FILE.write_text(json.dumps(state, indent=1))
    print("shirt", brightness, "white" if state["scorer_wears_white"] else "not white")


main = look_at_shirt
