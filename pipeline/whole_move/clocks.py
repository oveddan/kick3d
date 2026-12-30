"""Takes the place of pipeline/passer/clocks.py: how late each view is, from the file the steps here write.

ball_clocks.py changes FOLDER/clocks.json while the scorer's 3D is still being made. That step is given
a copy of its own in KICK3D_WHOLE_CLOCKS, so that its clocks do not change halfway.
"""
import json
import os
from pathlib import Path

import clip

FILE = Path(os.environ.get("KICK3D_WHOLE_CLOCKS") or clip.FOLDER / "clocks.json")


def late(shot: int) -> float:
    """Frames to add to a view's (frame - frame of the shot) to get to the shared clock."""
    return json.loads(FILE.read_text())["late"][str(shot)]
