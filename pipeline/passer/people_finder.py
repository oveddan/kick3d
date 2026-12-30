"""Everybody in a crop, from RF-DETR's stock pose model through the key helper.

The calls are paid, so every answer is kept in a folder and an answer that is already there is read.
"""
import hashlib
import json
from pathlib import Path

import joints as pose
from scene_types import ColourImage, JsonDict

# The model's confidence, 0 to 1, below which a person is not reported. Chosen by hand.
LOWEST_CONFIDENCE = 0.3


class PeopleFinder:
    """Asks the model, keeps its answers, and stops the script at a limit of paid calls."""

    def __init__(self, answers: Path, most_calls: int) -> None:
        """answers: the folder they are kept in; most_calls: paid calls allowed in one run."""
        self.answers = answers
        self.most_calls = most_calls
        self.paid_calls = 0

    def find(self, crop: ColourImage) -> list[JsonDict]:
        """The people in a crop: `x`, `y` (middle), `width`, `height` in its pixels, `confidence`.

        Ends the script if the answer is not kept and the limit of paid calls is reached.
        """
        answer = self.answers / (hashlib.sha1(crop.tobytes()).hexdigest()[:20] + ".json")
        answer.parent.mkdir(exist_ok=True)
        if not answer.exists():
            if self.paid_calls >= self.most_calls:
                raise SystemExit("call limit")
            self.paid_calls += 1
            answer.write_text(json.dumps(pose.ask(crop, score=LOWEST_CONFIDENCE)))
        return json.loads(answer.read_text())
