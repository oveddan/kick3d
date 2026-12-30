"""What the verdicts are and how those of the parts make the whole one. Imports nothing, so that run.py can use
it as well as the steps: verdicts.py, through clip.py, needs a folder that has a state."""
import os

STRICT = "KICK3D_WHOLE_STRICT"  # "1": one refused part refuses the whole move. Else what there is, is shown

PARTS = ("ball", "passer", "scorer")
OWN_MOTION = "the live run gave no motion of the kicker"  # so the scorer is rough at best
WORSE = ("good", "none", "rough", "refused")  # from best to worst


def is_strict() -> bool:
    """Whether one refused part refuses everything."""
    return os.environ.get(STRICT) == "1"


def worst_of(verdicts: list[str]) -> str:
    """The verdict on the whole: the worst of its parts. A move without a passer ("none") is rough."""
    worst = max(verdicts, key=WORSE.index)
    return "rough" if worst == "none" else worst
