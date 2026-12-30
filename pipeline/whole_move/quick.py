"""The cuts that make the whole move faster, each of which can be tried alone.

KICK3D_WHOLE_QUICK is a comma list of their names, "all", or empty for none:

tiles   the ball is looked for in whole pictures, all instants at once (ball_tiles.py, ball_join.py)
looks   the men are followed with half as many looks a second, except near the shot and the pass
short   the passer is followed only round the pass, and the lost pictures are looked at once more, not twice
cameras the painted lines are met half as often, and place and lens are fitted fewer times
views   the three views that begin earliest before the shot, not all. Not in DEFAULT: with it one clip's
        scorer was known for 1.5 s instead of 6, and another's ball was lost at the shot
"""
import os

NAMES = ("tiles", "looks", "short", "cameras", "views")
DEFAULT = "tiles,looks,short,cameras"  # what run.py makes if no cuts are named
VARIABLE = "KICK3D_WHOLE_QUICK"


def has(name: str) -> bool:
    """Whether a cut is asked for."""
    asked = os.environ.get(VARIABLE, "").split(",")
    unknown = set(asked) - {*NAMES, "all", ""}
    if unknown or name not in NAMES:
        raise SystemExit("no such cut: %s" % ", ".join(sorted(unknown or {name})))
    return name in asked or "all" in asked
