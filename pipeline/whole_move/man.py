"""One man, from his poses to his 3D motion: `man.py scorer` or `man.py passer`.

The scorer's does not need the ball, so it runs while the ball is looked for. Writes bodies_ROLE.json.
"""
import sys

import clip  # noqa: F401
import long
from shared import OUT
from bodies import make
from file_io import write_json
from passer_poses import poses_of


def main() -> None:
    """The poses, then the bodies."""
    role = sys.argv[1]
    poses_of(role)
    motion = make(role)
    write_json(OUT / ("bodies_%s.json" % role), motion)
    print(role, motion.get("asked"), "left out", motion.get("dropped"))
    if motion["times"]:
        long.print_motion(role, "whole", motion)
    else:
        print("  ", motion["verdict"], motion["why"])
