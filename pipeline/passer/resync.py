"""Does the ball bend before the keeper touches it, and is that a clock error?

Every touch puts a kink in each view's own track of the ball. The kink is found in each view alone,
in pictures of that view, and the view's clock is read off it. No 3D is used for that, only each
camera's turn and zoom, which are taken out. Nothing found here is applied, and no scene is written.

The parts: resync_sightings.py (what the views saw), resync_kinks.py (each view alone),
resync_reconstruction.py (the ball met again in 3D) and resync_checks.py (the last two stages).

Four stages; each is run by its name, one or more at a time:

look     Collects every sighting of the ball by back_ball.py, ball3d.py and goal_look.py from their
         kept answers, which costs nothing. New are the odd frames of shot 8 round the keeper and
         the bounce, which goal_look.py never looked at (see `frame_at` there). Paid: at most
         MOST_CALLS detector calls, kept in out/resync_cache. Writes out/resync_seen.pkl.
kinks    Finds the kinks, one per view and event. Prints only.
check    Tries the clocks the kinks ask for on the 3D between the shot and 0.5 s. They make the
         views agree worse after the keeper. Writes out/resync.json.
hold     Tries the same set of views all through the keeper's touch, against three tests set
         beforehand. The first fails. Writes out/resync_hold.json.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/passer/resync.py look
    pipeline/workflow/.venv/bin/python -B pipeline/passer/resync.py kinks
"""
import sys

from resync_checks import check, hold
from resync_kinks import print_kinks
from resync_sightings import look


def main() -> None:
    """Runs the stages named on the command line, in this order."""
    stages = {"look": look, "kinks": print_kinks, "check": check, "hold": hold}
    for name, stage in stages.items():
        if name in sys.argv:
            stage()


if __name__ == "__main__":
    main()
