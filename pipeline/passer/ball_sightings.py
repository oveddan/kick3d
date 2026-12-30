"""Every sighting of the ball there is in Serie A, for refit_scene.py.

    pipeline/workflow/.venv/bin/python -B pipeline/passer/ball_sightings.py FILE

resync_sightings.py gathered only those near the kicks and bounces. These are the same searches over
the whole of the ball's path, from the answers kept in out/. No model is asked; out/ is only read.
"""
import sys
from pathlib import Path

from shared import video
import ball3d
from clip import CLIP
from file_io import write_pickle
from resync_sightings import (
    add_from_back_ball, add_from_ball3d, add_from_goal_look, kept_answers_only, load_recorded)
from views import FRAMES_PER_SECOND, PASS_TIME

# Frames from the pass, every second one, back to the first instant of the scene.
CLOCKS_BEFORE_PASS = range(-2, int((CLIP.earliest - 0.3 - PASS_TIME) * FRAMES_PER_SECOND), -2)


def main() -> None:
    """Writes them to the file named, in the form of out/resync_seen.pkl."""
    sightings = load_recorded().sightings
    source = video()
    # A picture looked at again here takes the place of the one gathered before.
    whole = {shot: {} for shot in sightings}
    add_from_goal_look(whole)
    with kept_answers_only():
        add_from_back_ball(whole, source, CLOCKS_BEFORE_PASS)
        add_from_ball3d(whole, source, near_pass_until=ball3d.TRAP)
    for shot, in_shot in sightings.items():
        whole[shot] = {**in_shot, **whole[shot]}
        print("shot", shot, "pictures with the ball looked for:", len(whole[shot]))
    write_pickle(Path(sys.argv[1]), dict(seen=whole, paid=0))


if __name__ == "__main__":
    main()
