"""The ball before the window of window_ball.py, for clips whose views begin at different times.

The same search as before the shot (back_ball.py), carried on from window_ball.py's first point back
to CLIP.earliest, with the clocks already found. Further back only one view has a picture: there the
ball is put on the grass through that one camera (`follow_on_grass`). Those places are not measured
points, and a ball in the air would come out in the wrong place.

Paid calls through the key helper; answers are kept in out/back_cache. Writes out/window_early.json
and puts its sightings into out/window_ball_seen.pkl.

    KICK3D_CLIP=yamal KICK3D_KEYHELPER=http://127.0.0.1:8796 \\
        pipeline/workflow/.venv/bin/python -B pipeline/passer/window_early.py [grass]

With `grass` the one view is asked too.
"""
import json
import sys

from shared import OUT, np, video
import back_ball
import ball
from clip import CLIP
from file_io import read_json, read_pickle, write_json, write_pickle
from views import FRAMES_PER_SECOND, load_cameras


def main() -> None:
    """Follows the ball back and writes the two files."""
    finders = (ball.Detector(back_ball.ANSWERS), ball.Sam(back_ball.ANSWERS))
    eyes = back_ball.Eyes(video(), load_cameras(), finders, [])
    first_known = read_json(OUT / "window_ball.json")["points"][0]
    known_step = round(first_known["t"] * FRAMES_PER_SECOND)
    first_step = int(np.ceil(CLIP.earliest * FRAMES_PER_SECOND))
    steps = list(range(known_step - back_ball.STEP, first_step - 1, -back_ball.STEP))
    seen, met = back_ball.search_back(eyes, steps, np.array(first_known["xyz"]))
    points, not_measured = back_ball.measure_points(seen, met)
    stored = read_pickle(OUT / "window_ball_seen.pkl")
    for step, looks in seen.items():
        stored["seen"][step] = {
            shot: {**look, "found": look["found"] or []} for shot, look in looks.items()}
    write_pickle(OUT / "window_ball_seen.pkl", stored)

    on_grass = None
    if "grass" in sys.argv:
        shot, places = back_ball.follow_on_grass(eyes, steps[-1] - back_ball.STEP, met[min(met)])
        on_grass = dict(shot=shot, points=places)
    write_json(OUT / "window_early.json", dict(
        points=points, not_measured=not_measured, one_view_on_the_grass=on_grass), indent=1)
    print(json.dumps(not_measured))
    print("measured", len(points), "calls", {finder.name: finder.calls for finder in finders},
          "errors", sorted(set(eyes.errors)))


if __name__ == "__main__":
    main()
