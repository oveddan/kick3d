"""One clock for the views. At the pass every view is within a picture of the others; how far within was measured on the flying ball (extra.py: the shifts
at which one flight fits all views). At the shot the chain measured the same on the scorer's body (the stored run's `shift`). Both plus the picture
numbers give the time of the pass before the shot, once per view: how far these differ is the check."""
import json
import sys
from pathlib import Path

from shared import OUT, events
from cameras import PASS
from clip import CLIP, SERIE_A

TWIN = {8: 2, 6: 3}         # the same recording
# For a clip other than Serie A these scripts run before its clocks are measured; no view is late in them.
STEPS_BEFORE_CLOCKS = ("window_cameras", "long_cameras", "long_follow", "window_clocks")


def views():
    ball = {int(s): x for s, x in json.loads((OUT / "extra.json").read_text())["flight_with_shifts"]["shift_pictures"].items()}
    seq = [e for e in events() if e["step"] == "body3d_seq"][0]
    rows = {v["shot"]: v for v in seq["views"] if v["used"]}
    return [dict(shot=s, pass_frame=PASS[s], pass_shift=ball[s], shot_frame=rows[s]["contact"], shot_shift=rows[s]["shift"], speed=rows[s]["speed"]) for s in (0, 2, 3, 9)]


def late(s):
    """Pictures to add to (frame - pass frame) to get to the shared clock, whose zero is the pass picture of shot 3.
    For another clip: (frame - frame of the shot on goal), measured by window_clocks.py.
    Serie A has that file only in a corrected copy (fit_views.py)."""
    measured = OUT / "clocks.json"
    if measured.exists():
        return json.loads(measured.read_text())["late"][str(s)]
    if CLIP is not SERIE_A:
        script = Path(sys.argv[0]).stem     # in a worker process too
        if script not in STEPS_BEFORE_CLOCKS:
            raise SystemExit(f"{script}: {measured} is not there. Run window_clocks.py first.")
        return 0.0
    return {v["shot"]: v["pass_shift"] for v in views()}[TWIN.get(s, s)]


if __name__ == "__main__":
    for v in views():
        print(v, "shared zero at %.4f s" % ((v["pass_frame"] - v["pass_shift"] - v["shot_frame"] - v["shot_shift"]) * v["speed"] / 50))
