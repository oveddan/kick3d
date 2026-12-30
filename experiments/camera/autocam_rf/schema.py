"""The 32-point layout shared by both Roboflow projects -> our template (origin mid goal line, x into pitch, y along goal line, metres).
Order = class_id = SoccerPitchConfiguration.vertices in github.com/roboflow/sports. Near end: ids 0-12, halfway 13-16, far end 17-29, circle sides 30-31.
Their drawing is 120 x 70 m with unusual box sizes, so only the NAMES of the points are used; positions come from our template (105 x 68 m, line centres)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT / "pipeline/autocam"))
Y6, YB, YT, X6, XB = 9.10, 20.10, 33.94, 5.44, 16.44
END = [(.06, YT), (.06, YB), (.06, Y6), (.06, -Y6), (.06, -YB), (.06, -YT), (X6, Y6), (X6, -Y6), (11, 0), (XB, YB), (XB, "arc"), (XB, "-arc"), (XB, -YB)]
HALF = [(52.5, YT), (52.5, 9.15), (52.5, -9.15), (52.5, -YT)]
FAR = [9, 10, 11, 12, 8, 6, 7, 0, 1, 2, 3, 4, 5]        # far-end ids 17..29 written as near-end points, same picture side
NAME = ["corner L", "goal line/box L", "goal line/six L", "goal line/six R", "goal line/box R", "corner R", "six L", "six R", "penalty spot", "box L", "box front L", "box front R", "box R",
        "halfway L", "circle top", "circle bottom", "halfway R"] + [""] * 13 + ["circle near", "circle far"]


def near(i, arc):
    x, y = END[i]; return np.array([x, {"arc": arc, "-arc": -arc}.get(y, y), 0.0])


def points(arc=7.32):
    """(32,3) in the frame of the near goal. arc = half width at which ids 10/11 sit on the box front line (7.32: where the arc meets it, the same place as PnLCalib's numbers)."""
    P = [near(i, arc) for i in range(13)] + [np.array([x, y, 0.0]) for x, y in HALF]
    P += [near(i, arc) * [-1, 1, 1] + [105, 0, 0] for i in FAR] + [np.array([52.5 - 9.15, 0, 0]), np.array([52.5 + 9.15, 0, 0])]
    return np.array(P)


def turn(P): return P * [-1, -1, 1] + [105, 0, 0]       # the same pitch seen with the other goal as origin


def mirror(P): return P * [1, -1, 1]
