"""python3 v2/build_data.py -> v2/pulisic.json

Puts the hand-marked body (scene/kick.json) and the automatic body (baseline/sam3d/fit_kick/body.json)
under one set of joint names. Both files already share one world frame, so no position is changed.
The names are tied by who he is: he kicks with the RIGHT leg and reaches with the LEFT arm.
The script measures the distance between the bodies with each side swapped, and stops if ours is not the closest.
"""
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HAND, AUTO = ROOT / "scene/kick.json", ROOT / "baseline/sam3d/fit_kick/body.json"
JOINTS = ["head", "neck"] + [f"{s}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe") for s in ("left", "right")]
SIDE = {"reach": "left", "other": "right", "kick": "right", "trail": "left"}
PART = {"sho": "shoulder", "elb": "elbow", "wri": "wrist", "hip": "hip", "knee": "knee", "ank": "ankle", "toe": "toe"}


def common(name):
    if name in ("head", "neck"):
        return name
    side, part = name.split("_")
    return f"{SIDE[side]}_{PART[part]}"


def swap(name, arms, legs):
    is_arm = name.endswith(("shoulder", "elbow", "wrist"))
    if "_" not in name or not (arms if is_arm else legs):
        return name
    side, part = name.split("_")
    return f"{'right' if side == 'left' else 'left'}_{part}"


def main():
    kick = json.loads(HAND.read_text())
    moments = {int(o): m["joints"] for o, m in json.loads(AUTO.read_text())["moments"].items()}
    frames = sorted(kick["frames"], key=lambda f: f["offset"])
    posed = [f for f in frames if all(f["joints"].values())]   # the last two frames (+94, +95) carry only the ball
    assert not any(any(f["joints"].values()) for f in frames if f not in posed), "a frame has only some joints"
    hand = {f["offset"]: {common(n): j for n, j in f["joints"].items()} for f in posed}
    assert all(set(h) == set(JOINTS) for h in hand.values()), "hand-marked body: joints missing"
    assert all(set(a) == set(JOINTS) for a in moments.values()), "automatic body: joints missing"

    check = {}
    for arms in (False, True):
        for legs in (False, True):
            d = [100 * math.dist(hand[o][n]["xyz"], a[swap(n, arms, legs)]) for o, a in moments.items() for n in JOINTS]
            key = {(0, 0): "as_named", (1, 0): "arms_swapped", (0, 1): "legs_swapped", (1, 1): "both_swapped"}[arms, legs]
            check[key] = {"mean_cm": round(st.mean(d), 1), "median_cm": round(st.median(d), 1)}
    assert min(check, key=lambda k: check[k]["mean_cm"]) == "as_named", f"left/right looks swapped: {check}"

    offs = sorted(moments)
    out = {
        "fps": kick["fps"], "joints": JOINTS, "side_check": check,
        "hand": {"t": [f["offset"] for f in posed],
                 "xyz": [[hand[f["offset"]][n]["xyz"] for n in JOINTS] for f in posed],
                 "estimated": [[int(hand[f["offset"]][n]["status"] != "seen") for n in JOINTS] for f in posed]},
        "auto": {"t": offs, "xyz": [[moments[o][n] for n in JOINTS] for o in offs]},
        "ball": {"t": [f["offset"] for f in frames], "xyz": [f["ball"] for f in frames]},
        "events": [{"type": e["type"], "t": e["offset"]} for e in kick["ball_events"]],
        "takeoff": kick["takeoff"]["offset"],
        "cameras": kick["cameras"],
    }
    (ROOT / "v2/pulisic.json").write_text(json.dumps(out, separators=(",", ":")))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
