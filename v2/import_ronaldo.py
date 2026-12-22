"""python3 v2/import_ronaldo.py -> v2/ronaldo.json   (run it again whenever ronaldo/auto/fit/body.json changes)

Reads the body and the pitch size; positions are not changed. The ball path is added when ronaldo/auto/viewer/data.js has one.
"""
import datetime
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BODY, PITCH = ROOT / "ronaldo/auto/fit/body.json", ROOT / "ronaldo/pitch.json"
SUMMARY, VIEWER = ROOT / "ronaldo/auto/fit/summary.md", ROOT / "ronaldo/auto/viewer/data.js"
OUT = ROOT / "v2/ronaldo.json"
JOINTS = ["head", "neck"] + [f"{s}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe") for s in ("left", "right")]


def convert(body, pitch):
    """body.json + pitch.json -> the page's format. Raises ValueError with a plain message if the layout is not as expected."""
    missing = [k for k in ("units", "time", "joints", "t", "xyz") if k not in body]
    if missing:
        raise ValueError(f"body.json has no {', '.join(missing)}; it has: {', '.join(body)}")
    if "seconds" not in body["time"]:
        raise ValueError(f"expected time in seconds from contact, got: {body['time']}")
    for words in ("metres", "origin mid goal line", "x into the pitch", "y along the goal line", "z up"):
        if words not in body["units"]:
            raise ValueError(f"'{words}' is not in the stated frame: {body['units']}")
    lost = set(JOINTS) - set(body["joints"])
    if lost:
        raise ValueError(f"joints missing: {sorted(lost)}")
    t, order = body["t"], [body["joints"].index(n) for n in JOINTS]
    if len(t) < 2 or len(body["xyz"]) != len(t) or any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError("t must increase and have one entry per body")
    for f in body["xyz"]:
        if len(f) != len(body["joints"]) or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in f):
            raise ValueError("every moment needs a finite x, y, z for every joint")
    out = {"joints": JOINTS, "pitch": {"length": pitch["length_m"], "width": pitch["width_m"]},
           "auto": {"t": t, "xyz": [[f[i] for i in order] for f in body["xyz"]]}}
    if "n_shots" in body:   # fewer than two shots: filled in from neighbouring moments and bone lengths
        shots = body["n_shots"]
        if len(shots) != len(t) or any(len(n) != len(body["joints"]) for n in shots):
            raise ValueError("n_shots needs one row per moment and one count per joint")
        out["auto"]["estimated"] = [[int(n[i] < 2) for i in order] for n in shots]
        out["auto"]["shots"] = [[n[i] for i in order] for n in shots]
        out["n_views"] = len(body.get("shots", [])) or None
    if "median_error_pct_height" in body:   # per moment and joint: median miss in the pictures the fit kept within 20 ms, % of his height; None = none kept
        miss = body["median_error_pct_height"]
        if len(miss) != len(t) or any(len(m) != len(body["joints"]) for m in miss):
            raise ValueError("median_error_pct_height needs one row per moment and one value per joint")
        out["auto"]["miss_pct"] = [[m[i] for i in order] for m in miss]
    return out


def point(p):
    return isinstance(p, list) and len(p) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)


def ball_path(seq, body_t):
    """The viewer's ball path, checked: increasing times inside the body's range, one finite x, y, z for each."""
    t, xyz = seq["t"], seq["ball"]
    if len(t) < 2 or len(xyz) != len(t):
        raise ValueError("ball and t lengths differ, or fewer than two entries")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in t) or any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError("ball times must be finite and increasing")
    if t[0] < body_t[0] - 1e-6 or t[-1] > body_t[-1] + 1e-6:
        raise ValueError(f"ball times {t[0]} to {t[-1]} are outside the body's {body_t[0]} to {body_t[-1]}")
    if not all(map(point, xyz)):
        raise ValueError("every ball position needs a finite x, y, z")
    return {"t": t, "xyz": xyz}


def main():
    for p in (BODY, PITCH):
        if not p.exists():
            sys.exit(f"Not ready: {p.relative_to(ROOT)} does not exist yet. Nothing was written.")
    try:
        out = convert(json.loads(BODY.read_text()), json.loads(PITCH.read_text()))
    except (ValueError, KeyError) as e:
        sys.exit(f"Cannot convert {BODY.relative_to(ROOT)}: {e}. Nothing was written.")
    out["made"] = datetime.datetime.fromtimestamp(BODY.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    try:
        used = json.loads(BODY.read_text()).get("pictures", {}).get("used")
    except (ValueError, AttributeError):
        used = None
    m = re.search(r"Answers read: (\d+)", SUMMARY.read_text()) if SUMMARY.exists() else None
    if used is not None:
        out["pictures"] = int(used)
    elif m:
        out["pictures"] = int(m[1])
    try:
        s = VIEWER.read_text()
        seq = json.loads(s[s.index("{"):].strip().rstrip(";"))
        out["ball"] = ball_path(seq, out["auto"]["t"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"No ball path added ({e}).")
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(out['auto']['t'])} moments, {out['auto']['t'][0]} to {out['auto']['t'][-1]} s, "
          f"from {out.get('pictures', '?')} pictures, ball path: {'ball' in out}.")


if __name__ == "__main__":
    main()
