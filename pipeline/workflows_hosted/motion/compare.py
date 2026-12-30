"""The tables of README.md, from what is stored. Asks nobody.   pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/motion/compare.py"""
import json

import feed
import laptop
import numpy as np

SIDES, FINDER = feed.ROOT / "live/out/motion-sides", feed.ROOT / "live/out/ball-finder/results.jsonl"
load = lambda p: json.loads(p.read_text()) if p.is_file() else None      # noqa: E731


def at(r):
    return {round(t, 3): np.array([[np.nan] * 3 if p is None else p for p in q], float) for t, q in zip(r["times"], r["joints"] or [])} if r else {}


def exchanged(r, by):
    """As pipeline/live/motion_pose_check.py: instants at which the ankles lie nearer to the other leg's of `by`; and how many could be judged."""
    A, B, n, x = at(r), at(by), 0, 0
    for t in set(A) & set(B):
        a, b = (np.linalg.norm(A[t][[15, 16]] - B[t][k], axis=1).mean() for k in ([15, 16], [16, 15]))
        if not np.isnan([a, b]).any():
            n, x = n + 1, x + (b < a)
    return "%d of %d" % (x, n) if n else "-"


def apart(r, by):
    """cm between the 12 body joints of two motions at the instants both have: middle, 9 in 10, worst."""
    A, B = at(r), at(by)
    e = np.array([100 * np.linalg.norm(A[t][5:] - B[t][5:], axis=1) for t in sorted(set(A) & set(B))]).ravel()
    e = e[~np.isnan(e)]
    return "%.1f, %.1f, %.1f" % (np.median(e), np.percentile(e, 90), e.max()) if len(e) else "-"


def motion(r):
    return "%s, %s, %d" % (r["verdict"], (r.get("kicking_foot") or "-").split("_")[0], len(r["times"]) if r["joints"] else 0) if r else "-"


def ball(b):
    c, l = (b or {}).get("contact") or {}, (b or {}).get("launch") or {}
    return "-" if not b else "%s, %s, %s, %s%s" % (b["verdict"], "%d views" % c["n_views"] if c else "-", "%.0f cm" % (100 * c["from_ankle_m"]) if c else "-", "%.1f m/s" % l["speed_ms"] if l else "none", " shown" if l.get("use") else "")


def cost(r):
    steps = {}
    for q in r["requests"]:
        steps.setdefault(q["step"], []).append(q)
    return "%.0f | %d | %s" % (r["seconds"], len(r["calls"]), "; ".join("%s %d x, %.0f s" % (s, len(q), r["spent"][s]) for s, q in steps.items()))


if __name__ == "__main__":
    stored_ball = {}
    for x in map(json.loads, FINDER.read_text().splitlines()):
        stored_ball.setdefault((x["clip"], x["kind"]), x["event"])
    for mode in ("joints", "hosted"):
        print("\n==", mode)
        for clip, name in feed.clips.NAME.items():
            r = load(feed.OUT / mode / (clip + ".json"))
            if not r:
                continue
            live, c, fair = laptop.stored(clip)[2], load(feed.OUT / "laptop" / (clip + "-c.json")), load(SIDES / (clip + "-ours-c-1-window.seq.json"))
            m = r["motion"]
            print("\n%s | hosted: %s" % (name, motion(m)), "| in block", m.get("seconds_in_block"), "s")
            for n, by in (("stored live", live), *((("laptop c, same pictures", c), ("stored c, other cameras", fair)) if mode == "hosted" else ())):
                print("   against %-24s %-22s exchanged %-9s apart cm (middle, 9 in 10, worst) %-18s digit for digit: %s" % (n, motion(by), exchanged(m, by), apart(m, by), bool(by and by["joints"] == m["joints"] and by["times"] == m["times"])))
            print("   ball hosted %s | without streaks %s | sam3 asked %s" % (ball(r["ball"]), ball(r.get("ball_without_streaks")), r.get("asked_sam3")), "|", (r["ball"] or {}).get("why"))
            print("   ball stored live sam3 %s | stored live both %s" % (ball(stored_ball.get((clip, "sam3"))), ball(stored_ball.get((clip, "both")))), "| laptop both on motion c %s" % ball(load(feed.OUT / "laptop" / (clip + "-c-ball.json"))) if mode == "hosted" else "")
            print("   seconds | requests |", cost(r))
        if mode == "hosted":
            print("\nlaptop c against stored live:", {k: (exchanged(load(feed.OUT / "laptop" / (k + "-c.json")), laptop.stored(k)[2]), apart(load(feed.OUT / "laptop" / (k + "-c.json")), laptop.stored(k)[2])) for k in feed.clips.NAME})
