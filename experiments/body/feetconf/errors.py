"""Model's 2D foot error against the by-eye marks, one row per marked foot joint. Marks are read here and nowhere in features.py. -> list used by study.py and fits.py; run alone it prints counts."""
import json, pickle
import numpy as np
from features import Q, C, FK, ROOT, HERE, OUT, stamp
CA = HERE / "cache"; CA.mkdir(exist_ok=True)
KN = {"kick_ank": ("right", "ankle"), "kick_toe": ("right", "toe"), "trail_ank": ("left", "ankle"), "trail_toe": ("left", "toe")}


def pulisic_marks():
    """{(view, offset, side, joint): (xy, mark sd px as one number)}; foot_dense and trail_dense first, then the contact-frame and late marks."""
    M = {}
    for f in ("foot_dense", "trail_dense", "legs_late_dense"):
        d = json.loads((ROOT / f"experiments/first_kick/marks/bicycle/{f}.json").read_text()); c = d["contact_frames"]
        for m in d["marks"]:
            if m["joint"] in KN and m["view"] in FK.VIEWS and m["offset"] % 2 == 0 and m["offset"] <= 30 and m.get("frame", c[m["view"]] + m["offset"]) == c[m["view"]] + m["offset"]:
                s = m.get("sigma") or float(np.sqrt((m["sigma_along"] ** 2 + m["sigma_across"] ** 2) / 2)); M.setdefault((m["view"], m["offset"], *KN[m["joint"]]), (np.array(m["xy"], float), s, f, m.get("sigma") is None))
    j = json.loads((ROOT / "experiments/first_kick/marks/bicycle/joints_v3.json").read_text())
    for v in FK.VIEWS:
        for n, k in KN.items():
            if n in j[v]: M.setdefault((v, 0, *k), (np.array(j[v][n]["xy"], float), j[v][n]["sigma"], "joints_v3", False))
    return M


def ronaldo_flips():
    f = CA / "flips.pkl"
    z = pickle.loads(f.read_bytes()) if f.exists() else {}
    if z.get("stamp") != stamp(): F = Q.fit(); z = dict(stamp=stamp(), flips={p["e"]["id"]: int(x) for p, x in zip(F.P, F.flip[:, 0])}); f.write_bytes(pickle.dumps(z))
    return z["flips"]


def table():
    """Every feature row, with 'fed' side and, where marked, mark / d (model minus mark, px) / sd of the mark."""
    z = json.loads(OUT.read_text()); assert z.get("stamp") == stamp(), "features.py must be run again"; R = z["rows"]; fl = ronaldo_flips(); pm = pulisic_marks(); mk = Q.marks(); O = {"left": "right", "right": "left"}
    for r in R:
        r["fed"] = r.pop("fed_pulisic") if r["clip"] == "pulisic" else (O[r["side"]] if fl.get(r["id"], 0) else r["side"]); m = None
        if r["clip"] == "pulisic": m = pm.get((r["shot"], r["key"], r["fed"], r["joint"]))
        elif r["shot"] in ("side_slow", "pitch_level"):
            q = mk[r["shot"]].get(str(r["key"])); n = f"{r['fed']}_{r['joint']}"
            if q and n in q["marks"]: m = (np.array(q["marks"][n]), 6. if n in q["soft"] else 2., "marks_side", n in q["soft"]); r["half"] = q["half"]
        if m: r["mark"] = m[0]; r["d"] = np.array(r["xy"]) - m[0]; r["sm"] = m[1]; r["src"] = m[2]; r["blurred"] = m[3]
    by = {(r["clip"], r["id"], r["fed"], r["joint"]): r for r in R}
    for r in R:                                                                             # would the other naming of the legs fit the marks better?
        if "d" not in r: continue
        a = [by[r["clip"], r["id"], s, j] for s in O for j in ("ankle", "toe") if "d" in by[r["clip"], r["id"], s, j]]; b = [by[r["clip"], r["id"], O[q["fed"]], q["joint"]] for q in a]
        r["swap_better"] = int(sum(np.linalg.norm(np.array(z["xy"]) - q["mark"]) for q, z in zip(a, b)) < .7 * sum(np.linalg.norm(q["d"]) for q in a))
    return R


def extend(rows, a):
    """Toe error after moving the model's big-toe point outward along its own ankle-toe line by a x foot length: the mark is the tip of the boot."""
    return np.array([np.linalg.norm(r["d"] + (a * (np.array(r["xy"]) - r["ankle"]) if r["joint"] == "toe" else 0)) for r in rows])


if __name__ == "__main__":
    R = table(); M = [r for r in R if "d" in r]
    for c in ("ronaldo", "pulisic"):
        for s in sorted({r["shot"] for r in M if r["clip"] == c}):
            for j in ("ankle", "toe"):
                q = [r for r in M if r["clip"] == c and r["shot"] == s and r["joint"] == j]; e = np.array([np.linalg.norm(r["d"]) for r in q]); H = np.array([r["H"] for r in q])
                fwd = [float(-r["d"] @ (np.array(r["xy"]) - r["ankle"]) / (np.linalg.norm(np.array(r["xy"]) - r["ankle"]) ** 2)) for r in q] if j == "toe" else [0]
                print(c, s, j, "n", len(q), "px med/mean/p90 %.1f %.1f %.1f" % (np.median(e), e.mean(), np.percentile(e, 90)), "%%H med %.1f p90 %.1f" % (np.median(e / H) * 100, np.percentile(e / H, 90) * 100), "mark sd %H", round(np.median([r["sm"] / r["H"] for r in q]) * 100, 1), "extension med", round(float(np.median(fwd)), 2), "swap_better", sum(r["swap_better"] for r in q))
        q = [r for r in M if r["clip"] == c and r["joint"] == "toe"]; print(c, "toe err px by extension", {a: (round(float(np.median(extend(q, a))), 1), round(float(extend(q, a).mean()), 1)) for a in (0, .1, .2, .3, .4, .5)})
    for r in M:
        if r["clip"] == "pulisic" and np.linalg.norm(r["d"]) / r["H"] > .1: print(r["shot"], r["key"], r["fed"], r["joint"], "err %.0f px H %.0f sd %.0f" % (np.linalg.norm(r["d"]), r["H"], r["sm"]), r["src"], "swap", r["swap_better"])
