"""The comparison from the stored answers; asks nothing. Prints the table and writes results.json (one row per shot)."""
import json

import shots

OUT, WAYS = shots.OUT, ("live", "halving", "halving_spread", "sheets", "one_request")
rows = {(s["clip"], s["n"]): dict(clip=s["clip"], n=s["n"], tuned_on=(s["clip"], s["n"]) in shots.TUNED_ON, weak=s["clip"] in shots.WEAK, truth=s["truth"], coarse=s["coarse"], live=s["live"])
        for c in shots.clips.NAME for s in shots.shots(c)}
cost = {}
for way in WAYS[1:4]:
    for part in ("dev", "rest"):
        p = OUT / ("%s_%s.json" % (way, part))
        for r in json.loads(p.read_text()) if p.is_file() else []:
            rows[r["clip"], r["n"]][way] = r["frame"]
            cost.setdefault((way, r["clip"]), []).append((r["calls"] + 1, r["seconds"]))
for k, row in rows.items():
    r = json.loads((OUT / "exact" / ("%s_%d.json" % k)).read_text())
    row.update(one_request=r["frame"], kicker_box=r["kicker_box"], why=r["why"], confidence=r["confidence"], pictures=r["frames"], megabytes=r["megabytes"])
    cost.setdefault(("one_request", k[0]), []).append((4, r["seconds"]))


def cell(some, way):
    some = [r for r in some if way in r]
    if not some:
        return "-"
    known = [r for r in some if r["truth"] is not None]
    return "%d/%d given, %d/%d right" % (sum(r[way] is not None for r in some), len(some), sum(r[way] is not None and abs(r[way] - r["truth"]) <= 2 for r in known), len(known))


R = list(rows.values())
for name, some in [(c, [r for r in R if r["clip"] == c]) for c in shots.clips.NAME] + [("strong, tuned on", [r for r in R if not r["weak"] and r["tuned_on"]]), ("strong, not tuned on", [r for r in R if not r["weak"] and not r["tuned_on"]]), ("strong, all", [r for r in R if not r["weak"]])]:
    print("| %s | %s |" % (name, " | ".join(cell(some, w) for w in WAYS)))
for w in WAYS[1:]:
    v = [x for (a, _), l in cost.items() if a == w for x in l]
    print(w, "calls with the coarse one %.1f, seconds mean %.0f median %.0f" % (sum(c for c, _ in v) / len(v), sum(s for _, s in v) / len(v), sorted(s for _, s in v)[len(v) // 2]))
    print("   per clip", {c: "%.1f calls %.0f s" % tuple(sum(x[i] for x in cost[w, c]) / len(cost[w, c]) for i in (0, 1)) for c in shots.clips.NAME if (w, c) in cost})
for w in WAYS[1:]:
    both = [r for r in R if r.get(w) is not None and r["live"] is not None]
    print(w, "within 2 frames of the live answer:", {c: "%d/%d" % (sum(abs(r[w] - r["live"]) <= 2 for r in both if r["clip"] == c), sum(r["clip"] == c for r in both)) for c in shots.clips.NAME})
    print("   given but wrong, by a strong label:", [(r["clip"], r["n"], r[w] - r["truth"]) for r in R if not r["weak"] and r["truth"] and r.get(w) is not None and abs(r[w] - r["truth"]) > 2], "none given:", [(r["clip"], r["n"]) for r in R if r["truth"] and w in r and r[w] is None])
# the kicker's box against the joints of the live chain's pose model, where both speak of the same moment
inside = []
for c in shots.clips.NAME:
    h, w = shots.film(c).grab([10])[10].shape[:2]
    for e in shots.clips.events(c, True):
        r = rows.get((c, e.get("shot")))
        if e["step"] == "joints" and e.get("xy") and r and r["kicker_box"] and abs(r["one_request"] - e["frame"]) <= 2:
            y0, x0, y1, x1 = r["kicker_box"]
            my, mx = 0.1 * (y1 - y0), 0.1 * (x1 - x0)
            ok = sum(x0 - mx <= x / w * 1000 <= x1 + mx and y0 - my <= y / h * 1000 <= y1 + my for x, y in e["xy"][:17]) / 17
            inside.append((c, e["shot"], round(ok, 2)))
inside = list({x[:2]: x for x in inside}.values())
print("kicker box: shots compared %d, 12 or more of 17 joints inside: %d; the others:" % (len(inside), sum(x[2] >= 0.7 for x in inside)), [x for x in inside if x[2] < 0.7])
(shots.HERE / "results.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in R) + "\n]\n")
