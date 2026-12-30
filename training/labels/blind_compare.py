"""His marks from nothing (blind/) against his corrected answers for the same pictures, and both against ViTPose's proposal. Reads only.

    python3 -B training/labels/blind_compare.py [--blind DIR]       prints a table, writes work/blind_compare.json

Distances are % of his height ("tall" in proposals.json). Compared where both sides have a position (seen or hidden); hard to tell and not there are counted apart.
"corrected" is the answer as he left it, before the model's review of 2026-12-24 12:35 changed some; "final" is what is in corrections/ now.
If the proposals pulled him, his marks from nothing lie further from ViTPose than his corrected ones do. But two passes of one person also differ
by ordinary click error, so the "left alone" rows hold pull and click error together. This script cannot split them.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]      # select.py would hide Python's own "select"
import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from statistics import median  # noqa: E402

J = lambda p: json.loads(Path(p).read_text())
PARTS = ("hip", "knee", "ankle", "big_toe")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blind", type=Path, default=HERE / "blind")
    ap.add_argument("--corrections", type=Path, default=HERE / "corrections")
    ap.add_argument("--before", type=Path, default=HERE / "corrections_backup_20261224_1235_before_ai_fixes")
    ap.add_argument("--out", type=Path, default=HERE / "work/blind_compare.json")
    a = ap.parse_args()
    prop, rows, swaps, states, n = {q["id"]: q for q in J(HERE / "proposals.json")["pictures"]}, [], [], {}, 0
    for f in sorted(a.blind.glob("*.json")):
        b = J(f)
        if b["status"] != "done":
            continue
        n += 1
        i, q = b["id"], prop[b["id"]]
        final = J(a.corrections / f.name)["joints"]
        corr = J(a.before / f.name)["joints"] if (a.before / f.name).exists() else final
        at = lambda d, k: d[k]["xy"] if k in d and d[k].get("state", "seen") in ("seen", "hidden") else None
        gap = lambda x, y: 100 * math.dist(x, y) / q["tall"] if x and y else None
        for k in b["joints"]:
            m, c, z, v = at(b["joints"], k), at(corr, k), at(final, k), q["joints"][k]["xy"]
            key = "%s / %s" % (b["joints"][k]["state"], corr[k]["state"])
            states[key] = states.get(key, 0) + 1
            rows.append(dict(id=i, joint=k, state=b["joints"][k]["state"], moved=math.dist(corr[k]["xy"], v) > 0.2, blind_corrected=gap(m, c), blind_final=gap(m, z), blind_vitpose=gap(m, v), corrected_vitpose=gap(c, v)))
        for p in PARTS[1:]:                                          # does the pair fit better with left and right exchanged?
            x = [at(b["joints"], s + "_" + p) for s in ("left", "right")]
            y = [at(corr, s + "_" + p) for s in ("left", "right")]
            if all(x) and all(y) and gap(x[0], y[1]) + gap(x[1], y[0]) < 0.7 * (gap(x[0], y[0]) + gap(x[1], y[1])) and max(gap(x[0], y[0]), gap(x[1], y[1])) > 5:
                swaps.append("%s %s" % (i, p))
    if not n:
        raise SystemExit("no finished picture in " + a.blind.name)
    keys = ("blind_corrected", "blind_final", "blind_vitpose", "corrected_vitpose")
    out = dict(pictures=n, table={}, states=states, left_right_exchanged=swaps, rows=rows)
    print("%d pictures. Median %% of his height / how many are over 10%% / joints compared" % n)
    print("%-22s" % "" + "".join("%22s" % k.replace("_", " to ") for k in keys))
    groups = [(p.replace("_", " "), lambda r, p=p: r["joint"].endswith(p)) for p in PARTS]
    groups += [("all", lambda r: True), ("he had moved it", lambda r: r["moved"]), ("he had left it alone", lambda r: not r["moved"]), ("marked hidden", lambda r: r["state"] == "hidden")]
    for name, keep in groups:
        line = {}
        for k in keys:
            e = [r[k] for r in rows if keep(r) and r[k] is not None]
            line[k] = dict(n=len(e), median=round(median(e), 2) if e else None, over10=sum(x > 10 for x in e))
        out["table"][name] = line
        print("%-22s" % name + "".join("%22s" % ("%.1f / %d / %d" % (v["median"], v["over10"], v["n"]) if v["n"] else "-") for v in line.values()))
    print("left and right the other way round (pair fits better exchanged):", ", ".join(swaps) or "none")
    print("states, from nothing / corrected:", states)
    a.out.parent.mkdir(exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
