"""The tables of README.md from hold.json and refused.json."""
import json
from pathlib import Path
H = json.loads(Path(__file__).with_name("hold.json").read_text())
for f in ("used", "A", "B", "C"):
    print("\n==", f)
    for c, v in H.items():
        for n, r in v.items():
            if r.get("failed"):
                print(c, n, r["failed"]) if f == "used" else None
                continue
            g = r.get(r["used"] if f == "used" else f)
            if g:
                p = lambda x: "-" if x is None else "%.0f px %.0f%%" % tuple(x)       # noqa: E731
                print("%-10s %2s %s | %3.0f m, %3d px | paint cam miss %4.1f%%, fit %4.1f%% %s x%.2f | off %5.1f m %4.0f%% dir %5.1f dist x%.2f focal %+4.0f%% | lines %s | ball %s worst %s%% | sd %.0f%% other %s | %s" % (c, n, r["used"] if f == "used" else f, g["distance_m"], g["tall_px"], r["paint_miss_pct"], g["miss_pct"],
                      g["naming"], g.get("speed") or 1, g["apart_m"], 100 * g["apart_rel"], g["direction_deg"], g["distance_ratio"], g["focal_pct"], p(g["markings_line"]), p(g["ball"]), g["ball_worst_pct"], min(999, 100 * g["sd_rel"]), g["other"] and round(g["other"], 1), "ACCEPTED" if not g["why_not"] else "; ".join(g["why_not"])))
