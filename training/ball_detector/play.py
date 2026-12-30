"""More pictures from play outside the kick shots (Vinicius, De Bruyne, Ronaldo): whole pictures to SAM 3, one a call. -> work/play.json, work/play_N.jpg to look at
    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B training/ball_detector/play.py"""
import json
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
import ask, pick, sheet
SPANS = dict(pfof=[(673, 1410, 40), (1640, 1865, 8), (2715, 3020, 8)], rnvd=[(690, 815, 5)], ronaldo=[(1518, 1735, 6), (1950, 2215, 6)])

if __name__ == "__main__":
    ask.CAP = 900; held, rows = pick.held_out(), []
    for clip, spans in SPANS.items():
        v = pick.S["clips"][clip]["video"]; want = {f for a, b, s in spans for f in range(a, b, s) if not any(abs(f - h) <= 2 for h in held[v])}; cap = cv2.VideoCapture(str(pick.ROOT / v))
        for f in range(max(want) + 1):
            cap.grab()
            if f in want: i = "%s_play_%05d" % (clip, f); cv2.imwrite(str(pick.F / (i + ".jpg")), cap.retrieve()[1], [1, 93]); rows.append(dict(id=i, clip=clip, shot=clip + "_play", video=v, frame=f, t=None, crop=[420, 0, 1080]))
    # two square crops a picture, so nothing is squeezed and the ball stays large enough: left and right, two pictures to a call would shrink it, so one call each half
    halves = [dict(r, id=r["id"] + s, real=r["id"], crop=[x, 0, 1080]) for r in rows for s, x in (("~l", 0), ("~r", 840))]
    read = cv2.imread; cv2.imread = lambda p, *a: read(p.replace("~l", "").replace("~r", ""), *a)
    with ThreadPoolExecutor(6) as pool: got = list(pool.map(lambda h: (h, ask.ask([h])), halves))
    found = {}
    for h, a in got:
        for m in (a or dict(found={h["id"]: []}))["found"][h["id"]]:
            b = m["box"]; c = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]; side = max(b[2] - b[0], b[3] - b[1]); L = found.setdefault(h["real"], [])
            if (h["id"].endswith("~l") and b[2] > 1077) or (h["id"].endswith("~r") and b[0] < 843): continue          # cut by the edge of this half: the other half has it whole
            if m["conf"] >= .5 and side < 150 and m["area"] > .5 * m["short"] * m["long"] and not any(abs(o["c"][0] - c[0]) + abs(o["c"][1] - c[1]) < 25 for o in L): L.append(dict(box=b, conf=m["conf"], c=c))
    for r in rows: r["balls"] = sorted(found.get(r["id"], []), key=lambda o: -o["conf"])
    (pick.HERE / "work/play.json").write_text(json.dumps(rows)); T = []
    for r in rows:
        for n, o in enumerate(r["balls"]): b = o["box"]; e = max(80, 4 * max(b[2] - b[0], b[3] - b[1])); T.append(("%s" % r["id"], [o["c"][0] - e / 2, o["c"][1] - e / 2, e], [(b, (0, 255, 0) if n == 0 else (255, 0, 255), "%d %.2f" % (n, o["conf"]))]))
    print(len(rows), "pictures", sum(bool(r["balls"]) for r in rows), "with", len(T), "boxes; calls", ask.calls()); [sheet.tiles(T[k:k + 120], "play_%d.jpg" % (k // 120), 12, 160) for k in range(0, len(T), 120)]
