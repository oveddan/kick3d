"""TEST 3. The unsolved Ronaldo tight shot: do flow links hold through its pans, and what is there to anchor on?
    uv run -q --with matplotlib python experiments/camera/flow/test_tight.py     -> tight.json, sheets/tight_*.jpg
"""
import json
from test_gaps import *  # noqa: F401,F403

if __name__ == "__main__":
    a, b, kick = 1514, 1933, 1732; v = Video(RON); L = {m: Links("ronaldo_tight", v, m, 0.0, [UEFA]) for m in ("grass", "all")}
    st = {}
    for m, l in L.items():
        for k in range(a, b):
            p, q = l.get(k, k + 1); st.setdefault(m, []).append((k, len(p), round(relative(p, q, 9000., 0.)[2], 2) if len(p) >= 12 else None, round(float(np.median(np.linalg.norm(p - q, axis=1))), 1) if len(p) else None))
        l.save()
    out = {m: dict(links=len(s), under_20_points=[x[0] for x in s if x[1] < 20], under_60_points=[x[0] for x in s if x[1] < 60], points_median=int(np.median([x[1] for x in s])),
                   rms_median=float(np.median([x[2] for x in s if x[2] is not None])), rms_max=max(x[2] for x in s if x[2] is not None), pan_px_per_frame_max=max(x[3] for x in s if x[3] is not None)) for m, s in st.items()}
    # agreement of the two point sets (and of chained against long links) from a possible anchor to the kick; focal assumed
    def go(l, a0, sk, f=9000., end=kick):
        c = carry(l, Camera(f, np.eye(3), np.zeros(3), SIZE), a0, end, skips=sk); return c.get(end, (None,))[0]
    G = np.array([(x, y) for x in (400, 960, 1520) for y in (250, 540, 830)], float); out["to_kick"] = {}
    for a0, end in ((1584, kick), (1668, kick), (1688, kick), (1696, kick), (1720, 1732), (1720, 1744), (1720, 1756)):
        c = {n: go(L[m], a0, sk, end=end) for n, m, sk in (("grass_chain", "grass", (1,)), ("grass_long", "grass", (1, 5)), ("all_chain", "all", (1,)), ("all_long", "all", (1, 5)))}
        c["grass_chain_f6000"] = go(L["grass"], a0, (1,), 6000., end)
        base = c["grass_chain"]; r = {}
        for n, x in c.items():
            if x is None or base is None: r[n] = None; continue
            # compare where each says the kick picture's points were in the anchor picture
            y = lambda cam: (lambda d: cam_f(cam) * d[:, :2] / d[:, 2:])(cam.rays(G))
            cam_f = lambda cam: 6000. if n.endswith("6000") and cam is x else 9000.
            r[n] = round(float(np.median(np.linalg.norm(y(x) - y(base), axis=1))), 1)
        zoom = None if base is None else round(base.focal / 9000, 2)
        out["to_kick"][f"{a0}-{end}"] = dict(difference_from_grass_chain_px=r, zoom_change=zoom, moved_px=None if base is None else round(float(np.linalg.norm(rotvec(base.rotation))) * 9000)); print(a0, out["to_kick"][f"{a0}-{end}"])
    for l in L.values(): l.save()
    print({m: {k: v for k, v in out[m].items()} for m in ("grass", "all")}); (CACHE / "tight.json").write_text(json.dumps(out, indent=1))
    (HERE / "sheets").mkdir(exist_ok=True)
    for name, ks in dict(whole=range(a, b + 1, 12), goal=range(1578, 1602, 2), corner=range(1660, 1708, 4), kick=range(1712, 1760, 4)).items():
        w, h, n = (480, 270, 6) if name == "whole" else (800, 450, 3); t = []
        for k in ks:
            im = cv2.resize(v.get(k), (w, h), interpolation=cv2.INTER_AREA); cv2.putText(im, str(k), (6, h - 8), 0, .8, (0, 0, 255), 2); t.append(im)
        t += [np.zeros_like(t[0])] * (-len(t) % n); cv2.imwrite(str(HERE / f"sheets/tight_{name}.jpg"), np.vstack([np.hstack(t[i:i + n]) for i in range(0, len(t), n)]))
