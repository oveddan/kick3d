"""Raw keypoint error, before any solver: distance from a detected point to where the hand camera puts that pitch point (hand cameras are not ground truth).
Every detection is counted, also one the model puts outside the picture (the solver gets those too). It has an error only when the hand camera puts its
pitch point inside the picture. Which goal the ids are read against is picked per frame with the hand camera, which helps every model."""
import json
from collections import defaultdict
import numpy as np
import schema as S
from shots import CONTACT, hand
from rf import DEV, W
FR = json.loads((S.ROOT / "pipeline/autocam/work/frames.json").read_text())


def best(a): p = (a or {}).get("predictions") or []; return max(p, key=lambda q: q["confidence"])["keypoints"] if p else []


def seen(cam, P):
    """Pixels, and whether each point is in front of the camera, inside the picture and inside the range where the lens formula holds."""
    c = (P - cam.position) @ cam.rotation.T; r = np.hypot(*(c[:, :2] / np.where(c[:, 2:] > .3, c[:, 2:], 1)).T); lim = 9 if cam.k1 >= 0 else .9 / np.sqrt(-3 * cam.k1)
    p = np.nan_to_num(cam.project(P), nan=1e5); front = (c[:, 2] > .3) & (r < lim); return p, front & (p >= 0).all(1) & (p < [1920, 1080]).all(1)


def errors(a, cam, thr, arc=7.32):
    """[(id, conf, px error or None if the hand camera does not see that point)], for whichever goal the ids fit better (the model may call our goal the far one), n visible per hand, which goal"""
    k = [q for q in best(a) if q["confidence"] >= thr]; opt = []
    for n, f in (("near", lambda P: P), ("far", S.turn)):
        p, v = seen(cam, f(S.points(arc))); e = [(q["class_id"], q["confidence"], float(np.hypot(*(p[q["class_id"]] - [q["x"], q["y"]]))) if v[q["class_id"]] else None) for q in k]
        opt.append((sum(min(x[2], 300) if x[2] is not None else 300 for x in e), n, e, int(v.sum())))
    o = min(opt, key=lambda o: o[0]); return o[2], o[3], o[1]


def table(ans, thr, rows, arc=7.32):
    E, wrong, n, vis = [], 0, 0, 0
    for e in rows:
        r, v, _ = errors(ans.get(f"{e['clip']}_{e['frame']}"), hand(e["clip"], e["shot"], e["off"])[0], thr, arc); n += len(r); vis += v; E += [x[2] for x in r if x[2] is not None]; wrong += sum(x[2] is None for x in r)
    q = lambda f: round(float(f), 1) if E else None      # noqa: E731
    return dict(frames=len(rows), points=n, points_visible_by_hand=vis, not_in_picture_by_hand=wrong, median_px=q(np.median(E) if E else 0), p90_px=q(np.percentile(E, 90) if E else 0), within_10px=sum(x < 10 for x in E), within_30px=sum(x < 30 for x in E))


if __name__ == "__main__":
    for f in sorted(W.glob("*[a-z]*_[0-9]*.json")):
        ans = json.loads(f.read_text())
        for thr in (.05, .3, .5, .7):
            print(f.stem, thr, "dev all:", table(ans, thr, [e for e in FR if (e["clip"], e["shot"]) in DEV]))
        for s in sorted(DEV): print("    ", s, table(ans, .5, [e for e in FR if (e["clip"], e["shot"]) == s]))
