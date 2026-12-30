"""Question 3, second half. The chain's paint check knows the markings near the goal but not the halfway line and the centre circle, which are
most of what a camera sees at the pass. Here the same paint search and the same turn-and-zoom fit (camera place and lens held) are run with those
two added. Test: fit without the circle, then measure how far the circle's paint is from where that camera puts it, and the same for halfway.
Needs out/cams.pkl. Writes out/cams_at_pass.pkl {shot: {frame: camera}} and out/refine.json."""
import json
import pickle

from shared import OUT, cv2, np, video

import solve
solve.warm()
import assign as A  # noqa: E402
import paint  # noqa: E402
import ptz_track as track  # noqa: E402
from cameras import PASS  # noqa: E402
from common import T  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

MINE = [n for n in paint.NAMES if n not in ("corner_arc", "penalty_spot") + tuple(paint.POSTS)] + ["halfway", "circle_near", "circle_far"]
_points3 = paint.points3


def points3(name, n=400):
    if name.startswith("circle"):       # in two halves, so that a hidden part does not cost all of it
        t = np.linspace(0, 2 * np.pi, n) if name == "circle_all" else np.linspace(-np.pi, 0, n) if name == "circle_near" else np.linspace(0, np.pi, n)
        return np.column_stack([52.5 + 9.09 * np.cos(t), 9.09 * np.sin(t), 0 * t])
    return _points3(name, n)


paint.points3 = points3


def miss(cam, name, p):
    q = cam.project(points3(name, 3000))
    q = q[np.isfinite(q).all(1)]
    n = np.linalg.norm(p[:, None] - q[None], axis=2).argmin(1)
    n = np.clip(n, 1, len(q) - 2)
    d = q[n + 1] - q[n - 1]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    e = p - q[n]
    return e[:, 0] * -d[:, 1] + e[:, 1] * d[:, 0]


def found(im, cam, reach):
    out = {}
    for n in MINE:
        try:
            p = paint.snap(im, cam, n, reach=reach)
        except Exception:  # noqa: BLE001
            p = None
        if p is not None and len(p):
            out[n] = np.asarray(p)[:: max(1, len(p) // 60)]
    return out


def pull(cam, feats):
    def res(x):
        c = track.turned(cam, x)
        return np.concatenate([np.nan_to_num(miss(c, n, p), nan=1e3) / np.sqrt(len(p)) for n, p in feats.items()])
    return track.turned(cam, least_squares(res, np.zeros(4), x_scale=[1e-3] * 4, loss="soft_l1", f_scale=1.0, max_nfev=40).x)


def rms(cam, n, p):
    return round(float(np.sqrt(np.mean(miss(cam, n, p) ** 2))), 2)


def refine(im, cam0, reaches=(20, 10, 6)):
    cam, feats = cam0, {}
    for r in reaches:
        feats = found(im, cam, r)
        if len(feats) < 2:
            return None, dict(markings=sorted(feats))
        cam = pull(cam, feats)
    held = {}
    for what in ("circle", "halfway"):
        rest = {n: p for n, p in feats.items() if not n.startswith(what)}
        if len(rest) >= 2 and len(rest) < len(feats):
            c = pull(cam0, rest)
            held[what] = {n: rms(c, n, p) for n, p in feats.items() if n.startswith(what)}
    return cam, dict(markings=sorted(feats), px={n: rms(cam, n, p) for n, p in feats.items()}, moved_px=round(track.moved(cam0, cam), 1), left_out_px=held)


if __name__ == "__main__":
    v, kept = video(), pickle.load(open(OUT / "cams.pkl", "rb"))
    out, final = {}, {}
    for s, f in PASS.items():
        if f not in kept[s]:
            continue
        cams = {k: track.from_json(c) for k, c in kept[s].items() if f - 80 <= k <= f + 12}
        at = sorted({k for k in range(f - 78, f + 13, 6) if k in cams} | {f})
        pics, good, rows = v.grab(at), {}, {}
        # corrections change slowly: each picture starts from the correction of its neighbour, outwards from the pass
        for k in sorted(at, key=lambda k: abs(k - f)):
            c = cams[k]
            if good:
                c = track.correct({k: c, **{m: cams[m] for m in good}}, good)[k]
            new, rows[k] = refine(pics[k], c, (20, 10, 6) if not good else (8, 6))
            rows[k]["against_followed_px"] = None if new is None else round(track.moved(cams[k], new), 1)
            if new is not None and max(rows[k]["px"].values()) < 2.5:
                good[k] = new
        final[s] = {k: track.to_json(c) for k, c in track.correct(cams, good).items()}
        out[s] = dict(pictures=len(at), pulled=len(good), rows=rows)
        print(s, f, "pulled %d of %d" % (len(good), len(at)), rows[f])
        im = pics[f].copy()
        c = track.from_json(final[s][f])
        for n in MINE:
            q = c.project(points3(n, 600))
            q = q[np.isfinite(q).all(1) & (np.abs(q - [960, 540]) < [960, 540]).all(1)]
            for a in q:
                cv2.circle(im, tuple(int(x) for x in a), 1, (0, 0, 255), -1)
        cv2.imwrite(str(OUT / f"refined_{s}.jpg"), im)
    pickle.dump(final, open(OUT / "cams_at_pass.pkl", "wb"))
    (OUT / "refine.json").write_text(json.dumps(out, indent=1))
