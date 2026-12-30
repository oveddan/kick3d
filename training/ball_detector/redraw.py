"""Every ball box redrawn round the whole ball, and half-hidden balls near contact brought back. No network. The same numbers for every clip.
    pipeline/workflow/.venv/bin/python -B training/ball_detector/redraw.py      labels_v1.json (last night's) -> labels_v2.json, redraw.json (what was done to each)
A circle about the size of the shot's open balls (whole.size) is moved until as much of the mask's edge as possible lies on it and none lies outside it. The straight or hollow
cut a foot makes lies inside the circle and costs nothing. A ball blurred along its path keeps the box of its blur: a circle would cut it."""
import collections, functools, json
import cv2, numpy as np
import build, whole
from whole import LABEL, LOOK, NEAR, W, load, mask_of, mid, off, size
RINGS = {k: v for f in sorted((W / "rings").glob("*.json")) for k, v in load(f).items()}
TOL, GROW, OUT, ARC = .08, (.88, .94, 1, 1.06, 1.12), .06, .25    # edge counts as on the circle within TOL of its radius; sizes tried; most mask area outside; least share of the circle seen
CONF, GAP, PATH = .20, 8, .6; NEARBY, BARE, COMMON = 14, .5, .3                                      # colour distance (Lab) to the background; most of the gap that may be bare. To bring one back: SAM 3's confidence; frames to the neighbour; whole balls off the neighbours' path


def even(ring, n=240):
    """The outline as n points at equal steps."""
    p = np.array(ring, float); p = np.vstack([p, p[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; t = np.linspace(0, s[-1], n, endpoint=False); return np.stack([np.interp(t, s, p[:, k]) for k in (0, 1)], 1)


def uncovered(im, P, c, R, seen):
    """Share of the circle outside the mask that looks like the background beside the visible edge, or like the commonest colour round about. High: nothing hides the ball there, so it is not there (a smaller or blurred ball, or the
    circle on the wrong side). Low: something else is in front. None: too few pixels to say."""
    e = int(1.8 * R) + 2; x0, y0 = int(c[0]) - e, int(c[1]) - e; yy, xx = np.mgrid[max(y0, 0):min(y0 + 2 * e, im.shape[0]), max(x0, 0):min(x0 + 2 * e, im.shape[1])]
    if yy.size == 0: return None
    lab = cv2.cvtColor(im[yy[0, 0]:yy[-1, 0] + 1, xx[0, 0]:xx[0, -1] + 1], cv2.COLOR_BGR2LAB).astype(np.float32); d = np.hypot(xx - c[0], yy - c[1]) / R; a = ((np.degrees(np.arctan2(yy - c[1], xx - c[0])) + 180) // 15).astype(int) % 24
    M = np.zeros(yy.shape, np.uint8); cv2.fillPoly(M, [np.int32(np.round((P - [xx[0, 0], yy[0, 0]]) * 16))], 1, shift=4); k = 2 * max(1, int(round(.10 * R))) + 1; M = cv2.dilate(M, np.ones((k, k), np.uint8))
    out, gap = lab[(d > 1.15) & (d < 1.7) & np.isin(a, list(seen)) & (M == 0)], lab[(d < .95) & (M == 0)]
    if len(out) < 8 or len(gap) < 4: return None
    out = out[::max(1, len(out) // 400)]; q = np.sort(np.linalg.norm(gap[:, None] - out[None], axis=2), axis=1)[:, :max(2, len(out) // 20)].mean(1)
    all_ = cv2.cvtColor(cv2.resize(im[max(0, int(c[1] - 6 * R)):int(c[1] + 6 * R) + 1, max(0, int(c[0] - 6 * R)):int(c[0] + 6 * R) + 1], (24, 24), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    common = (np.linalg.norm(gap[:, None] - all_[None], axis=2) < NEARBY).mean(1) > COMMON; return float(((q < NEARBY) | common).mean())


def fit(ring, D, im, near=None):
    """-> dict(c, r, seen: share of the circle's edge that the mask shows, out: share of the mask outside it, bare: see uncovered). near: the place expected from the path, used only
    to settle ties. The best circle to each of eight sides of the mask is tried."""
    P = even(ring); lo, hi = P.min(0), P.max(0); m = P.mean(0)
    def scan(c0, span, step, grow):
        G = np.arange(-span, span + 1e-6, step) * D; C = c0 + np.stack(np.meshgrid(G, G), -1).reshape(-1, 2); L = np.linalg.norm(P[None] - C[:, None], axis=2); S = []
        for g in grow: R = g * D / 2; q = (L - R) / R; S.append(np.exp(-(q / TOL) ** 2).mean(1) - 8 * np.clip(q - TOL / 2, 0, 1).mean(1) - .10 * abs(g - 1) - (.10 * np.linalg.norm(C - near, axis=1) / D if near is not None else 0))
        return C, np.array(S)
    C, S = scan(m, .7, .08, GROW); v = C - m; side = np.where(np.linalg.norm(v, axis=1) < .1 * D, 8, ((np.degrees(np.arctan2(v[:, 1], v[:, 0])) + 202.5) // 45).astype(int) % 8); best = None
    for k in range(9):
        T = np.where(side == k, S, -9e9); g, j = np.unravel_index(int(np.argmax(T)), T.shape)
        if T[g, j] < S.max() - .35: continue
        gs = [GROW[g] + e for e in (-.03, 0, .03)]; C2, S2 = scan(C[j], .09, .02, gs); a, b = np.unravel_index(int(np.argmax(S2)), S2.shape); c, R = C2[b], gs[a] * D / 2
        w = P - c; on = abs(np.linalg.norm(w, axis=1) - R) < TOL * R * 1.5; seen = set(((np.degrees(np.arctan2(w[on, 1], w[on, 0])) + 180) // 15).astype(int) % 24); bare = uncovered(im, P, c, R, seen); t = S2[a, b] - .4 * (bare or 0)
        if best is None or t > best[0]: best = (t, c, R, seen, bare)
    _, c, R, seen, bare = best; Z = 8; o = np.floor(np.minimum(lo, c - R)) - 1; w = np.ceil((np.maximum(hi, c + R) - o + 2) * Z).astype(int); A, B = np.zeros(w[::-1], np.uint8), np.zeros(w[::-1], np.uint8)
    cv2.fillPoly(A, [np.int32((P - o) * Z)], 1); cv2.circle(B, tuple(int(x) for x in (c - o) * Z), int(R * 1.06 * Z), 1, -1)
    return dict(c=c, r=float(R), seen=len(seen) / 24, out=float((A & (1 - B)).sum() / max(1, A.sum())), full=float(A.sum() / Z / Z / (np.pi * R * R)), bare=bare)


@functools.lru_cache(4)
def picture(i): return cv2.imread(str(W / "frames" / (i + ".jpg")))


def redraw(i, box):
    """-> (new box, what was done, numbers)."""
    m = mask_of(i, box); D, n = size(i); g = [q for q in RINGS.get(i, []) if max(abs(a - b) for a, b in zip([*np.min(q["ring"], 0), *np.max(q["ring"], 0)], box)) < 1.5]; w, h = box[2] - box[0], box[3] - box[1]; c = mid(box)
    if not g:
        if m and whole.kind(i) == "open": s = (w + h) / 4; return [c[0] - s, c[1] - s, c[0] + s, c[1] + s], "open, squared (mask not kept)", {}
        return box, "blur, kept", {}
    f = fit(g[0]["ring"], D, picture(i)); t = dict(bare=None if f["bare"] is None else round(f["bare"], 2), seen=round(f["seen"], 2), out=round(f["out"], 3), full=round(f["full"], 2), of=n)
    if f["out"] > OUT: return box, "blur, kept", t
    if f["seen"] < ARC: return box, "too little edge, kept", t
    if f["full"] < .88 and (f["bare"] or 0) > BARE: return box, "nothing in front of it, kept", t
    c, r = f["c"], f["r"]; return [c[0] - r, c[1] - r, c[0] + r, c[1] + r], "whole ball already" if f["full"] >= .88 else "half hidden, redrawn", t


def expected(i, B):
    """Where the neighbours say the ball is: between the two nearest, or on from two earlier or two later ones. All of them; contact bends the path."""
    k = LOOK[i]["frame"]; G = sorted((LOOK[j]["frame"], *mid(b)) for j, b in B.items() if LOOK[j]["shot"] == LOOK[i]["shot"] and j != i); a, z = [g for g in G if k - GAP <= g[0] < k], [g for g in G if k < g[0] <= k + GAP]; out = []
    line = lambda p, q: np.array(p[1:]) + (np.array(q[1:]) - p[1:]) * (k - p[0]) / (q[0] - p[0])
    if a and z: out.append(line(a[-1], z[0]))
    if len(a) > 1: out.append(line(a[-2], a[-1]))
    if len(z) > 1: out.append(line(z[0], z[1]))
    return out


def main():
    rows = json.loads((W / "labels_v1.json").read_text()); N, B = {}, {}; picked = {r["id"]: r for r in load(W / "picked.json")}
    for r in rows:
        if not r["boxes"] or r["boxes"][0][1] != "match": continue
        i, old = r["id"], r["boxes"][0][0]
        if r["clip"] == "pulisic": N[i] = dict(old=old, new=old, what="pulisic: already the size of the known 3D ball, kept"); continue
        new, what, t = redraw(i, old); new = [round(float(v), 1) for v in new]; r["boxes"][0] = [new, "match"]; B[i] = new; N[i] = dict(old=old, new=new, what=what, **t)
    for r in rows:
        for k, (b, kind) in enumerate(r["boxes"]):
            w, h = b[2] - b[0], b[3] - b[1]
            if kind == "play" and min(w, h) >= .82 * max(w, h): c, s = mid(b), (w + h) / 4; r["boxes"][k] = [[round(float(v), 1) for v in (c[0] - s, c[1] - s, c[0] + s, c[1] + s)], kind]; N["%s#%d" % (r["id"], k)] = dict(old=b, new=r["boxes"][k][0], what="open play, squared (mask not kept)")
    back, no = [], {}
    for i in LOOK:
        if i in B or abs(off(i)) > NEAR: continue
        E = expected(i, B); D, n = size(i); d = .22 * LOOK[i]["ppm"]; best = None
        for q in RINGS.get(i, []):
            m = min(whole.FOUND[i], key=lambda m: max(abs(a - b) for a, b in zip(m["box"], [*np.min(q["ring"], 0), *np.max(q["ring"], 0)]))); size_bad = not .5 * d <= m["short"] <= 2.2 * d or m["long"] > (2.4 if LOOK[i]["t"] < 0 else 6) * d; shape_bad = m["area"] / max(1, m["short"] * m["long"]) < .55
            for e in E or [None]:
                f = fit(q["ring"], D, picture(i), e); e_ = None if e is None else float(np.linalg.norm(f["c"] - e) / D); why = "low confidence" if q["conf"] < CONF else "no path" if e is None else "off the path" if e_ > PATH else "not a ball's edge" if f["seen"] < ARC or f["out"] > OUT else "nothing in front of it" if f["full"] < .88 and (f["bare"] or 0) > BARE else "ok"
                t = dict(bare=None if f["bare"] is None else round(f["bare"], 2), conf=q["conf"], off_path=None if e_ is None else round(e_, 2), seen=round(f["seen"], 2), out=round(f["out"], 3), full=round(f["full"], 2), of=n, failed_before=[w for w, x in (("size", size_bad), ("roundness", shape_bad)) if x], dropped_by_eye=i in build.DROP, why=why); key = (why == "ok", q["conf"] - (9 if e_ is None else e_) * .1)
                if best is None or key > best[0]: best = (key, f, t)
        if best is None: no[i] = dict(why="no mask"); continue
        if best[2]["why"] == "ok" and i in build.DROP: best[2]["why"] = "passes, but a look last night had thrown it out"
        if best[2]["why"] != "ok": no[i] = best[2]; continue
        f = best[1]; b = [round(float(v), 1) for v in (f["c"][0] - f["r"], f["c"][1] - f["r"], f["c"][0] + f["r"], f["c"][1] + f["r"])]; back.append(i); N[i] = dict(old=None, new=b, what="brought back", **best[2]); rows = [r for r in rows if r["id"] != i] + [dict(picked[i], boxes=[(b, "match")])]
    (W / "labels_v2.json").write_text(json.dumps(rows)); (W / "redraw.json").write_text(json.dumps(dict(boxes=N, not_back=no), indent=0, default=float)); return N, back, no


def moved(n):
    s = max(abs(a - b) for a, b in zip(n["old"], n["new"])); return s, float(np.linalg.norm(mid(n["old"]) - mid(n["new"]))), s / max(n["old"][2] - n["old"][0], n["old"][3] - n["old"][1])


if __name__ == "__main__":
    N, back, no = main(); by = collections.defaultdict(list)
    for i, n in N.items():
        if n["old"]: by[n["what"]].append(moved(n))
    for k, v in by.items(): v = np.array(v); print("%-45s %4d  side px: median %.1f, 90%% %.1f, most %.1f; centre px: median %.1f, most %.1f; side as share of box: median %.2f" % (k, len(v), *np.percentile(v[:, 0], [50, 90, 100]), np.median(v[:, 1]), v[:, 1].max(), np.median(v[:, 2])))
    print("half hidden", [(i, off(i), n["full"]) for i, n in N.items() if n["what"].startswith("half")]); print("too little", [i for i, n in N.items() if n["what"].startswith("too")]); print("back", [(i, N[i]) for i in back]); print("not back"); [print(" ", i, off(i), v) for i, v in no.items()]
