"""Question 3, third step. The stored place and lens of each camera were found from the goal end only; carried to the centre circle they miss by some px.
A broadcast camera does not move, so one place and one lens per shot are fitted to painted lines at BOTH ends of the pan (turn and zoom free in every
picture), starting from the followed cameras. Writes out/joint.pkl {shot: {frame: camera}} for the pass window and out/joint.json."""
import json
import pickle

from refine import OUT, PASS, MINE, cv2, found, miss, np, points3, rms, track
from refine import least_squares
from shared import cameras, video
from pitchcam.ptz import image_kd, ptz_camera


def make(base, place, kd, x):
    R = cv2.Rodrigues(np.asarray(x[1:4], float))[0] @ base.rotation
    return ptz_camera(np.asarray(place, float), R, base.focal * np.exp(x[0]), base.size, kd)


def fit(cams, feats, rounds=1):
    """cams, feats: {frame: ...}. -> {frame: camera} with one place and lens."""
    ks = sorted(cams)
    p0 = np.mean([cams[k].position for k in ks], axis=0)
    kd0 = float(np.mean([image_kd(cams[k]) for k in ks]))

    def one(k, g, x):
        c = make(cams[k], p0 + g[:3], kd0 + g[3] * 0.01, x * 1e-3)
        return np.concatenate([np.clip(np.nan_to_num(miss(c, n, p), nan=1e3), -500, 500) / np.sqrt(len(p)) for n, p in feats[k].items()])

    def res(z):
        return np.concatenate([one(k, z[:4], z[4 + 4 * i:8 + 4 * i]) for i, k in enumerate(ks)] + [z[:3] / 30, z[3:4] / 3])

    def jac(z):
        parts, h = [], 1e-3
        for i, k in enumerate(ks):
            g, x = z[:4], z[4 + 4 * i:8 + 4 * i]
            J = np.zeros((len(one(k, g, x)), len(z)))
            for j in range(4):
                d = np.eye(4)[j] * h
                J[:, j] = (one(k, g + d, x) - one(k, g - d, x)) / (2 * h)
                J[:, 4 + 4 * i + j] = (one(k, g, x + d) - one(k, g, x - d)) / (2 * h)
            parts.append(J)
        P = np.zeros((4, len(z)))
        P[0, 0] = P[1, 1] = P[2, 2] = 1 / 30
        P[3, 3] = 1 / 3
        return np.vstack(parts + [P])
    r = least_squares(res, np.zeros(4 + 4 * len(ks)), jac=jac, x_scale="jac", loss="soft_l1", f_scale=1.0, max_nfev=60)
    return {k: make(cams[k], p0 + r.x[:3], kd0 + r.x[3] * 0.01, r.x[4 + 4 * i:8 + 4 * i] * 1e-3) for i, k in enumerate(ks)}


def grey(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


STARTS = {0: 0, 2: 1256, 3: 1613, 6: 2521, 8: 3274, 9: 4038}


def refit(v, stored_camera, contact, first, step=12):
    """THE REFIT, as one function. v: a scanned Video; stored_camera: the chain's camera (dict) at picture `contact`; first: the earliest picture wanted.
    -> ({picture: camera} every `step` pictures back to `first`, {picture: {marking: px}}, notes). One camera place and one lens for all of them.
    These cameras are NOT the chain's: the halfway line and the centre circle count too, and the place and lens are free."""
    cams, feats, notes, use = {contact: track.from_json(stored_camera)}, {}, [], []
    k = contact
    while True:             # walk back; every `step` pictures snap on to all painted markings, and now and then refit the shared place and lens
        im = v.grab([k])[k]
        fe = {}
        for reach in ((8, 5) if k == contact else (24, 10, 5)):
            fe = found(im, cams[k], reach)
            if len(fe) < 2:
                break
            here = cams[k]
            try:
                cams[k] = track.turned(here, least_squares(lambda x: np.concatenate([np.nan_to_num(miss(track.turned(here, x), n, p), nan=1e3) / np.sqrt(len(p)) for n, p in fe.items()]),
                                                           np.zeros(4), x_scale=[1e-3] * 4, loss="soft_l1", max_nfev=30).x)
            except ValueError:
                break
        if len(fe) >= 2:
            feats[k] = found(im, cams[k], 6)
            if len(feats[k]) >= 2:
                use.append(k)
            else:
                feats.pop(k)
        if len(use) >= 3 and len(use) % 3 == 0:
            cams.update(fit({m: cams[m] for m in use}, {m: feats[m] for m in use}))
        if k == first:
            break
        ks = list(range(k, max(first, k - step) - 1, -1))
        pics = v.grab(ks)
        got, _, why = track.follow([grey(pics[m]) for m in ks], cams[k], None, agree=3.0, worst=6.0, share=0.2)
        if why:
            notes.append("%d: %s" % (ks[len(got) - 1], why))
            if len(got) < 3:
                break
        k = ks[len(got) - 1]
        cams[k] = got[-1]
    for _ in range(2):
        for m in use:
            feats[m] = found(v.grab([m])[m], cams[m], 6) or feats[m]
        use = [m for m in use if len(feats[m]) >= 2]
        cams.update(fit({m: cams[m] for m in use}, {m: feats[m] for m in use}))
    return {m: cams[m] for m in use}, {m: {n: rms(cams[m], n, p) for n, p in feats[m].items()} for m in use}, notes


if __name__ == "__main__":
    import sys
    only = [int(a) for a in sys.argv[1:]]           # shots to do again; the others stay as they are
    v, stored = video(), cameras()
    out = json.loads((OUT / "joint.json").read_text()) if only else {}
    final = pickle.load(open(OUT / "joint.pkl", "rb")) if only else {}
    for s, f in PASS.items():
        if only and s not in only:
            continue
        old = stored[s]["camera"]
        cams, px, notes = refit(v, old, stored[s]["frame"], max(STARTS[s], f - 80))
        any_one = next(iter(cams.values()))
        out[str(s)] = dict(position=np.round(any_one.position, 2).tolist(), stored_position=np.round(old["position"], 2).tolist(), kd=round(float(image_kd(any_one)), 4),
                           moved_m=round(float(np.linalg.norm(any_one.position - old["position"])), 2), notes=notes, px={str(m): x for m, x in sorted(px.items())})
        final[s] = {m: track.to_json(c) for m, c in cams.items()}
        print(s, {k: x for k, x in out[str(s)].items() if k != "px"}, flush=True)
    pickle.dump(final, open(OUT / "joint.pkl", "wb"))
    (OUT / "joint.json").write_text(json.dumps(out, indent=1))
