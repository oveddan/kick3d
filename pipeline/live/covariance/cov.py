"""The model's covariance carried through steps 6 and 7 from outside: `pipeline/live/` is wrapped, not changed.

    with arm("cov"): body3d.solve(...) / sequence.build(...)          arms: see plan.md

joints.look is replaced by one that asks a local model (`ASKER`) and remembers each person's covariance (REG, by the bytes of his 17 joints)."""
import contextlib
import hashlib
import json
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LIVE = HERE.parent
PINNED = HERE / "work/pinned"       # sequence.py and sides.py are being changed by someone else: this test uses the committed ones throughout
COMMIT = "9467270"
PINNED.mkdir(parents=True, exist_ok=True)
for _n in ("sequence.py", "sides.py"):
    if not (PINNED / _n).is_file():
        (PINNED / _n).write_bytes(subprocess.run(["git", "show", "%s:live/%s" % (COMMIT, _n)], cwd=LIVE.parent, stdout=subprocess.PIPE, check=True).stdout)
sys.path[:0] = [str(PINNED), str(LIVE), str(LIVE / "cam")]
import body3d  # noqa: E402
import joints  # noqa: E402
import sequence  # noqa: E402
assert Path(sequence.__file__).parent == Path(sequence.window.__file__).parent == PINNED

FLOOR = 0.03            # metres: no joint is trusted beyond this (sequence.TRUSTED)
DROP = 0.10             # metres: the larger sigma above which arm "drop" leaves a view's joint out
REG, PIX, LOCK = {}, {}, threading.Lock()
now = dict(arm="plain", seed=0, where=None)
real = dict(look=joints.look, joint=body3d.joint, view=body3d.View.__init__, scale=body3d.View.scale, track=sequence.Track.__init__, swap=sequence.Track.swap, settle=sequence.settle, camera_at=sequence.camera_at)


# ---- the local model
def ask_stock(picture, score):
    """The local stock model on the JPEG that the hosted one would get; answers kept in work/answers."""
    data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    f = HERE / "work/answers" / ("stock-" + hashlib.sha1(data).hexdigest() + ".json")
    if f.is_file():
        return json.loads(f.read_text())
    r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8791/?confidence=%g" % score, data), timeout=60).read())
    for p in r["predictions"]:                      # per unit of box area -> pixels of the crop (units.py)
        for q in p["keypoints"]:
            q["cov"] = (np.array(q.pop("cov_raw")) * p["width"] * p["height"] / (r["size"][0] * r["size"][1])).tolist()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r))
    return r


ASKER, SCORE = ask_stock, joints.SCORE


def look(picture, box, asker=None, score=None):
    """joints.look with the local model, and each person's covariance put in REG, in pixels of the picture."""
    got = {}

    def ask(crop):                                  # joints.look asks all four turns at once: told apart by their bytes
        a = ASKER(crop, SCORE)["predictions"]
        with LOCK:
            got[hashlib.sha1(np.ascontiguousarray(crop).tobytes()).hexdigest()] = a
        return a
    r = real["look"](picture, box, ask, SCORE)
    s = joints.SIDE / (2 * max(joints.MARGIN * max(box[2] - box[0], box[3] - box[1]) / 2, 40))
    turn_back = np.array([[0.0, 1.0], [-1.0, 0.0]])
    every = [p for a in got.values() for p in a]
    for p in r["people"]:
        same = [q for q in every if q["confidence"] == p["score"] and [k["confidence"] for k in q["keypoints"]] == p["conf"].tolist()]
        assert same, "a person without an answer"
        A = np.linalg.matrix_power(turn_back, p["turn"] // 90)
        by = {k["class"]: k["cov"] for k in same[0]["keypoints"]}
        p["cov"] = np.array([A @ np.array(by[n]) @ A.T for n in joints.NAMES]) / s ** 2
        REG[p["xy"].tobytes()] = p["cov"]
    return r


def register(people, k):
    """After Finish has scaled the joints to a 1920x1080 picture."""
    for p in people:
        REG[np.asarray(p["xy"], float).tobytes()] = p["cov"] * np.outer(k, k)


def cov_of(xy):
    """17 x 2 x 2 for these 17 joints as the arm wants them; nan where no covariance is known (ViTPose drew them)."""
    c = REG.get(np.asarray(xy, float).tobytes())
    if c is None:
        return np.full((17, 2, 2), np.nan)
    if now["arm"] == "flat":
        return np.zeros((17, 2, 2))
    if now["arm"] == "shuffled":
        seed = int(hashlib.sha1(np.asarray(xy, float).tobytes()).hexdigest()[:8], 16) + now["seed"]
        return c[np.random.default_rng(seed).permutation(17)]
    return c


def conf_of(conf, cov, ppm):
    """What the arm does to the scalar weights."""
    if now["arm"] == "drop":
        far = np.sqrt(np.linalg.eigvalsh(np.nan_to_num(cov))[..., 1]) / ppm > DROP
        return np.where(far, 0.0, conf)
    if now["arm"] == "cov-all":
        v = np.nan_to_num(np.trace(cov, axis1=-2, axis2=-1) / 2) / ppm ** 2
        return np.where(conf >= body3d.LEAST_CONF, np.maximum(body3d.LEAST_CONF, conf * FLOOR ** 2 / (FLOOR ** 2 + v)), conf)
    return conf


def weighted():
    return now["arm"] in ("cov", "cov-all", "flat", "shuffled")


# ---- the weighted step
def nearer(Y, obs, soft):
    """One least-squares step towards the pictures. obs: [(view, pixel, covariance, scalar weight)]; miss weighed by (covariance + FLOOR^2)^-1."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for V, q, S, w in obs:
        r = V.px(Y) - q
        e = np.linalg.norm(r) / V.ppm
        if e >= body3d.LIMIT:
            continue
        D = np.stack([(V.px(Y + h) - V.px(Y - h)) / 2e-3 for h in 1e-3 * np.eye(3)], 1)
        W = np.linalg.inv(np.nan_to_num(S) + (FLOOR * V.ppm) ** 2 * np.eye(2)) * w / (1 + (e / 0.05) ** 2) ** soft
        A += D.T @ W @ D
        b -= D.T @ W @ r
    return Y + np.linalg.solve(A + 1e-9 * np.eye(3), b)


def joint(obs, allow=None):
    Y, use = real["joint"](obs, allow)
    S = [PIX.get((id(o[0]), np.asarray(o[1]).tobytes())) for o in obs]
    if Y is None or not weighted() or all(s is None for s in S):
        return Y, use
    mine = [(o[0], o[1], np.zeros((2, 2)) if s is None else s, o[0].score) for o, s in zip(obs, S)]
    off = lambda X: np.array([np.linalg.norm(o[0].px(X) - o[1]) / o[0].ppm for o in obs])     # noqa: E731
    X = Y
    for _ in range(5):
        if (off(X) < body3d.LIMIT).sum() < 2:
            return Y, use
        X = nearer(X, mine, 0.5)
    use = [o for o, e in zip(obs, off(X)) if e < body3d.LIMIT]
    return (X, use) if len(use) >= 2 else (None, [])


def view_init(self, v):
    real["view"](self, v)
    self.cov = [cov_of(k) for k in self.k]
    self.conf0 = self.conf.copy()
    for k, c in zip(self.k, self.cov):
        for q, s in zip(k, c):
            if not np.isnan(s[0, 0]):
                PIX[id(self), q.tobytes()] = s
    KEEP.append(self) if len(self.k) else None          # so that id() stays his


KEEP = []


def view_scale(self, X):
    real["scale"](self, X)
    if len(self.k) and now["arm"] in ("drop", "cov-all"):
        self.conf = np.array([conf_of(c, s, self.ppm) for c, s in zip(self.conf0, self.cov)])


def track_init(self, v):
    real["track"](self, v)
    self.cov = np.array([cov_of(q) for q in self.xy]).reshape(-1, 17, 2, 2)
    for n, c in enumerate(self.cam):
        self.conf[n] = conf_of(self.conf[n], self.cov[n], c.f / max(1.0, float(c.R[2] @ (now["where"] - c.pos))))


def track_swap(self, group, which):
    k = body3d.order(group == "arms", group == "legs")
    self.cov[which] = self.cov[which][:, k]
    real["swap"](self, group, which)


def camera_at(t, c):
    V = real["camera_at"](t, c)
    V.now_cov, V.now_conf = t.at(c, "cov", sequence.GAP), t.at(c, "conf", sequence.GAP)
    return V


def settle(J, used, row, n, l, r, A, B):
    """sequence.settle, its last loop weighed by covariance."""
    if not weighted():
        return real["settle"](J, used, row, n, l, r, A, B)
    obs = {l: [], r: []}
    for _, c, q, d, w in row:
        e = np.array([[np.linalg.norm(c.px(X) - q[k]) / c.ppm for k in (l, r)] for X in (A, B)])
        m = np.minimum(e, body3d.LIMIT)
        pick = (l, r) if m[0, 0] + m[1, 1] <= m[0, 1] + m[1, 0] else (r, l)
        for to, k in zip((l, r), pick):
            if w[k] > 0.02:
                obs[to].append((c, q[k], c.now_cov[k], float(w[k] / max(1e-6, c.now_conf[k]))))
    for j, Y in ((l, A), (r, B)):
        o = obs[j]
        if len(o) < 2:
            continue
        near = lambda Y: np.array([np.linalg.norm(x[0].px(Y) - x[1]) / x[0].ppm for x in o])     # noqa: E731
        for _ in range(4):
            if (near(Y) < body3d.LIMIT).sum() < 2:
                break
            Y = nearer(Y, o, 1.0)
        e = near(Y)
        if (e < body3d.LIMIT).sum() >= 2:
            J[n, j], used[n, j] = Y, int((e < body3d.LIMIT).sum())


@contextlib.contextmanager
def arm(name, seed=0, where=None):
    now.update(arm=name, seed=seed, where=where)
    PIX.clear()
    KEEP.clear()
    joints.look, body3d.joint = look, joint
    body3d.View.__init__, body3d.View.scale = view_init, view_scale
    sequence.Track.__init__, sequence.Track.swap, sequence.settle, sequence.camera_at = track_init, track_swap, settle, camera_at
    try:
        yield
    finally:
        joints.look, body3d.joint = real["look"], real["joint"]
        body3d.View.__init__, body3d.View.scale = real["view"], real["scale"]
        sequence.Track.__init__, sequence.Track.swap, sequence.settle, sequence.camera_at = real["track"], real["swap"], real["settle"], real["camera_at"]
