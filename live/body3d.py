"""Step 6: one 3D body from the kicker's joints in several views. No body model: every joint is a point where lines of sight meet.

    solve([{"shot", "camera", "people", "score"}, ...]) -> the body3d event (plain dict). Pixels are those of a 1920x1080 picture.

1. person   Every pair of people from two views, arms and legs each as named and with left and right swapped, gives a rough body. The bodies that
            most joints in most views agree with go on. This picks the kicker in each view and lines up left and right between views.
2. sides    Which side is left in each view: every combination of as named, all swapped, arms swapped, legs swapped over the views is tried (4 to
            the power of the number of views). The one with the smallest miss wins; near ties go to the more human body. See `name`.
3. joints   Each joint on its own: the point most views agree on. Views further off than LIMIT are dropped for that joint, not averaged in.
            The rest are weighed by the model's confidence and by the camera's own score. Of the rough bodies, the one whose joints then have the
            most agreement and human limbs (length, left like right) is the answer.
4. toes     The tip of each boot, from the views that agree on its ankle: a toe has the side of the ankle it hangs on. See `toes`.
5. checks   Everything we can say without knowing the truth, and a verdict: good, rough or refused.
A miss is measured in metres at the player (pixels / pixels per metre there), so a wide view and a close one are held to the same limit.
"""
import itertools

import numpy as np

from joints import NAMES, TOE_NAMES

LIMIT = 0.15                # metres: a view further off than this does not count for a joint
SAME = 6                    # joints of 12 that must agree for a view to be showing this person
NEAR = 1.6                  # metres between the person seen in a view and the body, in the first rough search
LEAST_CONF = 0.10           # joints the model itself gives less than this are not used
MOST_PEOPLE = 8             # people per view that are tried
UNEVEN_COST, TWIST_COST, SCORE_GAIN, SIDE_GAIN = 2, 5, 3, 2     # in joints agreeing in one view
TRY = 200                    # rough bodies that are worked out in full
TOUCH = 0.10                # metres: two limbs closer than this lie in the same place, which is one limb drawn twice
UNEVEN = 0.25               # left and right limbs may differ by this much of the longer one
TIE = 1.0                   # two namings are a near tie if their misses differ by less than this: 1 is one joint lost in one view
PEOPLE_TRIED = 4            # choices of person for which the naming is worked out in full
FOOT = (0.12, 0.30)         # metres from ankle to toe; outside this the toe is dropped
UNDER = -0.10               # metres: a toe lower than this is dropped
FOLDED = 25                 # degrees: no knee or elbow closes further than this
PITCH = (105.0, 68.0)
BONES = [(5, 7, .18, .42), (6, 8, .18, .42), (7, 9, .15, .38), (8, 10, .15, .38), (11, 13, .28, .58), (12, 14, .28, .58), (13, 15, .28, .58),
         (14, 16, .28, .58), (5, 6, .15, .55), (11, 12, .08, .45), (5, 11, .3, .7), (6, 12, .3, .7)]
PAIRS = {"upper arm": (5, 7), "forearm": (7, 9), "thigh": (11, 13), "shin": (13, 15)}       # left; right is one more
BODY = np.arange(5, 17)


def order(arms, legs):
    """Joint numbers with the names of arms (and face) and/or legs swapped left to right."""
    k = np.arange(17)
    if arms:
        k[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]] = [2, 1, 4, 3, 6, 5, 8, 7, 10, 9]
    if legs:
        k[[11, 12, 13, 14, 15, 16]] = [12, 11, 14, 13, 16, 15]
    return k


SWAPS = [(a, b) for a in (0, 1) for b in (0, 1)]


class View:
    def __init__(self, v):
        c = v["camera"]
        self.shot, self.people, self.score = v["shot"], v["people"][:MOST_PEOPLE], v.get("score") or 0.5
        self.pos, self.R, self.f, self.k1 = np.array(c["position"], float), np.array(c["rotation"], float), c["focal"], c.get("k1") or 0.0
        self.k = np.array([p["xy"] for p in self.people], float).reshape(-1, 17, 2)
        self.conf = np.array([p["conf"] for p in self.people], float).reshape(-1, 17)
        self.tall = [float(np.linalg.norm(np.ptp(k[5:], axis=0))) for k in self.k]
        self.rays = np.array([self.ray(k) for k in self.k])
        self.spot = [self.ground(k) for k in self.k]
        self.ppm = None

    def px(self, X):
        p = (np.asarray(X, float) - self.pos) @ self.R.T
        xy = p[..., :2] / np.maximum(p[..., 2:], 1e-6)
        return self.f * xy * (1 + self.k1 * (xy ** 2).sum(-1, keepdims=True)) + [960.0, 540.0]

    def ray(self, q):
        d = (np.asarray(q, float) - [960.0, 540.0]) / self.f
        u = d.copy()
        for _ in range(20):
            u = d / (1 + self.k1 * (u ** 2).sum(-1, keepdims=True))
        r = np.concatenate([u, np.ones(u.shape[:-1] + (1,))], -1) @ self.R
        return r / np.linalg.norm(r, axis=-1, keepdims=True)

    def ground(self, k, height=0.95):
        """Where he stands if this view is right on its own: the middle of the hips taken to be 0.95 m above the grass."""
        r = self.ray(k[[11, 12]].mean(0))
        return (self.pos + r * (height - self.pos[2]) / r[2]) if abs(r[2]) > 0.05 else None      # a camera near the grass cannot tell

    def scale(self, X):
        self.ppm = self.f / max(1.0, float(self.R[2] @ (X - self.pos)))


def meet(p1, d1, p2, d2):
    """The points halfway between lines of sight."""
    w = p1 - p2
    b, d, e = (d1 * d2).sum(-1), (d1 * w).sum(-1), (d2 * w).sum(-1)
    den = np.maximum(1 - b * b, 1e-9)
    return (p1 + ((b * e - d) / den)[..., None] * d1 + p2 + ((e - b * d) / den)[..., None] * d2) / 2


def person(views, swaps=SWAPS):
    """Rough bodies, the one most views agree on first: [{view number: (person number, swap)}, ...]"""
    a, b = np.array([x[:2] for x in BONES]).T
    lo, hi = np.array([x[2:] for x in BONES]).T
    cand = {v: [(i, s) for i in range(len(V.people)) for s in swaps] for v, V in enumerate(views)}
    P = {v: np.array([views[v].k[i][order(*s)] for i, s in cand[v]]) for v in cand}
    D = {v: np.array([views[v].rays[i][order(*s)] for i, s in cand[v]]) for v in cand}
    found = {}
    for v1, v2 in itertools.combinations(cand, 2):
        V1, V2 = views[v1], views[v2]
        for m, (i, s) in enumerate(cand[v1]):
            if s[0]:                    # a mirrored body has the same support; which way round is voted on later
                continue
            X = meet(V1.pos, D[v1][m][None], V2.pos, D[v2])
            L = np.linalg.norm(X[:, a] - X[:, b], axis=2)
            depth = (X.mean(1) - V1.pos) @ V1.R[2]
            low, high = X[:, 5:, 2].min(1), X[:, 5:, 2].max(1)
            ok = np.flatnonzero((((L > lo) & (L < hi)).sum(1) >= 8) & (depth > 1) & (low > -0.6) & (high < 3.5))
            for n in ok:
                got, total = {}, 0.0
                for v, V in enumerate(views):
                    V.scale(X[n].mean(0))
                    e = np.linalg.norm(P[v] - V.px(X[n]), axis=2)[:, 5:] / V.ppm
                    good = np.maximum(0, 1 - (e / LIMIT) ** 2).sum(1) + 0.5 * np.array([V.people[i2]["score"] for i2, _ in cand[v]])
                    j = int(np.argmax(good))
                    if (e[j] < 1.5 * LIMIT).sum() >= SAME:
                        got[v] = cand[v][j]
                        total += good[j]
                if len(got) >= 2:
                    key = tuple(sorted(got.items()))
                    found[key] = max(total, found.get(key, 0.0))
    return [dict(k) for k in sorted(found, key=lambda k: -found[k])[:TRY]]


def joint(obs, allow=None):
    """obs: [(view, pixel, ray, weight)] -> (point, [those used]) or (None, []). allow: which of many points may be the answer."""
    if len(obs) < 2:
        return None, []
    pairs = np.array(list(itertools.combinations(range(len(obs)), 2)))
    pos, ray, w = np.array([o[0].pos for o in obs]), np.array([o[2] for o in obs]), np.array([o[3] for o in obs])

    def off(Y):
        return np.array([np.linalg.norm(o[0].px(Y) - o[1], axis=-1) / o[0].ppm for o in obs])

    Y = meet(pos[pairs[:, 0]], ray[pairs[:, 0]], pos[pairs[:, 1]], ray[pairs[:, 1]])
    e = off(Y)
    val = (w[:, None] * np.maximum(0, 1 - (e / LIMIT) ** 2) + (e < LIMIT)).sum(0) * ((e < LIMIT).sum(0) >= 2)
    if allow is not None:
        val = val * allow(Y)
    if not val.max() > 0:
        return None, []
    Y = Y[int(np.argmax(val))]
    for _ in range(5):                  # the point nearest to the lines of sight of the views that agree, far-off ones counting less
        e = off(Y)
        if (e < LIMIT).sum() < 2:
            return None, []
        u = w * (e < LIMIT) / (1 + (e / 0.05) ** 2) ** 0.5
        A = np.eye(3)[None] - ray[:, :, None] * ray[:, None, :]
        Y = np.linalg.solve((u[:, None, None] * A).sum(0) + 1e-9 * np.eye(3), (u[:, None, None] * A @ pos[:, :, None]).sum(0)[:, 0])
    e = off(Y)
    use = [o for o, x in zip(obs, e) if x < LIMIT]
    return (Y, use) if len(use) >= 2 else (None, [])


def work_out(views, got):
    """All 17 joints for one choice of people and sides -> (joints, views used for each, how good it is)."""
    J, used, value = [], [], 0.0
    for j in range(17):
        obs = []
        for v, (i, s) in got.items():
            k = order(*s)[j]
            if views[v].conf[i][k] >= LEAST_CONF:
                obs.append((views[v], views[v].k[i][k], views[v].rays[i][k], float(views[v].conf[i][k] * views[v].score)))
        Y, use = joint(obs)
        J.append(Y)
        used.append(use)
        if j >= 5:
            value += sum(1 - (np.linalg.norm(o[0].px(Y) - o[1]) / o[0].ppm / LIMIT) ** 2 for o in use)
    size = {(a, b): np.linalg.norm(J[a] - J[b]) for a, b, _, _ in BONES if J[a] is not None and J[b] is not None}
    value -= sum(not lo < size[a, b] < hi for a, b, lo, hi in BONES if (a, b) in size)
    value -= UNEVEN_COST * sum(uneven(size.get((a, b)), size.get((a + 1, b + 1))) for a, b in PAIRS.values())
    if all(J[j] is not None for j in (5, 6, 11, 12)) and (J[5] - J[6]) @ (J[11] - J[12]) < 0:
        value -= TWIST_COST             # shoulders facing the other way than the hips: arms or legs have the wrong side
    value += SCORE_GAIN * sum(views[v].people[i]["score"] for v, (i, _) in got.items())
    value += SIDE_GAIN * abs(sum(sides(views, got, J).values()))
    return J, used, value


def sides(views, got, J):
    """What speaks for left being left, each -1 (it is right) to 1: the names the model gave; the face (the nose is in front of the ears, and
    left is up x forward); the knees (they bend forward). The last two do not use the model's names."""
    total = sum(views[v].people[i]["score"] for v, (i, _) in got.items())
    out = {"names": sum(views[v].people[i]["score"] * (1 - sum(s)) for v, (i, s) in got.items()) / total}
    if any(J[j] is None for j in (5, 6, 11, 12)):
        return out
    up = J[5] + J[6] - J[11] - J[12]

    def agree(forward, across):
        left = np.cross(up, forward)
        return float(left @ across / max(1e-9, np.linalg.norm(left) * np.linalg.norm(across)))
    ears = [J[j] for j in (3, 4) if J[j] is not None]
    if J[0] is not None and ears and 0.05 < np.linalg.norm(J[0] - np.mean(ears, 0)) < 0.25:
        out["face"] = agree(J[0] - np.mean(ears, 0), J[5] - J[6])
    bends = []
    for h, k, a in ((11, 13, 15), (12, 14, 16)):
        if J[k] is not None and J[a] is not None:
            leg = J[a] - J[h]
            f = J[k] - J[h] - (J[k] - J[h]) @ leg / max(1e-9, leg @ leg) * leg
            bends.append(agree(f, J[11] - J[12]) * min(1.0, float(np.linalg.norm(f)) / 0.10))      # a straight leg says little
    if bends:
        out["knees"] = float(np.mean(bends))
    return out


def toe(obs, ankle):
    """obs as for `joint` -> (point or None, views used, why there is none)"""
    if ankle is None or len(obs) < 2:
        return None, [], "no ankle" if ankle is None else "seen in %d view%s" % (len(obs), "" if len(obs) == 1 else "s")
    def allow(P):
        far = np.linalg.norm(P - ankle, axis=1)
        return (far >= FOOT[0]) & (far <= FOOT[1]) & (P[:, 2] >= UNDER)
    Y, use = joint(obs, allow)
    if Y is None:
        return None, [], "no point a foot away that two views agree on"
    return (None, [], fits(Y, ankle)) if fits(Y, ankle) else (Y, use, None)


def fits(Y, ankle):
    """None if this can be the toe of that ankle, else why not."""
    far = float(np.linalg.norm(Y - ankle))
    return "%.2f m from the ankle" % far if not FOOT[0] <= far <= FOOT[1] else "%.2f m below the grass" % -Y[2] if Y[2] < UNDER else None


def direction(ankle, Y):
    """Which way a foot points, from ankle to toe: unit vector, degrees round (0 along x, 90 along y) and degrees up."""
    d = (Y - ankle) / np.linalg.norm(Y - ankle)
    return dict(vector=[round(float(x), 3) for x in d], heading_deg=round(float(np.degrees(np.arctan2(d[1], d[0]))), 1), up_deg=round(float(np.degrees(np.arcsin(np.clip(d[2], -1, 1)))), 1))


def toes(views, got, J, used):
    """The two toes for the finished body -> what the event says about them. A view counts for a toe only if it counted for that ankle."""
    out, points = {}, []
    for side, name in enumerate(("left", "right")):
        obs = []
        for v, (i, s) in got.items():
            p, k = views[v].people[i], order(*s)[15 + side] - 15
            if p.get("toes") is not None and views[v].shot in used[15 + side] and not np.isnan(p["toes"][k][0]):
                q = np.asarray(p["toes"][k], float)
                obs.append((views[v], q, views[v].ray(q), float(p["toe_conf"][k] * views[v].score)))
        Y, use, why = toe(obs, J[15 + side])
        points.append(Y)
        off = [np.linalg.norm(o[0].px(Y) - o[1]) / o[0].ppm for o in use]
        out[name] = dict(shots=[o[0].shot for o in use], seen_in=len(obs), spread_cm=round(100 * float(np.sqrt(np.mean(np.square(off)))), 1) if use else None,
                         from_ankle_m=None if Y is None else round(float(np.linalg.norm(Y - J[15 + side])), 3), why=why)
    return dict(**{n: None if Y is None else [round(float(x), 3) for x in Y] for n, Y in zip(TOE_NAMES, points)}, toes=out,
                foot_direction={n: None if Y is None else direction(J[15 + k], Y) for k, (n, Y) in enumerate(zip(("left", "right"), points))})


def faults(J):
    """How many things about this body no person does: limb lengths, left unlike right, shoulders against hips, folded knees and elbows."""
    size = {(a, b): np.linalg.norm(J[a] - J[b]) for a, b, _, _ in BONES if J[a] is not None and J[b] is not None}
    n = sum(not lo < size[a, b] < hi for a, b, lo, hi in BONES if (a, b) in size)
    n += sum(uneven(size.get((a, b)), size.get((a + 1, b + 1))) for a, b in PAIRS.values())
    for a, b, c in ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16)):
        if (a, b) in size and (b, c) in size:
            n += (J[a] - J[b]) @ (J[c] - J[b]) / max(1e-9, size[a, b] * size[b, c]) > np.cos(np.radians(FOLDED))
    turn = twist(J)
    return int(n) + 2 * (turn is not None and turn < 0)


def twist(J):
    """1: the shoulders face the way the hips do; -1: the opposite way."""
    if any(J[j] is None for j in (5, 6, 11, 12)):
        return None
    a, b = J[5] - J[6], J[11] - J[12]
    return float(a @ b / max(1e-9, np.linalg.norm(a) * np.linalg.norm(b)))


def name(views, got):
    """Left and right in every view, for one choice of people -> (the same choice with the best sides, what we know about how sure that is).

    The miss of a naming: over the 12 body joints and the views, (miss / LIMIT) squared, at most 1, times the model's confidence. Arms and legs do
    not share a joint, so the 2^n ways for the arms and the 2^n for the legs are worked out apart and every pair of them is compared."""
    vs = list(got)
    n = len(vs)
    ways = list(itertools.product((0, 1), repeat=n))
    miss, point = {}, {}
    for g, lefts in enumerate(((5, 7, 9), (11, 13, 15))):
        one = {}
        for w in ways:                      # the left joints of a naming are the right joints of the opposite one
            for j in lefts:
                obs = []
                for v, x in zip(vs, w):
                    i, k = got[v][0], j + x
                    if views[v].conf[i][k] >= LEAST_CONF:
                        obs.append((views[v], views[v].k[i][k], views[v].rays[i][k], float(views[v].conf[i][k] * views[v].score), float(views[v].conf[i][k])))
                Y, _ = joint(obs)
                one[w, j] = Y, sum(o[4] * (1.0 if Y is None else min(1.0, (np.linalg.norm(o[0].px(Y) - o[1]) / o[0].ppm / LIMIT) ** 2)) for o in obs)
        for w in ways:
            other = tuple(1 - x for x in w)
            miss[g, w] = sum(one[w, j][1] + one[other, j][1] for j in lefts)
            point[g, w] = {**{j: one[w, j][0] for j in lefts}, **{j + 1: one[other, j][0] for j in lefts}}
    pairs = [(miss[0, a] + miss[1, b], a, b) for a in ways if a[0] == 0 for b in ways]       # a mirrored body misses by as much: settled in `solve`
    low = min(pairs)[0]

    def human(p):
        J = [None] * 5 + [{**point[0, p[1]], **point[1, p[2]]}[j] for j in range(5, 17)]
        return faults(J), round(p[0], 6), sum(p[1]) + sum(p[2])
    total, a, b = min((p for p in pairs if p[0] <= low + TIE), key=human)
    sure = {}
    for g, (part, mine) in enumerate((("arms", a), ("legs", b))):
        here = point[g, mine]

        def moved(w):                       # how far each joint goes, the other naming mirrored if that is nearer
            def far(q):
                return {j: float("inf") if q[j] is None or here[j] is None else float(np.linalg.norm(q[j] - here[j])) for j in here if not (q[j] is None and here[j] is None)}
            return min((far(point[g, w]), far(point[g, tuple(1 - x for x in w)])), key=lambda d: sum(min(x, 1.0) for x in d.values()))
        rest = sorted((miss[g, w] - miss[g, mine], w) for w in ways if w[0] == mine[0] and w != mine)
        close = [w for m, w in rest if m < TIE]
        unsure = sorted({j for w in close for j, x in moved(w).items() if x > TOUCH})
        sure[part] = dict(margin=round(rest[0][0], 2) if rest else None, small=bool(close), near_ties=len(close), unsure=[NAMES[j] for j in unsure],
                          runner_up=[views[v].shot for v, x, y in zip(vs, rest[0][1], mine) if x != y] if rest else [],
                          by_view={str(views[v].shot): round(miss[g, tuple(x ^ (k == m) for m, x in enumerate(mine))] - miss[g, mine], 2) for k, v in enumerate(vs)})
    J = [None] * 5 + [{**point[0, a], **point[1, b]}[j] for j in range(5, 17)]
    turn = twist(J)
    about = dict(tried=len(ways) ** 2, miss=round(total, 2), lowest_miss=round(low, 2), faults=faults(J), shoulders_with_hips=None if turn is None else round(turn, 2), **sure)
    return {v: (got[v][0], (int(x), int(y))) for v, x, y in zip(vs, a, b)}, about


LIMBS = {"left arm": (5, 7, 9), "right arm": (6, 8, 10), "left leg": (11, 13, 15), "right leg": (12, 14, 16)}


def doubled(J):
    """{joint: other limb} for elbows, wrists, knees and ankles that lie on another limb: the pose model often draws one leg twice."""
    out = {}
    for name, (_, *ends) in LIMBS.items():
        for j in ends:
            for other, k in LIMBS.items():
                for a, b in zip(k, k[1:]):
                    if other != name and J[j] is not None and J[a] is not None and J[b] is not None:
                        d = J[b] - J[a]
                        t = np.clip((J[j] - J[a]) @ d / max(1e-9, d @ d), 0, 1)
                        if np.linalg.norm(J[j] - J[a] - t * d) < TOUCH:
                            out[j] = other
    return out


def uneven(l, r):
    return bool(l and r and abs(l - r) > UNEVEN * max(l, r))


def refuse(why, views, **more):
    return dict(verdict="refused", why=[why], joints=None, left_toe=None, right_toe=None, names=NAMES, doubtful=[], n_views=0, views=views, checks={}, **more)


def solve(given, naming="search"):
    """The whole of step 6. Never raises for want of data: it refuses.
    naming: "search" (every combination, see `name`), "old" (whatever the rough search used), "given" (the model's own names, never swapped)."""
    have = [v for v in given if v["people"]]
    if len(have) < 2:
        return refuse("%s with a camera gave joints; at least 2 are needed" % ("no view" if not have else "only 1 view"), [{"shot": v["shot"], "used": False, "why": "the only view" if v["people"] else "nobody found"} for v in given])
    views = [View(v) for v in have]
    rough = person(views, SWAPS[:1] if naming == "given" else SWAPS)
    if not rough:
        return refuse("the views do not agree on one body", [{"shot": v["shot"], "used": False, "why": "does not agree with another view" if v["people"] else "nobody found"} for v in given])
    done = []
    for got in rough:
        middle = [views[v].spot[i] for v, (i, _) in got.items() if views[v].spot[i] is not None]
        for v in got:
            views[v].scale(np.median(middle, 0) if middle else np.zeros(3))
        done.append((got, *work_out(views, got)))
    about = None
    if naming == "search":
        best, tried = {}, []
        for d in sorted(done, key=lambda d: -d[3]):
            best.setdefault(tuple((v, i) for v, (i, _) in sorted(d[0].items())), d)
        for got, J, _, _ in list(best.values())[:PEOPLE_TRIED]:
            for v in got:
                views[v].scale(np.mean([p for p in J if p is not None] or [np.zeros(3)], 0))
            got, about = name(views, got)
            tried.append((got, *work_out(views, got), about))
        got, J, used, _, about = max(tried, key=lambda d: d[3])
    else:
        got, J, used, _ = max(done, key=lambda d: d[3])
    where = np.mean([p for p in J if p is not None], 0) if any(p is not None for p in J) else None
    if where is not None:               # once more with the true distances to him
        for v in got:
            views[v].scale(where)
        J, used, _ = work_out(views, got)
    used = [[o[0].shot for o in u] for u in used]
    side = sides(views, got, J)
    if sum(side.values()) < 0 and naming != "given":          # everything mirrored: the names go round
        got = {v: (i, (1 - s[0], 1 - s[1])) for v, (i, s) in got.items()}
        side, k = {n: -x for n, x in side.items()}, order(1, 1)
        J, used = [J[j] for j in k], [used[j] for j in k]
        if about:                       # what was said about left joints is now about right ones
            for part in ("arms", "legs"):
                about[part]["unsure"] = [NAMES[k[NAMES.index(n)]] for n in about[part]["unsure"]]
    return report(given, views, got, J, used, side, dict(method=naming, **(about or {})))


def seen_toe(person, k):
    q = person.get("toes")
    return None if q is None or np.isnan(q[k][0]) else [round(float(x), 1) for x in q[k]]


def report(given, views, got, J, used, side, about):
    ok = [j for j in range(17) if J[j] is not None]
    body = [j for j in ok if j >= 5]
    seen, spread = {}, [None] * 17
    miss = {j: [] for j in range(17)}
    for v, (i, s) in got.items():
        V, k = views[v], order(*s)
        e = {j: float(np.linalg.norm(V.px(J[j]) - V.k[i][k[j]])) for j in ok if V.conf[i][k[j]] >= LEAST_CONF}
        for j in e:
            if V.shot in used[j]:
                miss[j].append(e[j] / V.ppm)
        kept = [e[j] for j in e if j >= 5 and V.shot in used[j]]
        every = [e[j] for j in e if j >= 5]
        px = float(np.median(every)) if every else None
        # his height in this picture: 1.8 m at his distance (his own extent changes with the pose)
        seen[V.shot] = dict(shot=V.shot, used=len(kept) >= 4, joints_used=len(kept), miss_px=round(px, 1) if every else None, miss_pct=round(100 * px / (1.8 * V.ppm), 1) if every else None,
                            miss_cm=round(100 * px / V.ppm, 1) if every else None, turn=V.people[i]["turn"], person=i, swapped=[n for n, x in zip(("arms", "legs"), s) if x],
                            naming={(0, 0): "as named", (1, 1): "whole body swapped", (1, 0): "arms swapped", (0, 1): "legs swapped"}[tuple(s)],
                            why=None if len(kept) >= 4 else "disagrees with the other views",
                            **{n: seen_toe(V.people[i], k[15 + m] - 15) for m, n in enumerate(TOE_NAMES)}, xy=[[round(float(a), 1) for a in q] for q in V.k[i][k]])
    for j in ok:
        spread[j] = round(100 * float(np.sqrt(np.mean(np.square(miss[j])))), 1) if miss[j] else None
    table = [seen.get(v["shot"]) or {"shot": v["shot"], "used": False, "why": "nobody found" if not v["people"] else "shows no person that agrees with the other views"} for v in given]
    n_views = sum(v["used"] for v in table)

    def bone(p, q):
        return float(np.linalg.norm(J[p] - J[q])) if J[p] is not None and J[q] is not None else None

    limbs, odd = {}, []
    for name, (p, q) in PAIRS.items():
        l, r = bone(p, q), bone(p + 1, q + 1)
        limbs[name] = [None if x is None else round(x, 3) for x in (l, r)]
        if uneven(l, r):
            odd.append(name)
    checks = {}

    def check(name, ok_, value, limit):
        checks[name] = dict(ok=None if ok_ is None else bool(ok_), value=value, limit=limit)

    pct = [v["miss_pct"] for v in table if v["used"]]
    check("views", n_views >= 3, n_views, "3 or more")
    check("body joints found", len(body) >= 11, len(body), "11 or more of 12")
    check("miss against the pictures, % of his height", bool(pct) and np.median(pct) <= 4 and max(pct) <= 8, [round(x, 1) for x in pct], "middle view at most 4, worst at most 8")
    tall = standing(J, limbs)
    check("standing height, m", None if tall is None else 1.5 <= tall <= 2.0, None if tall is None else round(tall, 2), "1.5 to 2.0")
    check("left and right limbs alike", not odd if any(None not in x for x in limbs.values()) else None, limbs, "within 25%")
    check("left is left", min(side.values()) > -0.5 and sum(side.values()) > 0.5, {n: round(x, 2) for n, x in side.items()}, "names, face and knees agree: none under -0.5, together over 0.5")
    weak = [NAMES[j] for j in body if len(used[j]) < max(3, 0.6 * sum(views[v].conf[i][order(*s)[j]] >= LEAST_CONF for v, (i, s) in got.items()))]
    check("joints without enough agreement", not weak, weak, "none: 3 views, and 6 in 10 of those that see the joint, agree on it")
    unsure = [n for part in ("arms", "legs") if part in about for n in about[part]["unsure"]]
    if "arms" in about:
        check("left is left in every view", not unsure, unsure, "none: no other naming of the views fits nearly as well and moves a joint by over 10 cm")
        if about["shoulders_with_hips"] is not None:
            check("left is left, shoulders against hips", about["shoulders_with_hips"] > 0.2, about["shoulders_with_hips"], "over 0.2 (1 the same way, -1 opposite)")
    twice = doubled(J)
    check("no limb on top of another", not twice, ["%s on the %s" % (NAMES[j], o) for j, o in twice.items()], "none within 10 cm")
    drawn_twice = {j for _, *ends in LIMBS.values() if set(ends) & set(twice) for j in ends}
    doubt = {NAMES.index(n) for n in weak + unsure} | drawn_twice | {j + k for n in odd for j in PAIRS[n][1:] for k in (0, 1)}
    doubt = sorted(doubt | {j + 2 for j in doubt if 7 <= j <= 8 or 13 <= j <= 14})       # past a doubtful elbow or knee nothing is sure
    feet = [J[j][2] for j in (15, 16) if J[j] is not None]
    lowest = min(J[j][2] for j in body) if body else None
    check("feet not below the grass, m", None if not feet else min(feet) >= -0.10, [round(float(x), 2) for x in feet], "ankles above -0.10")
    middle = np.mean([J[j] for j in body], 0) if body else None
    check("on the pitch", None if middle is None else -1 <= middle[0] <= PITCH[0] / 2 + 5 and abs(middle[1]) <= PITCH[1] / 2 + 1, None if middle is None else [round(float(x), 2) for x in middle[:2]], "in the half with the goal")
    hips = [J[j] for j in (11, 12) if J[j] is not None]
    spots = {views[v].shot: views[v].ground(views[v].k[i], float(np.mean(hips, 0)[2])) for v, (i, _) in got.items()} if hips else {}
    apart = {n: round(float(np.linalg.norm(p[:2] - np.mean(hips, 0)[:2])), 2) for n, p in spots.items() if p is not None}
    checks["each view's own place for his hips, m from the body's"] = dict(ok=None, value=apart, limit="for information: how well the cameras agree, one by one")
    failed = [n for n, c in checks.items() if c["ok"] is False]
    why = ["%s: %s (should be %s)" % (n, checks[n]["value"], checks[n]["limit"]) for n in failed]
    about["may_be_mirrored"] = "left is left" in failed
    if about["may_be_mirrored"]:
        why.append("left and right may be mirrored")
    bad = len(body) < 6 or n_views < 2 or checks["on the pitch"]["ok"] is False or (tall is not None and not 1.2 <= tall <= 2.4) or (lowest is not None and lowest < -0.5)
    verdict = "refused" if bad else "rough" if failed else "good"
    tips = toes(views, got, J, used) if not bad else dict(left_toe=None, right_toe=None)
    for k, n in enumerate(("left", "right")) if not bad else ():
        tips["toes"][n]["doubtful"] = 15 + k in doubt       # a toe is no surer than its ankle
    return dict(**tips, verdict=verdict, why=why, names=NAMES, joints=None if bad else [None if p is None else [round(float(x), 3) for x in p] for p in J],
                doubtful=[NAMES[j] for j in doubt], joint_views=[len(u) for u in used], joint_shots=used, spread_cm=spread, naming=about, n_views=n_views, views=table, checks=checks,
                reference_shot=max((v for v in table if v["used"]), key=lambda v: v["joints_used"], default={}).get("shot"))


def standing(J, limbs):
    """His height standing up straight, from the lengths of his limbs: ankle to grass 0.08, shins, thighs, trunk, shoulders to top of the head 0.33."""
    def longest(name):
        x = [v for v in limbs[name] if v]
        return float(np.mean(x)) if x else None
    if any(J[j] is None for j in (5, 6, 11, 12)):
        return None
    legs = [longest("shin"), longest("thigh")]
    return None if None in legs else 0.08 + sum(legs) + float(np.linalg.norm((J[5] + J[6] - J[11] - J[12]) / 2)) + 0.33
