"""Step 7: a short 3D sequence through the kick, from the same views as the one 3D body at contact.

    build(video, views, body, pool) -> the body3d_seq event (plain dict). It refuses rather than guess.
    build(..., motion="ours")       the same with the joints of our hosted RF-DETR Pose (`Hosted`; motion_pose.md); "ours-c": a later training of it

1. camera   cam/ptz_track.py: a camera for every picture, from the contact camera. Position and lens are held; turn and zoom follow the background.
2. joints   ViTPose (or our hosted model) on the pictures used, the box from the joints of the picture before it (`follow`).
3. clock    A repeated picture does not move a view's clock on (`clock`). Each view then has one speed, constant over the window, and a small shift
            of its contact instant: those at which the lines of sight of all views meet best (`speeds`).
4. body     The two ankles (knees, wrists, ...) are followed together through the window (`bodies`). Which is the left one is said once, for the whole
            window (`name`).
5. toes     The tips of the boots, asked for in one go while 3 and 4 run, then placed on the finished ankles (`toes`).
6. checks   Far-off points out, light smoothing, checks, a verdict: good, rough or refused.
Times are seconds from contact, on the clock of the view taken as real speed.
"""
import itertools
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent / "cam"))
import body3d
import joints as pose
import ptz_track as track  # noqa: E402
import sides as window  # noqa: E402
from joints import NAMES

BEFORE, AFTER = 0.5, 0.25       # seconds aimed for
GROUPS = {"arms": ((5, 6), (7, 8), (9, 10)), "legs": ((11, 12), (13, 14), (15, 16))}
SPEEDS = np.geomspace(1 / 6, 6, 125)            # against the reference view, steps of 3%
SHIFTS = np.arange(-3, 3.01, 0.5)               # pictures: how far a view's contact frame may be off
FULL_SPEED = 1.05               # a view plays at full speed unless another speed fits this much better
SHIFT_COST = 0.004              # per picture squared: a shift must earn its place
CAP = 0.20                      # metres: a miss further than this counts as this much
LIMB = {b: (lo, hi) for _, b, lo, hi in body3d.BONES[:8] if b % 2}      # metres, by the joint at its far end (left)
NAMED = 0.15                    # what a view's own left and right count for, against a full miss of 1
LIMB_OFF, LIMB_COST = 0.10, 0.5   # metres off its usual length, and what that counts for
STEP = 0.30                     # metres in 1/60 s: a jump of this size costs about as much as a third of a view
DENSE, SPARSE = 6, 3            # every picture within DENSE of contact, further out one in SPARSE
WORST_VIEW = 0.13               # metres: a view whose middle miss is larger is left out
TRUSTED = 0.03                  # metres: a view whose middle miss is larger than this counts for less, in proportion
GAP = 3.01                      # new pictures: joints are not filled in over a longer hole in a view
HOSTED_WAIT = 20.0              # seconds from the start of the step: after that ViTPose draws what our hosted model has not
HOSTED_AT_ONCE = 32             # calls to it under way at the same time, as in ball.py
HOSTED_MODELS = {"ours": (pose.OURS, pose.LABEL["ours"]),         # run C
                 "ours-c": ("3d-sports/kick-pose-v10-2-rfdetr-keypoint-two-stage-t1", "RF-DETR Pose, fine-tuned (training c)")}      # kick_pose_v10/README.md
SAME_PLACE = 3.0                # metres: two cameras nearer than this are one direction


# ---- 2. joints
def around(xy, conf, pad=0.12):
    """A box round these joints; the head and feet reach further than the joints do."""
    q = xy[conf > 0.2] if (conf > 0.2).sum() >= 6 else xy
    lo, hi = q.min(0), q.max(0)
    p = pad * max(hi - lo)
    return np.array([*(lo - p), *(hi + p)])


def differ(a, b, tall):
    """Median distance of the body joints, in body sizes, names of arms and legs free."""
    d = 0
    for g in GROUPS.values():
        i = np.array(g)
        d += min(np.linalg.norm(a[i[:, k]] - b[i[:, 0]], axis=1).sum() + np.linalg.norm(a[i[:, 1 - k]] - b[i[:, 1]], axis=1).sum() for k in (0, 1))
    return d / 12 / tall


class Hosted:
    """The motion's joints from our fine-tuned RF-DETR Pose at Roboflow: four turned crops a picture, as at contact. A picture it cannot do (a call
    failed twice, nobody found, or the time is up) goes to ViTPose instead. Counts everything, for the event."""

    def __init__(self, motion="ours"):
        self.motion = motion            # a name in HOSTED_MODELS, or the Roboflow id of any model with the same 17 joints
        self.model, self.name = HOSTED_MODELS[motion] if motion in HOSTED_MODELS else (motion, "RF-DETR Pose, fine-tuned (%s)" % motion.split("/")[-1])
        self.until, self.gate, self.lock = time.time() + HOSTED_WAIT, threading.Semaphore(HOSTED_AT_ONCE), threading.Lock()
        self.n = dict(calls=0, calls_failed=0, pictures=0, from_vitpose=0)
        self.why, self.chosen = {}, []

    def add(self, what, more=1):
        with self.lock:
            self.n[what] += more

    def ask(self, crop):
        for last in (False, True):
            with self.gate:
                left = self.until - time.time()
                if left <= 0:
                    raise pose.PoseError("time up")
                self.add("calls")
                try:
                    return pose.ask(crop, timeout=min(8, max(1, left)), tries=1, model=self.model, score=pose.SCORE_OURS)
                except pose.PoseError:
                    self.add("calls_failed")
                    if last:
                        raise

    def look(self, picture, box):
        self.add("pictures")
        try:
            r = pose.look(picture, box, self.ask, pose.SCORE_OURS)
            if r["people"]:
                return dict(r, people=[dict(p, least=pose.SCORE_OURS) for p in r["people"]])
            why = "nobody found"
        except pose.PoseError as error:
            why = str(error)[:100]
        with self.lock:
            self.n["from_vitpose"] += 1
            self.why[why] = self.why.get(why, 0) + 1
        return pose.look_vitpose(picture, box)

    def facts(self):
        """not_first: pictures in which another answer than the best-ranked one carried on from the picture before; rejected: none did."""
        return dict(pose=self.motion, pose_name=self.name, **self.n, vitpose_why=self.why, not_first=sum(i > 0 and not bad for i, bad in self.chosen),
                    rejected=sum(bad for _, bad in self.chosen), toes_from="ViTPose whole-body (this model has no toes)")


def follow(pictures, order, box, first=None, asker=pose.look_vitpose, turns=None, chosen=None):
    """The same player from picture to picture. pictures: {offset: picture}; order: offsets outwards from contact; box: his box at order[0].
    turns, if given, is filled with how the crop was turned for each; chosen, a list, with (which of the people, was it rejected). -> ({offset: (xy, conf)}, why it stopped or None)"""
    out, last, before, tall, weak = {}, first, None, None, 0
    for k in order:
        people = asker(pictures[k], [float(v) for v in box])["people"]
        if last is not None:
            guess = last if before is None else last + 0.7 * (last - before)
            tall = tall or np.linalg.norm(np.ptp(last[5:], 0))
            p = min(people, key=lambda p: differ(p["xy"], guess, tall) - 0.3 * p["score"])
            jump, size = differ(p["xy"], guess, tall), np.linalg.norm(np.ptp(p["xy"][5:], 0)) / tall
            bad = p["score"] < p.get("least", 0.35) or jump > 0.35 or not 0.4 < size < 2.2
        else:
            p, bad = people[0], people[0]["score"] < people[0].get("least", 0.35)
        if chosen is not None:
            chosen.append((next(i for i, q in enumerate(people) if q is p), bool(bad)))
        if turns is not None:
            turns[k] = p["turn"]
        weak = weak + 1 if bad else 0
        if weak >= 3:
            return out, "the kicker was lost at picture %+d" % k
        if bad:
            continue
        out[k] = (p["xy"], p["conf"])
        before, last = last, p["xy"]
        now = np.linalg.norm(np.ptp(last[5:], 0))
        tall = now if tall is None else 0.8 * tall + 0.2 * now
        step = np.zeros(2) if before is None else np.clip(np.median(last[5:] - before[5:], 0), -0.2 * tall, 0.2 * tall)
        box = around(last, p["conf"]) + np.tile(step, 2)
    return out, None


# ---- 3. clocks and speeds
def clock(change):
    """change: {offset: how much the kicker's surroundings changed from the picture before}. -> ({offset: new pictures since contact}, repeated)"""
    ks = sorted(change)
    v = np.array([change[k] for k in ks])
    same = {k for i, k in enumerate(ks) if v[i] < 0.3 * np.median(v[max(0, i - 6):i + 7])}
    out, n = {0: 0}, 0
    for k in range(1, max(ks) + 1):
        n += k not in same
        out[k] = n
    n = 0
    for k in range(-1, min(ks) - 2, -1):
        n -= (k + 1) not in same
        out[k] = n
    return out, same


class Track:
    """One view: joints and lines of sight against its own clock (new pictures from contact)."""

    def __init__(self, v):
        self.shot, self.score = v["shot"], v["score"]
        ks = [k for k in sorted(v["joints"]) if k in v["cameras"] and k in v["clock"]]
        seen, keep = set(), []
        for k in sorted(ks, key=abs):           # of repeated pictures one is enough
            if v["clock"][k] not in seen:
                seen.add(v["clock"][k])
                keep.append(k)
        self.k = sorted(keep)
        self.c = np.array([v["clock"][k] for k in self.k], float)
        self.cam = [body3d.View(dict(shot=self.shot, people=[], camera=v["cameras"][k], score=self.score)) for k in self.k]
        self.xy = np.array([v["joints"][k][0] for k in self.k], float).reshape(-1, 17, 2)
        self.conf = np.array([v["joints"][k][1] for k in self.k], float).reshape(-1, 17)
        self.swapped = {g: np.zeros(len(self.k), bool) for g in GROUPS}
        self.pos = self.cam[0].pos if self.k else None
        self.aim()

    def aim(self):
        self.ray = np.array([c.ray(q) for c, q in zip(self.cam, self.xy)])

    def swap(self, group, which, part=None):
        """Exchange left and right of the arms (and face) or legs in the pictures marked in `which`. Anything kept per joint must be exchanged here.
        part (sides.py): "inner", only the hips, or the shoulders and face; "outer", only the joints further out. Then `inner` tells of the first, `swapped` of the second."""
        k = body3d.order(group == "arms", group == "legs")
        if part:
            l, r = GROUPS[group][0]
            mine = np.isin(np.arange(17), (l, r) if group == "legs" else (*range(5), l, r))
            k = np.where(mine == (part == "inner"), k, np.arange(17))
        self.xy[which], self.conf[which] = self.xy[which][:, k], self.conf[which][:, k]
        if part == "inner":
            self.inner = {**getattr(self, "inner", {}), group: self.swapped[group] ^ which}
        else:
            self.swapped[group] = self.swapped[group] ^ which
        self.aim()

    def steady(self):
        """Left and right without jumps: the cheapest way through all pictures (Viterbi), leaning a little to the model's own names."""
        for g, pairs in GROUPS.items():
            i = np.array(pairs)
            tall = np.median(np.linalg.norm(np.ptp(self.xy[:, 5:], axis=1), axis=1))
            both = [self.xy[:, i], self.xy[:, i[:, ::-1]]]
            cost, back = np.array([0.0, 0.1]), []
            for n in range(1, len(self.k)):
                gap = self.c[n] - self.c[n - 1]
                m = np.array([[np.minimum(np.linalg.norm(both[b][n] - both[a][n - 1], axis=-1) / tall / gap, 0.4).sum() for a in (0, 1)] for b in (0, 1)]) + cost
                back.append(m.argmin(1))
                cost = m.min(1) + [0.0, 0.1]
            s = [int(cost.argmin())]
            for b in reversed(back):
                s.append(int(b[s[-1]]))
            self.swap(g, np.array(s[::-1], bool))

    def at(self, c, field="ray", gap=3.01):
        """Values at clock readings c (between two pictures: in proportion); nan where there is no picture near enough."""
        A, c = getattr(self, field), np.asarray(c, float)
        hi = np.clip(np.searchsorted(self.c, c), 1, len(self.c) - 1)
        lo = hi - 1
        w = (c - self.c[lo]) / (self.c[hi] - self.c[lo])
        ok = (w > -0.01) & (w < 1.01) & (self.c[hi] - self.c[lo] <= gap)
        w = np.clip(w, 0, 1).reshape(w.shape + (1,) * (A.ndim - 1))
        return np.where(ok.reshape(w.shape), A[lo] * (1 - w) + A[hi] * w, np.nan)


def apart(a, b, ta, tb, depth):
    """How far the lines of sight of two views pass each other, metres, capped: mean over instants and joints, per group: as named, swapped, and free (whichever is nearer, at each instant).
    ta, tb: clock readings, any shape (..., instants). depth: his distance from a, used when both cameras stand in one place."""
    da, db = a.at(ta), b.at(tb)
    wa, wb = a.at(ta, "conf"), b.at(tb, "conf")
    base = b.pos - a.pos
    one_place = np.linalg.norm(base) < SAME_PLACE

    def miss(i, j):
        n = np.cross(da[..., i, :], db[..., j, :])
        size = np.linalg.norm(n, axis=-1)
        d = size * depth if one_place else np.abs((n * base).sum(-1)) / np.maximum(size, 0.02)          # nearly parallel lines say little
        w = np.minimum(wa[..., i], wb[..., j])
        no = np.isnan(d) | np.isnan(w)
        return np.where(no, 0, np.minimum(d, CAP) * w), np.where(no, 0, w)
    out = {}
    for g, pairs in GROUPS.items():
        i, got, one = np.array(pairs), [], []
        for l, r in ((i[:, 0], i[:, 1]), (i[:, 1], i[:, 0])):
            (x, w), (y, u) = miss(i[:, 0], l), miss(i[:, 1], r)
            one.append((x + y, w + u))
        for x, w in one + [(np.minimum(one[0][0], one[1][0]), np.minimum(one[0][1], one[1][1]))]:
            total = w.sum((-1, -2))
            got.append(np.where(total > 0, x.sum((-1, -2)) / np.maximum(total, 1e-9), CAP))
        out[g] = got
    return out


def shared(a, b, sa, oa, sb, ob, fps, n=40):
    """n instants spread over the time both views cover, as clock readings of a and of b. Speeds and shifts may be arrays.
    Spread over all of the shorter one: a wrong speed then always costs, however short the time it leaves."""
    lo = np.maximum((a.c[0] - oa) * sa, (b.c[0] - ob) * sb)
    hi = np.minimum((a.c[-1] - oa) * sa, (b.c[-1] - ob) * sb)
    t = np.asarray(lo)[..., None] + np.maximum(np.asarray(hi - lo), 0)[..., None] * np.linspace(0, 1, n)
    return t / np.asarray(sa)[..., None] + np.asarray(oa)[..., None], t / np.asarray(sb)[..., None] + np.asarray(ob)[..., None]


def speeds(T, fps, where, fixed=None):
    """Speed and shift of every view, and the sides lined up between views. -> ([(speed, shift)], facts)"""
    n = len(T)
    depth = [float(np.linalg.norm(t.pos - where)) for t in T]
    at, first = [(1.0, 0.0)] * n, []
    if fixed is None:
        S, O = np.meshgrid(SPEEDS, SHIFTS, indexing="ij")
        for v in range(1, n):
            m = apart(T[0], T[v], *shared(T[0], T[v], np.ones_like(S), 0 * O, S, O, fps), depth[0])
            cost = sum(m[g][2] for g in GROUPS) / 2 + SHIFT_COST * O ** 2
            i = np.unravel_index(cost.argmin(), cost.shape)
            at[v] = float(S[i]), float(O[i])
            line = cost.min(1)
            near = SPEEDS[line < line.min() * 1.15 + 0.002]
            first.append(dict(shot=T[v].shot, speed=round(at[v][0], 2), miss_cm=round(100 * float(cost.min()), 1), nearly_as_good=[round(float(near.min()), 2), round(float(near.max()), 2)]))
    else:
        at = list(fixed)
    for _ in range(3 if fixed is None else 0):
        moved = False
        for v in range(1, n):
            S, O = np.meshgrid(at[v][0] * np.geomspace(0.85, 1.18, 23), np.clip(at[v][1] + np.arange(-1, 1.01, 0.25), SHIFTS[0], SHIFTS[-1]), indexing="ij")
            cost = SHIFT_COST * O ** 2
            for u in range(n):
                if u != v:
                    m = apart(T[u], T[v], *shared(T[u], T[v], np.full_like(S, at[u][0]), np.full_like(O, at[u][1]), S, O, fps), depth[u])
                    cost = cost + sum(m[g][2] for g in GROUPS) / 2 / (n - 1)
            i = np.unravel_index(cost.argmin(), cost.shape)
            new = float(S[i]), float(O[i])
            moved |= abs(np.log(new[0] / at[v][0])) > 0.01 or abs(new[1] - at[v][1]) > 0.2
            at[v] = new
        if not moved:
            break
    for v in range(1, n) if fixed is None else ():          # full speed is by far the commonest: taken if it fits nearly as well
        O = np.arange(SHIFTS[0], SHIFTS[-1] + 0.01, 0.25)
        cost = {}
        for speed in (at[v][0], 1.0):
            c = SHIFT_COST * O ** 2
            for u in range(n):
                if u != v:
                    m = apart(T[u], T[v], *shared(T[u], T[v], np.full_like(O, at[u][0]), np.full_like(O, at[u][1]), np.full_like(O, speed), O, fps), depth[u])
                    c = c + sum(m[g][2] for g in GROUPS) / 2 / (n - 1)
            cost[speed] = float(c.min()), float(O[c.argmin()])
        if cost[1.0][0] <= cost[at[v][0]][0] * FULL_SPEED:
            at[v] = 1.0, cost[1.0][1]
    sides_between(T, at, fps, depth)
    pairs = {}
    for u, v in itertools.combinations(range(n), 2):
        m = apart(T[u], T[v], *(x[0] for x in shared(T[u], T[v], *(np.array([x]) for x in (*at[u], *at[v])), fps)), depth[u])
        pairs["%s-%s" % (T[u].shot, T[v].shot)] = round(100 * float(sum(m[g][2] for g in GROUPS) / 2), 1)
    return at, dict(first=first, pair_miss_cm=pairs)


def sides_between(T, at, fps, depth):
    """Which views call left what the others call right: every combination, on the whole window. Swaps the tracks."""
    n = len(T)
    M = {g: np.zeros((2, n, n)) for g in GROUPS}
    for u, v in itertools.combinations(range(n), 2):
        m = apart(T[u], T[v], *(x[0] for x in shared(T[u], T[v], *(np.array([x]) for x in (*at[u], *at[v])), fps)), depth[u])
        for g in GROUPS:
            M[g][:, u, v] = m[g][:2]
    for g in GROUPS:
        def cost(w):
            return sum(M[g][w[u] ^ w[v], u, v] for u, v in itertools.combinations(range(n), 2))
        best = min(((0,) + w for w in itertools.product((0, 1), repeat=n - 1)), key=cost)
        for t, x in zip(T, best):
            if x:
                t.swap(g, np.ones(len(t.k), bool))


# ---- 5. the body at every instant
def bodies(T, at, times, fps, near, named=NAMED):
    """`once`, and once more with every view weighed by how well it agreed with the others. -> as `once`, and the weights"""
    _, _, _, miss = once(T, at, times, fps, near, [1.0] * len(T), named)
    trust = [float(np.clip(TRUSTED / max(1e-3, np.median(m)), 0.2, 1)) if len(m) else 1.0 for m in miss]
    return *once(T, at, times, fps, near, trust, named), trust


def once(T, at, times, fps, near, trust, named=NAMED):
    """The two of every pair (ankles, knees, ...) are followed together through the whole window.
    At each instant every two views give points where the pair could be, whatever the views call left. The way through these points that fits the
    pictures best, jumps least and keeps the limbs' lengths is taken: a leg drawn on the other leg for a few pictures does not win.
    -> joints (instants, 17, 3) with nan; views used (instants, 17); the views at each instant; [miss of each view, metres]"""
    N = len(times)
    J, used, have, seen = np.full((N, 17, 3), np.nan), np.zeros((N, 17), int), [], []
    xy = [t.at(times * fps / s + o, "xy", GAP) for t, (s, o) in zip(T, at)]
    conf = [t.at(times * fps / s + o, "conf", GAP) for t, (s, o) in zip(T, at)]
    for n, x in enumerate(times):
        row = []
        for v, (t, (s, o)) in enumerate(zip(T, at)):
            if not np.isnan(xy[v][n, 5, 0]):
                c = camera_at(t, x * fps / s + o)
                c.scale(near)
                row.append((v, c, xy[v][n], c.ray(xy[v][n]), conf[v][n] * T[v].score * trust[v]))
        have.append([r[0] for r in row])
        places = [T[v].pos for v in have[-1]]
        seen.append(row if any(np.linalg.norm(a - b) > SAME_PLACE for a, b in itertools.combinations(places, 2)) else [])      # two copies of one camera are one view
    lengths = {}
    for pairs in GROUPS.values():
        above = None
        for l, r in pairs:
            follow_pair(J, used, seen, times, l, r, above, lengths, named)
            above = (l, r)
    for n, row in enumerate(seen):
        for j in range(5):
            Y, use = body3d.joint([(c, q[j], d[j], float(w[j])) for _, c, q, d, w in row if w[j] > 0.05])
            if Y is not None:
                J[n, j], used[n, j] = Y, len(use)
    miss = [[] for _ in T]
    for n, row in enumerate(seen):
        for v, c, q, _, _ in row:
            for l, r in (p for g in GROUPS.values() for p in g):
                e = [[np.linalg.norm(c.px(J[n, a]) - q[b]) / c.ppm for a, b in ((l, x), (r, y)) if not np.isnan(J[n, a, 0])] for x, y in ((l, r), (r, l))]
                miss[v] += min(e, key=lambda k: sum(np.minimum(k, CAP)))
    return J, used, have, miss


def candidates(row, l, r, most=14):
    """Points where two views' joints l or r could be the same joint, the best supported first."""
    P = []
    for (_, c1, _, d1, w1), (_, c2, _, d2, w2) in itertools.combinations(row, 2):
        if np.linalg.norm(c1.pos - c2.pos) < SAME_PLACE:
            continue
        for a in (l, r):
            for b in (l, r):
                if min(w1[a], w2[b]) > 0.02:
                    P.append(body3d.meet(c1.pos, d1[a], c2.pos, d2[b]))
    if not P:
        return np.zeros((0, 3))
    P = np.array(P)
    good = np.zeros(len(P))
    for _, c, q, _, w in row:
        e = np.stack([np.linalg.norm(c.px(P) - q[a], axis=1) / c.ppm for a in (l, r)])
        good += (np.maximum(0, 1 - (e / body3d.LIMIT) ** 2) * w[[l, r], None]).max(0)
    keep = []
    for i in np.argsort(-good):
        if all(np.linalg.norm(P[i] - P[k]) > 0.05 for k in keep):
            keep.append(i)
        if len(keep) == most:
            break
    return P[keep]


def follow_pair(J, used, seen, times, l, r, above, lengths, named=NAMED):
    parent = None
    if above:
        A, B = J[:, above[0]], J[:, above[1]]
        parent = (A, B)
    steps, last = [], None
    for n, row in enumerate(seen):
        P = candidates(row, l, r) if row else np.zeros((0, 3))
        if not len(P):
            continue
        a, b = (x.ravel() for x in np.meshgrid(range(len(P)), range(len(P)), indexing="ij"))
        cost = np.zeros(len(a)) + 0.6 * (np.linalg.norm(P[a] - P[b], axis=1) < 0.06)
        for _, c, q, _, w in row:
            e = {k: w[k] * np.minimum((np.linalg.norm(c.px(P) - q[k], axis=1) / c.ppm / body3d.LIMIT) ** 2, 1) for k in (l, r)}
            cost += np.minimum(e[l][a] + e[r][b], e[r][a] + e[l][b] + named * (w[l] + w[r]) / 2)
        if parent is not None:
            for x, k in ((parent[0][n], a), (parent[1][n], b)):
                if not np.isnan(x[0]):
                    lo, hi = LIMB[l]
                    d = np.linalg.norm(P[k] - x, axis=1)
                    off = np.maximum(np.maximum(lo - d, d - hi), 0) if (l not in lengths) else np.abs(d - lengths[l])
                    cost += np.minimum((off / LIMB_OFF) ** 2, 6) * LIMB_COST
        back = None
        if last is not None:
            m, P0, a0, b0, total = last
            D = np.linalg.norm(P[:, None] - P0[None], axis=2) / max(1.0, (times[n] - times[m]) * 60) ** 0.5
            D = np.minimum((D / STEP) ** 2, 12) * 0.35
            way = total[None] + D[a[:, None], a0[None]] + D[b[:, None], b0[None]]
            back = way.argmin(1)
            cost = cost + way[np.arange(len(a)), back]
        steps.append((n, P, a, b, back))
        last = n, P, a, b, cost
    if last is None:
        return
    i = int(last[4].argmin())
    for n, P, a, b, back in reversed(steps):
        settle(J, used, seen[n], n, l, r, P[a[i]], P[b[i]])
        i = int(back[i]) if back is not None else 0
    if parent is not None and l not in lengths:         # now that both ends are known: the limb's own length, and once more with it
        d = np.concatenate([np.linalg.norm(J[:, l] - J[:, above[0]], axis=1), np.linalg.norm(J[:, r] - J[:, above[1]], axis=1)])
        if (~np.isnan(d)).sum() >= 6:
            lengths[l] = float(np.nanmedian(d))
            J[:, [l, r]], used[:, [l, r]] = np.nan, 0
            follow_pair(J, used, seen, times, l, r, above, lengths, named)


def settle(J, used, row, n, l, r, A, B):
    """The two points moved to where the lines of sight of the views that agree with them come nearest."""
    obs = {l: [], r: []}
    for _, c, q, d, w in row:
        e = np.array([[np.linalg.norm(c.px(X) - q[k]) / c.ppm for k in (l, r)] for X in (A, B)])
        m = np.minimum(e, body3d.LIMIT)
        pick = (l, r) if m[0, 0] + m[1, 1] <= m[0, 1] + m[1, 0] else (r, l)
        for to, k in zip((l, r), pick):
            obs[to].append((c, q[k], d[k], float(w[k])))
    for j, Y in ((l, A), (r, B)):
        o = [x for x in obs[j] if x[3] > 0.02]
        if len(o) < 2:
            continue
        pos, ray, w = np.array([x[0].pos for x in o]), np.array([x[2] for x in o]), np.array([x[3] for x in o])
        near = lambda Y: np.array([np.linalg.norm(x[0].px(Y) - x[1]) / x[0].ppm for x in o])     # noqa: E731
        for _ in range(4):
            e = near(Y)
            if (e < body3d.LIMIT).sum() < 2:
                break
            u = w * (e < body3d.LIMIT) / (1 + (e / 0.05) ** 2)
            M = (np.eye(3)[None] - ray[:, :, None] * ray[:, None, :]) * u[:, None, None]
            Y = np.linalg.solve(M.sum(0) + 1e-9 * np.eye(3), (M @ pos[:, :, None]).sum(0)[:, 0])
        e = near(Y)
        if (e < body3d.LIMIT).sum() >= 2:
            J[n, j], used[n, j] = Y, int((e < body3d.LIMIT).sum())


def camera_at(t, c):
    """The camera between two pictures: the nearer one, turned towards the other in proportion."""
    hi = int(np.clip(np.searchsorted(t.c, c), 1, len(t.c) - 1))
    a, b = t.cam[hi - 1], t.cam[hi]
    w = float(np.clip((c - t.c[hi - 1]) / (t.c[hi] - t.c[hi - 1]), 0, 1))
    R = a.R * (1 - w) + b.R * w
    u, _, vt = np.linalg.svd(R)
    return body3d.View(dict(shot=t.shot, people=[], score=t.score, camera=dict(position=a.pos, rotation=u @ vt, focal=a.f * (1 - w) + b.f * w, k1=a.k1 * (1 - w) + b.k1 * w)))


def ask_toes(shots):
    """Toes for every picture that has joints and an ankle and no toes yet, all shots in one request."""
    want = [(s, k) for s in shots for k in sorted(s.joints) if k not in s.toes and s.joints[k][1][[15, 16]].max() >= 0.10]
    if want:
        for (s, k), seen in zip(want, pose.toes([(s.keep[k], around(*s.joints[k]), s.turns[k]) for s, k in want])):
            s.toes[k] = pose.own_toes(*s.joints[k], seen)
    return len(want)


def toes(T, at, times, fps, near, J, trust):
    """The two toes at every instant, for finished ankles. In each view a foot goes with the 3D ankle its own ankle lies on, whatever the view calls
    left; a view whose ankle is off does not count for that toe. -> (instants, 2, 3) with nan, views used (instants, 2)"""
    P, used = np.full((len(times), 2, 3), np.nan), np.zeros((len(times), 2), int)
    seen = []
    for t in T:             # left and right as this track has them now
        own = [t.owner.toes.get(k) or (np.full((2, 2), np.nan), np.zeros(2)) for k in t.k]
        t.toe = np.array([q[::-1] if x else q for (q, _), x in zip(own, t.swapped["legs"])]).reshape(-1, 2, 2)
        t.toe_conf = np.array([w[::-1] if x else w for (_, w), x in zip(own, t.swapped["legs"])]).reshape(-1, 2)
    for t, (s, o) in zip(T, at):
        c = times * fps / s + o
        seen.append([t.at(c, f, GAP) for f in ("xy", "toe", "toe_conf")])
    for n, x in enumerate(times):
        ankles, obs = J[n, [15, 16]], ([], [])
        for (xy, toe, conf), t, (s, o), w in zip(seen, T, at, trust):
            if np.isnan(xy[n, 15, 0]):
                continue
            c = camera_at(t, x * fps / s + o)
            c.scale(near)
            e = np.linalg.norm(c.px(ankles)[:, None] - xy[n, [15, 16]][None], axis=2) / c.ppm       # nan where there is no 3D ankle
            e = np.where(np.isnan(e), CAP, np.minimum(e, CAP))
            for k, own in enumerate((0, 1) if e[0, 0] + e[1, 1] <= e[0, 1] + e[1, 0] else (1, 0)):
                if e[k, own] < body3d.LIMIT and not np.isnan(toe[n, own, 0]):
                    obs[k].append((c, toe[n, own], c.ray(toe[n, own]), float(conf[n, own] * t.score * w)))
        for k in (0, 1):
            Y, use, _ = body3d.toe(obs[k], None if np.isnan(ankles[k, 0]) else ankles[k])
            if Y is not None:
                P[n, k], used[n, k] = Y, len(use)
    return P, used


def struck(J, P, times, foot):
    """The kicking foot at contact: which way it points, how it moves, and which side of it goes first. That side is where it would meet something in
    its way; the ball is not looked at here."""
    z, k = int(np.argmin(np.abs(times))), foot - 15
    if np.isnan(P[z, k, 0]) or np.isnan(J[z, foot, 0]):
        return None
    out = dict(foot=("left", "right")[k], **body3d.direction(J[z, foot], P[z, k]), leading_part=None)
    a = max(0, z - 2)
    middle = (J[[a, z], foot] + P[[a, z], k]) / 2
    if a == z or np.isnan(middle).any() or np.isnan(J[z, foot - 2, 0]):
        return out
    v = (middle[1] - middle[0]) / (times[z] - times[a])
    ahead = np.array(P[z, k] - J[z, foot])
    ahead /= np.linalg.norm(ahead)
    shin = J[z, foot - 2] - J[z, foot]
    top = shin - (shin @ ahead) * ahead                     # up out of the laces
    out["speed"] = round(float(np.linalg.norm(v)), 1)
    if np.linalg.norm(top) < 0.25 * np.linalg.norm(shin):    # foot stretched in line with the shin: laces, inside and outside cannot be told apart
        return out
    top /= np.linalg.norm(top)
    inside = np.cross(ahead, top) * (1 if k == 1 else -1)     # to his left for the right foot, to his right for the left one
    v = v / max(1e-9, np.linalg.norm(v))
    share = {"toe": v @ ahead, "heel end": -v @ ahead, "laces": v @ top, "sole": -v @ top, "inside": v @ inside, "outside": -v @ inside}
    out["leading_part"] = max(share, key=share.get)
    out["leading_shares"] = {n: round(float(x), 2) for n, x in share.items() if x > 0}
    return out


def smooth(J, reach=2, off=0.10):
    """A straight-to-curved fit through each joint's near neighbours in time. -> (smoothed, raw with far-off points taken out, points taken out)"""
    raw, out = J.copy(), np.full_like(J, np.nan)
    n, gone = len(J), 0
    for _ in range(2):
        far = []
        for j in range(J.shape[1]):
            for k in range(n):
                near = [m for m in range(max(0, k - 3), min(n, k + 4)) if m != k and not np.isnan(raw[m, j, 0])]
                if not np.isnan(raw[k, j, 0]) and len(near) >= 4:
                    x = np.array(near) - k
                    if np.ptp(x) >= 4 and x.min() < 0 < x.max():
                        here = np.median([raw[a, j] + (raw[b, j] - raw[a, j]) * (k - a) / (b - a) for a in near if a < k for b in near if b > k], 0)
                        d = np.linalg.norm(raw[k, j] - here)
                        if d > off + 0.5 * np.median(np.linalg.norm(np.diff(raw[near, j], axis=0), axis=1)):
                            far.append((k, j))
        for k, j in far:
            raw[k, j] = np.nan
        gone += len(far)
        if not far:
            break
    for j in range(J.shape[1]):
        for k in range(n):
            m = np.array([m for m in range(max(0, k - reach), min(n, k + reach + 1)) if not np.isnan(raw[m, j, 0])])
            if len(m) >= 3 and m.min() <= k <= m.max():
                x = (m - k) / (reach + 1)
                w = np.sqrt((1 - np.abs(x) ** 3) ** 3)
                A = np.stack([np.ones(len(m)), x, x ** 2][: 3 if len(m) > 3 else 2], 1)
                out[k, j] = np.linalg.lstsq(A * w[:, None], raw[m, j] * w[:, None], rcond=None)[0][0]
            elif not np.isnan(raw[k, j, 0]):
                out[k, j] = raw[k, j]
    return out, raw, gone


def name(T, at, times, fps, J):
    """Left and right, said once for the whole window: the model's own names in every picture, the face, the knees, and shoulders against hips.
    -> the joints with the right names, what each of these says (-1 to 1)"""
    say = {}
    for g, pairs in GROUPS.items():
        yes = total = 0.0
        for t, (s, o) in zip(T, at):
            x = (t.c - o) * s / fps
            for n, c in enumerate(t.cam):
                m = int(np.argmin(np.abs(times - x[n])))
                if abs(times[m] - x[n]) > 0.6 / fps:
                    continue
                for l, r in pairs:
                    if np.isnan(J[m, [l, r], 0]).any():
                        continue
                    renamed = getattr(t, "inner", t.swapped)[g] if (l, r) == pairs[0] else t.swapped[g]        # `inner`: sides.py only
                    q, k = c.px(J[m, [l, r]]), [r, l] if renamed[n] else [l, r]          # the model's own names, before `steady`
                    a, b = np.linalg.norm(q - t.xy[n][k], axis=1).sum(), np.linalg.norm(q - t.xy[n][k[::-1]], axis=1).sum()
                    w = float(t.conf[n][[l, r]].min()) * abs(a - b) / max(a + b, 1e-6)
                    yes, total = yes + w * np.sign(b - a), total + w
        say[g] = yes / total if total else 0.0
    cues = {"face": [], "knees": [], "twist": []}
    for P in J:
        L = [None if np.isnan(p[0]) else p for p in P]
        if any(L[j] is None for j in (5, 6, 11, 12)):
            continue
        for k, v in body3d.sides([type("V", (), {"people": [{"score": 1.0}]})], {0: (0, (0, 0))}, L).items():
            if k in cues:
                cues[k].append(v)
        cues["twist"].append(body3d.twist(L))
    cues = {k: float(np.mean(v)) if v else 0.0 for k, v in cues.items()}
    best = max(itertools.product((1, -1), repeat=2), key=lambda w: w[0] * (say["arms"] + 0.7 * cues["face"]) + w[1] * (say["legs"] + 0.7 * cues["knees"]) + w[0] * w[1] * cues["twist"])
    a, l = best
    k = body3d.order(a < 0, l < 0)
    return J[:, k], k, {"names, arms": a * say["arms"], "names, legs": l * say["legs"], "face": a * cues["face"], "knees": l * cues["knees"], "shoulders with hips": a * l * cues["twist"]}


# ---- the pictures of one view
class Shot:
    """Pictures, cameras and joints of one view around contact; offsets are pictures from the contact frame."""

    def __init__(self, video, v, body, fps, pool, hosted=None):
        self.hosted = hosted
        self.video, self.v, self.fps, self.pool, self.shot, self.contact = video, v, fps, pool, v["shot"], v["frame"]
        self.lo, self.hi = v["range"][0] - v["frame"], v["range"][1] - v["frame"]
        self.start = track.from_json(v["camera"])
        self.view = body3d.View(dict(shot=v["shot"], people=[], camera=v["camera"], score=v["score"]))
        q = self.view.px(body[~np.isnan(body[:, 0])])
        self.box = around(q, np.ones(len(q)), 0.2)
        self.cams, self.grey, self.joints, self.jobs, self.stops, self.facts = {0: self.start}, {}, {}, {}, {}, {}
        self.reach = {-1: 0, 1: 0}
        self.keep, self.turns, self.toes = {}, {}, {}
        self.ready, self.failed = threading.Condition(), None

    def look(self, back, ahead, wanted):
        """Reads the pictures out to `back` and `ahead`, follows the background through them, and asks for the anchors."""
        try:
            back, ahead = max(back, self.lo), min(ahead, self.hi)
            for side, end in ((-1, back), (1, ahead)):
                ks = range(self.reach[side] + side, end + side, side) if side * (end - self.reach[side]) > 0 else ()
                if not len(ks) or side in self.stops:
                    continue
                near = 0 if self.reach[side] == 0 else self.reach[side]
                got = self.video.grab([self.contact + k for k in ([0] if 0 not in self.grey else []) + list(ks)])
                got = {f - self.contact: im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC) for f, im in got.items()}
                with self.ready:
                    self.grey.update({k: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for k, im in got.items()})
                    self.keep.update({k: got[k] for k in got if k in wanted or k == 0})
                    self.ready.notify_all()
                m = 0.4 * max(self.box[2] - self.box[0], self.box[3] - self.box[1])
                cams, facts, why = track.follow([self.grey[near]] + [self.grey[k] for k in ks], self.cams[near], self.box + np.array([-m, -m, m, m]))
                self.cams.update(dict(zip(ks, cams[1:])))
                self.facts.update(dict(zip(ks, facts[1:])))
                self.reach[side] = end
                if why:
                    self.stops[side] = (ks[len(cams) - 1], why)
                last = near + side * (len(cams) - 1)
                for k in {last} - {near}:
                    self.jobs[k] = self.pool.submit(track.anchor, got[k], track.to_json(self.cams[k]))
        except Exception as error:  # noqa: BLE001
            self.failed = "failed: %s" % str(error)[:150]
        with self.ready:
            self.done = True
            self.ready.notify_all()

    def __getitem__(self, k):
        """The picture at offset k, as soon as it has been read."""
        with self.ready:
            self.ready.wait_for(lambda: k in self.keep or self.failed or getattr(self, "done", False), 60)
            if k not in self.keep:
                raise KeyError(self.failed or "picture %+d is missing" % k)
            return self.keep[k]

    def people(self, order):
        """The pose model along `order` (offsets outwards), going on from the joints already there."""
        side = np.sign(order[-1]) if order else 0
        have = [k for k in self.joints if k * side >= 0]
        if have:
            k = max(have, key=abs)
            first, box = self.joints[k][0], around(*self.joints[k])
        else:
            first, box = None, self.box
        todo = [k for k in order if k not in self.joints]
        if self.hosted:
            got, why = follow(self, todo, box, first, self.hosted.look, chosen=self.hosted.chosen)
            self.turns.update({k: None for k in got})       # its best turn says nothing about how ViTPose, which finds the toes, sees him best
        else:
            got, why = follow(self, todo, box, first, turns=self.turns)
        self.joints.update(got)
        if why:
            self.stops.setdefault("him %+d" % side, why)

    def outwards(self, order):
        """`people` both ways from contact. The hosted model is slow to answer but takes many calls at once: there the two ways go side by side."""
        early, late = [k for k in reversed(order) if k <= 0], [k for k in order if k > 0]
        if not self.hosted:
            self.people(early), self.people(late)
            return
        self.people([k for k in early if k == 0])
        with ThreadPoolExecutor(2) as run:
            for w in [run.submit(self.people, [k for k in early if k < 0]), run.submit(self.people, late)]:
                w.result()

    def settled(self):
        """The cameras after the anchors: pulled onto the lines where an anchor passed the chain's accept rule; cut off where good lines say otherwise."""
        good, seen, cams = {0: self.start}, {}, dict(self.cams)
        for k, job in sorted(self.jobs.items(), key=lambda x: abs(x[0])):
            a = job.result()
            seen[k] = {n: a[n] for n in ("accepted", "markings", "line_px", "pull_px")}
            if a["accepted"] and a["camera"]:
                good[k] = track.from_json(a["camera"])
            elif a["markings"] >= 5 and a["pull_px"] > track.MOST_PULL:
                self.stops.setdefault(int(np.sign(k)), (k, "the painted lines are %.0f px off" % a["pull_px"]))
                cams = {m: c for m, c in cams.items() if not (m * k > 0 and abs(m) > abs(k) // 2)}
        return track.correct(cams, {k: c for k, c in good.items() if k in cams}), seen

    def clock(self):
        ks = sorted(k for k in self.grey if k - 1 in self.grey)
        change, near = {}, sorted(self.joints)
        for k in ks:
            q = self.joints[min(near, key=lambda m: abs(m - k))][0]
            lo, hi = q.min(0), q.max(0)
            m = 0.4 * (hi - lo).max()
            x0, y0, x1, y1 = (int(z) for z in np.clip([*(lo - m), *(hi + m)], 0, [1919, 1079] * 2))
            change[k] = float(cv2.absdiff(self.grey[k][y0:y1 + 1, x0:x1 + 1], self.grey[k - 1][y0:y1 + 1, x0:x1 + 1]).mean())
        return clock(change)


def offsets(back, ahead, dense=DENSE, step=SPARSE):
    """The pictures looked at: every one near contact, fewer further out."""
    return [k for k in range(back, ahead + 1) if abs(k) <= dense or (abs(k) - dense) % step == 0 or k in (back, ahead)]


def refuse(why, views=(), **more):
    return dict(verdict="refused", why=[why], names=NAMES, times=[], joints=None, views=list(views), checks={}, **more)


def build(video, views, body, pool, fps=None, true=None, motion="vitpose", sides="view"):
    """`make`, with the joints from ViTPose or, with a motion of HOSTED_MODELS or a Roboflow model id, from that hosted model; then the event also says so, in `motion_pose`.
    sides: "view", left and right without jumps view by view; "window", from all views over the whole window (sides.py)."""
    if motion == "vitpose":
        return make(video, views, body, pool, fps, true, sides=sides)
    hosted = Hosted(motion)
    return dict(make(video, views, body, pool, fps, true, hosted, sides), motion_pose=hosted.facts())


def make(video, views, body, pool, fps=None, true=None, hosted=None, sides="view"):
    """views: [{shot, frame (contact), range [first, last], camera, score}]; body: the body3d event. Never raises for want of data.
    true: for scoring only, {shot: {offset: (camera, real time in pictures)}} to use instead of our own cameras and speeds."""
    t0, spent = time.time(), {}
    fps = fps or video.fps
    if not body or not body.get("joints"):
        return refuse("no 3D body at contact to start from")
    if len(views) < 2:
        return refuse("only %d view with a camera; at least 2 are needed" % len(views))
    J0 = np.array([[np.nan] * 3 if p is None else p for p in body["joints"]], float)
    where = np.nanmean(J0[5:], 0)
    fit, chosen, dropped = {v["shot"]: v.get("miss_pct") or 99 for v in body["views"]}, [], {}
    for v in sorted(views, key=lambda v: fit.get(v["shot"], 99)):
        twin = next((c for c in chosen if np.linalg.norm(np.subtract(c["camera"]["position"], v["camera"]["position"])) < SAME_PLACE), None)
        if twin:
            dropped[v["shot"]] = "the same camera as shot %d" % twin["shot"] if isinstance(twin["shot"], int) else "the same camera as %s" % twin["shot"]
        else:
            chosen.append(v)
    if len(chosen) < 2:
        return refuse("all views are from one camera", [dict(shot=v["shot"], used=False, why=dropped.get(v["shot"])) for v in views])
    apart_from = [dict(shot=n, used=False, why=w) for n, w in dropped.items()]
    shots = [Shot(video, v, J0, fps, pool, hosted) for v in sorted(chosen, key=lambda v: v["shot"])]
    back, ahead = -round(BEFORE * fps), round(AFTER * fps)

    def both(asked):            # {shot: (back, ahead)}: cameras and joints side by side
        with ThreadPoolExecutor(2 * len(shots)) as run:
            # on a side where the background following has stopped before, `look` reads no more: only the pictures already there
            wanted = {s: [k for k in offsets(max(a, s.lo), min(b, s.hi)) if int(np.sign(k)) not in s.stops or k in s.keep] for s, (a, b) in asked.items()}
            for s, (a, b) in asked.items():
                s.done = False
                run.submit(s.look, a, b, set(wanted[s]))
            waiting = [run.submit(s.outwards, wanted[s]) for s in asked]
            for w in waiting:
                w.result()
    try:
        both({s: (back, ahead) for s in shots})
    except (pose.PoseError, KeyError) as error:
        return refuse("no joints: %s" % str(error)[:150])
    spent["pictures, cameras and joints"] = round(time.time() - t0, 1)
    asking = ThreadPoolExecutor(1)              # toes change nothing below, so they are found meanwhile
    toe_jobs = [asking.submit(timed, ask_toes, shots)]

    def tracks(live):
        T = []
        for s in live:
            clk, same = s.clock()
            cams = {k: track.to_json(c) for k, c in s.settled()[0].items()}
            if true:
                cams, clk = {k: x[0] for k, x in true[s.shot].items()}, {k: x[1] for k, x in true[s.shot].items()}
            t = Track(dict(shot=s.shot, score=s.v["score"], joints=s.joints, cameras=cams, clock=clk))
            t.owner, t.same = s, same
            if len(t.k) < 8:
                dropped[s.shot] = "only %d pictures with a camera and joints" % len(t.k)
                continue
            t.steady()
            T.append(t)
        return T

    def places(T):
        return any(np.linalg.norm(a.pos - b.pos) > SAME_PLACE for a, b in itertools.combinations(T, 2))
    t1, T = time.time(), tracks(shots)
    longer = False
    while True:
        if len(T) < 2 or not places(T):
            return refuse("fewer than 2 directions left", describe(shots, None, dropped, {}) + apart_from, seconds=round(time.time() - t0, 1))
        at, how = speeds(T, fps, where, [(1.0, 0.0)] * len(T) if true else None)
        fastest = max(s for s, _ in at)
        if fastest > 1.3:                      # the first shot was itself slowed down: the fastest one is taken as real speed
            at = [(s / fastest, o) for s, o in at]
        if not longer:                          # slow replays: further out, to cover the same time
            longer = True
            more = {t.owner: (round(back / s + o) if s < 0.85 else back, round(ahead / s + o) if s < 0.85 else ahead) for t, (s, o) in zip(T, at)}
            if any(m != (back, ahead) for m in more.values()):
                t2 = time.time()
                both({s: m for s, m in more.items() if m != (back, ahead)})
                toe_jobs.append(asking.submit(timed, ask_toes, shots))
                spent["further out in the slow views"] = round(time.time() - t2, 1)
                T = tracks([t.owner for t in T])
                continue
        times = np.arange(back, ahead + 1) / fps
        if sides == "window":
            settled = window.settle(T, at, times, fps, where, GROUPS, LIMB, camera_at, GAP)
            J, used, have, miss, trust = bodies(T, at, times, fps, where, window.FIRM)
        else:
            J, used, have, miss, trust = bodies(T, at, times, fps, where)
        middle = [float(np.median(m)) if len(m) else 1.0 for m in miss]
        v = int(np.argmax(middle))
        rest = T[:v] + T[v + 1:]
        if middle[v] > WORST_VIEW and len(rest) >= 2 and places(rest):
            dropped[T[v].shot] = "does not fit the other views (%.0f cm off)" % (100 * middle[v])
            T = tracks([t.owner for t in rest])
            continue
        break
    J, k, says = name(T, at, times, fps, J)
    used = used[:, k]
    spent["speeds and 3D"] = round(time.time() - t1 - spent.get("further out in the slow views", 0), 1)
    t3, tips, toe_note = time.time(), (np.full((len(times), 2, 3), np.nan), np.zeros((len(times), 2), int)), None
    try:
        jobs = [j.result() for j in toe_jobs]
        spent["waiting for toes"], spent["toes, meanwhile"] = round(time.time() - t3, 2), round(sum(x for _, x in jobs), 2)
        tips = toes(T, at, times, fps, where, J, trust)
    except Exception as error:  # noqa: BLE001              never at the cost of the body
        toe_note = str(error)[:200]
    spent["toes, added"] = round(time.time() - t3, 2)
    r = report(T, at, how, times, fps, J, used, have, miss, trust, says, J0, tips)
    r["toe_note"] = toe_note
    if sides == "window":
        doubt = {g: window.stretches(T, at, times, fps, J, GROUPS[g], g) for g in GROUPS}
        shown = np.array([[[np.nan] * 3 if p is None else p for p in P] for P in r["joints"] or []], float).reshape(-1, 17, 3)
        lost = {g: window.holes(np.array(r["times"][:len(shown)]), shown, GROUPS[g], settled[g]["turns"]) for g in settled}
        r["sides"] = dict(how="window", **settled, doubtful=doubt, lost=lost)
        if any(doubt.values()):
            r["why"].append("left and right may be exchanged for a stretch: %s" % {g: x for g, x in doubt.items() if x})
            r["verdict"] = "rough" if r["verdict"] == "good" else r["verdict"]
        if lost.get("legs"):
            r["why"].append("knees or ankles are lost where a view changes left and right, the legs may change places there: %s" % lost["legs"])
            r["verdict"] = "rough" if r["verdict"] == "good" else r["verdict"]
        if r["verdict"] != "refused" and r["peak_foot_speed"] < window.STILL:
            r.update({n: None if n in ("joints", "kicking_foot_at_contact") else [None] * len(r["times"]) for n in ("joints", "kicking_foot_at_contact", *pose.TOE_NAMES)},
                     verdict="refused", why=["the kicking foot was not followed near contact: %.1f m/s at most" % r["peak_foot_speed"]] + r["why"])
    r["views"] = describe(shots, r.pop("rows"), dropped, dict(zip([t.shot for t in T], trust))) + apart_from
    r.update(seconds=round(time.time() - t0, 1), spent=spent, crops=sum(len(s.joints) for s in shots), fps=fps, contact_moved_cm=r["checks"].get("same body as at contact", {}).get("value"))
    return r


def timed(f, *a):
    t = time.time()
    return f(*a), time.time() - t


def describe(shots, rows, dropped, trust):
    out = []
    for s in shots:
        row = dict(shot=s.shot, used=bool(rows and s.shot in rows), why=dropped.get(s.shot), contact=s.contact)
        row["stopped"] = [("%+d: %s" % x if isinstance(x, tuple) else x) for x in s.stops.values()]
        cams, anchors = s.settled() if s.jobs else ({}, {})
        row["camera"] = dict(first=min(s.cams), last=max(s.cams), lines_checked=len(anchors), lines_accepted=sum(a["accepted"] for a in anchors.values()), anchors={str(k): a for k, a in anchors.items()})
        out.append({**row, **(rows or {}).get(s.shot, {})})
    return out


def report(T, at, how, times, fps, J, used, have, miss, trust, says, J0, tips):
    body_ok = (~np.isnan(J[:, 5:, 0])).sum(1) >= 8
    zero = int(np.argmin(np.abs(times)))
    a = b = zero                            # the stretch round contact without a hole of more than 2 instants
    if not body_ok[zero - 1:zero + 2].any():
        return dict(refuse("no body at contact in the sequence"), rows={})
    while a > 0 and body_ok[max(0, a - 3):a].any():
        a -= 1
    while b < len(times) - 1 and body_ok[b + 1:b + 4].any():
        b += 1
    while not body_ok[a]:
        a += 1
    while not body_ok[b]:
        b -= 1
    J, used, have, times = J[a:b + 1], used[a:b + 1], have[a:b + 1], times[a:b + 1]
    raw = J.copy()
    J, _, gone = smooth(J)
    P, toe_views = smooth(tips[0][a:b + 1])[0], tips[1][a:b + 1]
    for n, k in itertools.product(range(len(P)), (0, 1)):       # once more, now that both ends are smoothed
        if not np.isnan(P[n, k, 0]) and (np.isnan(J[n, 15 + k, 0]) or body3d.fits(P[n, k], J[n, 15 + k])):
            P[n, k] = np.nan
    shake = 100 * np.linalg.norm(raw[1:-1, 5:] - (raw[2:, 5:] + raw[:-2, 5:]) / 2, axis=2)          # how far a point is from the middle of its neighbours
    dt = 1 / fps
    speed = {j: np.linalg.norm(np.diff(J[:, j], axis=0), axis=1) / dt for j in (15, 16)}
    near = (times[1:] > -0.10) & (times[1:] <= 0.02)
    peak = {j: float(np.nanmax(np.where(near, v, np.nan))) if (near & ~np.isnan(v)).any() else 0.0 for j, v in speed.items()}
    foot = max(peak, key=peak.get)
    limbs, limb_off, odd = {}, [], []
    for n, (p, q) in body3d.PAIRS.items():
        L = [np.linalg.norm(J[:, p + s] - J[:, q + s], axis=1) for s in (0, 1)]
        limbs[n] = [[round(float(np.nanmedian(x)), 3), round(100 * float(np.nanpercentile(np.abs(x - np.nanmedian(x)), 80)), 1)] if (~np.isnan(x)).any() else None for x in L]
        if None not in limbs[n]:
            limb_off += [x[1] / 100 / x[0] for x in limbs[n]]
            if body3d.uneven(limbs[n][0][0], limbs[n][1][0]):
                odd.append(n)
    checks = {}

    def check(n, ok, value, limit):
        checks[n] = dict(ok=None if ok is None else bool(ok), value=value, limit=limit)
    count = [len(h) for h in have]
    pct = {t.shot: round(100 * float(np.median(m)) / 1.8, 1) for t, m in zip(T, miss) if len(m)}
    check("length, s", times[0] <= -0.3 and times[-1] >= 0.1, [round(float(times[0]), 2), round(float(times[-1]), 2)], "from -0.30 or before to 0.10 or after")
    check("views at each instant", np.mean(np.array(count) >= 3) >= 0.7, count, "3 or more at 7 in 10 instants")
    check("miss against the pictures, % of his height", np.median(list(pct.values())) <= 4 and max(pct.values()) <= 8, pct, "middle view at most 4, worst at most 8")
    check("joints found", np.isnan(J[:, 5:, 0]).mean() <= 0.08, round(100 * float(1 - np.isnan(J[:, 5:, 0]).mean())), "92% or more")
    check("limbs keep their length", bool(limb_off) and np.median(limb_off) <= 0.08 and max(limb_off) <= 0.2, limbs, "8 in 10 instants within 8% (middle limb), 20% (worst); values: metres, cm off")
    check("left and right limbs alike", not odd, odd, "within 25%")
    check("shaking before smoothing, cm", np.nanmedian(shake) <= 3 and np.nanpercentile(shake, 90) <= 10, [round(float(np.nanmedian(shake)), 1), round(float(np.nanpercentile(shake, 90)), 1)], "middle at most 3, 9 in 10 within 10")
    sure = says["names, arms"] + says["face"] > 0.3 and says["names, legs"] + says["knees"] > 0.3 and says["shoulders with hips"] > 0.2
    check("left is left", sure, {n: round(float(x), 2) for n, x in says.items()}, "names with face, names with knees: together over 0.3; shoulders with hips over 0.2")
    first = {f["shot"]: f for f in how["first"]}
    loose = [f["shot"] for f in how["first"] if f["nearly_as_good"][1] / f["nearly_as_good"][0] > 1.6]
    check("speed of each view is clear", not loose, loose, "no other speed more than 1.6 times apart fits nearly as well")
    check("kicking foot at its fastest, m/s", 6 <= peak[foot] <= 30, round(peak[foot], 1), "6 to 30, from 0.10 s before contact")
    z = int(np.argmin(np.abs(times)))
    both = ~np.isnan(J[z, 5:, 0]) & ~np.isnan(J0[5:, 0])
    apart_cm = {n: 100 * float(np.median(np.linalg.norm(J[z, k][5:][both[k[5:] - 5] & both] - J0[5:][both[k[5:] - 5] & both], axis=1))) for n, k in (("as named", body3d.order(0, 0)), ("legs swapped", body3d.order(0, 1)), ("arms swapped", body3d.order(1, 0)), ("both swapped", body3d.order(1, 1)))} if both.sum() >= 6 else {}
    check("same body as at contact", None if not apart_cm else apart_cm["as named"] <= 10 and min(apart_cm, key=apart_cm.get) == "as named", {n: round(x) for n, x in apart_cm.items()}, "within 10 cm of the one 3D body, and closest with the names as they are")
    low = float(np.nanmin(J[:, [15, 16], 2]))
    check("feet not below the grass, m", low >= -0.10, round(low, 2), "ankles above -0.10")
    size = [None if x is None else x[0] for n in ("thigh", "shin") for x in limbs[n]]
    trunk = float(np.nanmedian(np.linalg.norm((J[:, 5] + J[:, 6] - J[:, 11] - J[:, 12]) / 2, axis=1)))
    tall = None if None in size else 0.41 + sum(size) / 2 + trunk
    check("standing height, m", None if tall is None else 1.5 <= tall <= 2.0, None if tall is None else round(tall, 2), "1.5 to 2.0")
    failed = [n for n, c in checks.items() if c["ok"] is False]
    why = ["%s: %s (should be %s)" % (n, checks[n]["value"], checks[n]["limit"]) for n in failed]
    bad = [n for n, x in (("too short: %.2f s" % (times[-1] - times[0]), times[-1] - times[0] < 0.2), ("off the pictures", np.median(list(pct.values())) > 8),
                          ("limbs change their length", bool(limb_off) and np.median(limb_off) > 0.2), ("not a person's height", tall is not None and not 1.2 <= tall <= 2.4),
                          ("it shakes", np.nanpercentile(shake, 90) > 30)) if x]
    rows = {}
    slowest = limb_speed(T, at, fps)
    for t, (s, o), m, w in zip(T, at, miss, trust):
        c = times * fps / s + o
        near_k = [int(t.k[i]) if abs(t.c[i] - x) <= 2 else None for x, i in ((x, int(np.argmin(np.abs(t.c - x)))) for x in c)]
        cams, shown = t.owner.settled()[0], []
        clk = t.owner.clock()[0]
        for x in c:                         # the picture to show: any picture with a camera, not only those with joints
            k = min(cams, key=lambda k: (abs(clk.get(k, 1e9) - x), abs(k)))
            shown.append(k if abs(clk.get(k, 1e9) - x) <= 1.01 else None)
        rows[t.shot] = dict(speed=round(s, 3), shift=round(o, 2), speed_range=first.get(t.shot, {}).get("nearly_as_good"), speed_from_limbs=slowest.get(t.shot), repeated=len(t.same), trust=round(w, 2),
                            miss_cm=round(100 * float(np.median(m)), 1), miss_pct=pct.get(t.shot), pictures_with_joints=len(t.k), instants=int(sum(x is not None for x in near_k)),
                            frames=[None if k is None else t.owner.contact + k for k in shown],
                            cameras=[None if k is None else pack(cams[k]) for k in shown])
    return dict(verdict="refused" if bad else "rough" if failed else "good", why=bad + why, names=NAMES, times=[round(float(x), 4) for x in times],
                joints=None if bad else [[None if np.isnan(p[0]) else [round(float(x), 3) for x in p] for p in P] for P in J],
                **{n: [None if bad or np.isnan(p[0]) else [round(float(x), 3) for x in p] for p in P[:, k]] for k, n in enumerate(pose.TOE_NAMES)}, toe_views=toe_views.tolist(),
                kicking_foot_at_contact=None if bad else struck(J, P, times, foot),
                n_views=count, joint_views=used.tolist(), kicking_foot=NAMES[foot], foot_speed=[None if np.isnan(x) else round(float(x), 1) for x in np.r_[np.nan, speed[foot]]], peak_foot_speed=round(peak[foot], 1),
                taken_out=gone, pair_miss_cm=how["pair_miss_cm"], reference_shot=T[0].shot, checks=checks, rows=rows)


def pack(c):
    """Position 3, rotation by rows 9, focal, k1: what the page draws with."""
    return [round(float(x), 5) for x in c.position] + [round(float(x), 7) for x in np.ravel(c.rotation)] + [round(float(c.focal), 2), round(float(c.k1), 6)]


def limb_speed(T, at, fps):
    """A cross-check that uses no other view's lines of sight: how fast the ankles, knees and wrists move in each view, in metres per picture, against the
    first view over the same stretch of time. Views from other sides see other parts of the movement, so it is only a rough number."""
    def pace(t, s, o, half):
        x = (t.c - o) * s / fps
        v = []
        for n in range(1, len(t.k)):
            if abs(x[n]) <= half:
                e = t.xy[n, [7, 8, 9, 10, 13, 14, 15, 16]] - t.xy[n, 5:].mean(0) - t.xy[n - 1, [7, 8, 9, 10, 13, 14, 15, 16]] + t.xy[n - 1, 5:].mean(0)
                tall = np.linalg.norm(np.ptp(t.xy[n, 5:], 0))
                v.append(np.median(np.linalg.norm(e, axis=1)) / tall / (t.c[n] - t.c[n - 1]))
        return float(np.mean(v)) if len(v) >= 4 else None
    half = min(0.2, *(min(-(t.c[0] - o), t.c[-1] - o) * s / fps for t, (s, o) in zip(T, at)))
    p = [pace(t, s, o, max(half, 0.1)) for t, (s, o) in zip(T, at)]
    return {t.shot: None if not (x and p[0]) else round(at[0][0] * x / p[0], 2) for t, x in zip(T, p)}
