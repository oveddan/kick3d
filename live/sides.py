"""Left and right of the arms and of the legs, from all views and the whole window at once (step 7, `--sides window`; motion_sides.md).

Today's way (`--sides view`) removes the jumps inside each view first. A view whose model is wrong for a stretch then overrules its own right pictures.
Here no view is settled alone. At every instant each view is either as its track stands or exchanged: 2 ** views states. A state gives six 3D joints (the legs,
or the arms) and costs
    how far these miss the pictures, limbs off their length, and a little for every view that goes against its own model's name;
and going from state to state costs what the 3D joints speed up or slow down (a leg that turns into the other one changes its speed at once).
The cheapest way through the window is taken (Viterbi over pairs of states, as speeding up needs three instants), and the pictures are exchanged by it.
Knows nothing about which model drew the joints."""
import itertools

import numpy as np

import body3d

NAMED = 0.15            # per pair of joints and view: going against the model's name (as in sequence.py)
LIMB_OFF, LIMB_COST = 0.10, 0.5     # as in sequence.py
PUSH, PUSH_MOST = 0.15, 4.0         # metres per instant squared: a change of speed of this size costs 1 per joint; the most it can cost
SWITCH = 0.1            # per view that changes between two instants
MOST_STATES = 32
FIRM = 0.5              # what a name counts for in the 3D step afterwards (sequence.NAMED otherwise): it has been settled by then
SPLIT = 0.2             # a view may be exchanged in part: the pair next to the trunk (hips, shoulders) alone, or the two further out alone. What that costs per view and
                        # instant; None: only as a whole
EDGE = 2.0              # how many times the first and the last change of speed count: an exchange there has one such change, elsewhere two
WIDE = 4                # instants to each side that vote on whether a stretch is named the other way round
HOLE = 2                # instants without a joint: long enough for the two sides to change places unseen
STILL = 3.0             # m/s: a kicking foot slower than this near contact has not been followed


def points(row, pairs, states):
    """row: [(view number, camera, xy, rays, weights)]. -> 3D joints (states, pairs, 2, 3), what they miss (states)"""
    pos = np.array([c.pos for _, c, *_ in row])
    flip = np.array([[s >> v & 1 for v, *_ in row] for s in states], bool)
    X, cost = np.zeros((len(states), len(pairs), 2, 3)), np.zeros(len(states))
    two = [p for p in itertools.combinations(range(len(row)), 2) if np.linalg.norm(pos[p[0]] - pos[p[1]]) > 3.0]
    for i, pair in enumerate(pairs):
        ray, w = np.array([d[list(pair)] for *_, d, _ in row]), np.array([w[list(pair)] for *_, w in row])      # (views, 2, ...)
        for side in (0, 1):
            k = flip ^ bool(side)
            d, u = np.where(k[..., None], ray[None, :, 1], ray[None, :, 0]), np.where(k, w[None, :, 1], w[None, :, 0])      # (states, views, ...)
            A = np.eye(3) - d[..., None] * d[..., None, :]

            def solve(u):
                M = A * u[..., None, None]
                return np.linalg.solve(M.sum(1) + 1e-6 * np.eye(3), (M @ pos[None, :, :, None]).sum(1))[..., 0]

            def off(Y):
                return np.linalg.norm((A @ (Y[:, None] - pos[None])[..., None])[..., 0], axis=-1)

            def price(Y):
                return (u * np.minimum((off(Y) / body3d.LIMIT) ** 2, 1)).sum(1)
            tries = [solve(np.maximum(u, 1e-3))] + [solve(np.maximum(u, 1e-3) * np.isin(np.arange(len(row)), p)) for p in two]
            P = np.array([price(Y) for Y in tries])
            Y = np.array(tries)[P.argmin(0), np.arange(len(states))]
            for _ in range(3):
                e = off(Y)
                Z = solve(np.maximum(u, 1e-3) * (e < body3d.LIMIT) / (1 + (e / 0.05) ** 2) + 1e-6)
                Y = np.where((price(Z) < price(Y))[:, None], Z, Y)
            X[:, i, side] = Y
            cost += price(Y)
    return X, cost


def limbs(X, lengths, ranges):
    """What the two limbs of each side cost: off the usual range, or off their own length once that is known."""
    d = np.linalg.norm(X[:, 1:] - X[:, :-1], axis=-1)           # (states, limb, side)
    if lengths is None:
        off = np.maximum(np.maximum(ranges[:, :1] - d, d - ranges[:, 1:]), 0)
    else:
        off = np.abs(d - lengths[:, None])
    return (np.minimum((off / LIMB_OFF) ** 2, 6) * LIMB_COST).sum((1, 2))


def way(steps):
    """steps: [(instant, states, X, cost)]. The cheapest way, with a cost on changes of speed. -> the state at each step"""
    def turned(a, b):
        return SWITCH * np.array([[bin(int(x) ^ int(y)).count("1") for y in b] for x in a])
    if len(steps) < 3:
        return [int(s[1][s[3].argmin()]) for s in steps]
    (n0, s0, X0, c0), (n1, s1, X1, c1) = steps[:2]
    total, backs = c0[:, None] + c1[None] + turned(s0, s1), []                  # (state before, state now)
    for m, ((na, sa, Xa, _), (nb, sb, Xb, _), (nc, sc, Xc, cc)) in enumerate(zip(steps, steps[1:], steps[2:])):
        edge = EDGE if m in (0, len(steps) - 3) else 1.0
        v1 = (Xb[None] - Xa[:, None]) / (nb - na)                               # (a, b, pairs, sides, 3)
        v2 = (Xc[None] - Xb[:, None]) / (nc - nb)                               # (b, c, ...)
        best, back = np.zeros((len(sb), len(sc))), np.zeros((len(sb), len(sc)), int)
        for b in range(len(sb)):
            push = np.minimum((np.linalg.norm(v2[b][None] - v1[:, b][:, None], axis=-1) / PUSH) ** 2, PUSH_MOST).sum((-1, -2))      # (a, c)
            q = total[:, b][:, None] + edge * push
            back[b], best[b] = q.argmin(0), q.min(0)
        total = best + turned(sb, sc) + cc[None]
        backs.append(back)
    b, c = np.unravel_index(total.argmin(), total.shape)
    out = [int(c), int(b)]
    for back in reversed(backs):
        b, c = int(back[b, c]), int(b)
        out.append(b)
    return [int(s[1][i]) for s, i in zip(steps, reversed(out))]


def settle(T, at, times, fps, near, groups, limb, camera_at, gap):
    """Exchanges left and right in the pictures of the tracks T, group by group. -> facts for the event"""
    facts, n_v = {}, len(T)
    xy = [t.at(times * fps / s + o, "xy", gap) for t, (s, o) in zip(T, at)]
    conf = [t.at(times * fps / s + o, "conf", gap) for t, (s, o) in zip(T, at)]
    when = [(t.c - o) * s / fps for t, (s, o) in zip(T, at)]
    rows = []
    for n, x in enumerate(times):
        row = []
        for v, (t, (s, o)) in enumerate(zip(T, at)):
            if not np.isnan(xy[v][n, 5, 0]):
                c = camera_at(t, x * fps / s + o)
                row.append((v, c, xy[v][n], c.ray(xy[v][n]), conf[v][n] * t.score))
        rows.append(row if any(np.linalg.norm(a[1].pos - b[1].pos) > 3.0 for a, b in itertools.combinations(row, 2)) else [])
    for g, pairs in groups.items():
        steps, parts = [], (pairs,) if SPLIT is None else (pairs[:1], pairs[1:])
        for n, row in enumerate(rows):
            if not row:
                continue
            free = [v for v in range(n_v) if v not in [r[0] for r in row]]          # a view with no picture here has no say: one state for both
            states = np.array([s for s in range(2 ** n_v) if not any(s >> v & 1 for v in free)])
            found = []
            for part in parts:
                X, cost = points(row, part, states)
                for v, _, _, _, w in row:
                    renamed = bool(T[v].swapped[g][int(np.argmin(np.abs(when[v] - times[n])))])
                    against = (states >> v & 1).astype(bool) ^ renamed
                    cost = cost + against * NAMED * sum((w[l] + w[r]) / 2 for l, r in part)
                found.append((X, cost))
            if SPLIT is not None:                                                    # every state of the one part with every state of the other
                (X, cost), (Y, more) = found
                a, b = (k.ravel() for k in np.meshgrid(range(len(states)), range(len(states)), indexing="ij"))
                cost = cost[a] + more[b] + SPLIT * np.array([bin(int(k)).count("1") for k in states[a] ^ states[b]])
                few = np.argsort(cost, kind="stable")[:MOST_STATES]
                X, cost, states = np.concatenate([X[a[few]], Y[b[few]]], axis=1), cost[few], states[a[few]] | states[b[few]] << n_v
            elif len(states) > MOST_STATES:
                few = np.argsort(cost)[:MOST_STATES]
                states, X, cost = states[few], X[few], cost[few]
            steps.append((n, states, X, cost))
        if not steps:
            continue
        ranges = np.array([limb[l] for l, _ in pairs[1:]])
        lengths = None
        for _ in range(2):
            path = way([(n, s, X, c + limbs(X, lengths, ranges)) for n, s, X, c in steps])
            Q = np.array([X[int(np.flatnonzero(s == p)[0])] for (_, s, X, _), p in zip(steps, path)])
            lengths = np.median(np.linalg.norm(Q[:, 1:] - Q[:, :-1], axis=-1), axis=(0, 2))
        if SPLIT is not None:
            trunk, next_ = Q[:, 0, 0] - Q[:, 0, 1], Q[:, 1, 0] - Q[:, 1, 1]
            if ((trunk * next_).sum(1) / np.linalg.norm(trunk, axis=1)).mean() < 0:             # knees crossed under the hips for a moment: yes; over the whole window: no
                path = [p ^ ((2 ** n_v - 1) << n_v) for p in path]
        moment, changed = times[[s[0] for s in steps]], {}
        for v, t in enumerate(T):
            has = np.array([any(r[0] == v for r in rows[s[0]]) for s in steps])
            if not has.any():
                continue
            which = []
            for i, part in enumerate(parts):
                m, bits = moment[has], np.array([p >> (v + i * n_v) & 1 for p in path], bool)[has]
                which.append(bits[np.abs(when[v][:, None] - m[None]).argmin(1)])
                t.swap(g, which[-1], None if SPLIT is None else ("inner", "outer")[i])
            changed[str(t.shot)] = int(np.any(which, axis=0).sum())
        outer = [p >> n_v if SPLIT is not None else p for p in path]
        facts[g] = dict(exchanged=changed, turns=[round(float(b), 3) for a, b, p, q in zip(moment, moment[1:], outer, outer[1:]) if p != q])
    return facts


def stretches(T, at, times, fps, J, pairs, group):
    """Stretches in which most views' own names say the other way round than the finished joints do: [[from, to], ...], seconds. An honest doubt, not a fix."""
    vote = np.zeros(len(times))
    for t, (s, o) in zip(T, at):
        x = (t.c - o) * s / fps
        for n, c in enumerate(t.cam):
            m = int(np.argmin(np.abs(times - x[n])))
            if abs(times[m] - x[n]) > 0.6 / fps:
                continue
            for l, r in pairs[1:]:
                if np.isnan(J[m, [l, r], 0]).any():
                    continue
                q = c.px(J[m, [l, r]])
                own = t.xy[n][[r, l] if t.swapped[group][n] else [l, r]]
                a, b = np.linalg.norm(q - own, axis=1).sum(), np.linalg.norm(q - own[::-1], axis=1).sum()
                vote[m] += float(t.conf[n][[l, r]].min()) * (b - a) / max(a + b, 1e-6)
    wide = np.array([vote[max(0, n - WIDE):n + WIDE + 1].sum() for n in range(len(vote))])
    out, a = [], None
    for n, bad in enumerate([*(wide < 0), False]):
        if bad and a is None:
            a = n
        elif not bad and a is not None:
            if n - a >= WIDE:
                out.append([round(float(times[a]), 2), round(float(times[n - 1]), 2)])
            a = None
    return out


def holes(times, J, pairs, turns):
    """Places where the two sides may have changed over unseen: a joint further out than the trunk missing for HOLE instants or more, and a view exchanged
    or exchanged back in it or right beside it. [[from, to], ...], seconds."""
    if len(times) < 2:
        return []
    lost = np.isnan(J[:, [j for p in pairs[1:] for j in p], 0]).any(1)
    seen = np.flatnonzero(~np.isnan(J[:, 5:, 0]).all(1))
    out, a = [], None
    for n, x in enumerate([*lost, False]):
        if x and a is None:
            a = n
        elif not x and a is not None:
            step = times[1] - times[0]
            if n - a >= HOLE and len(seen) and seen[0] < a and n <= seen[-1] and any(times[a] - 1.5 * step < t < times[n - 1] + 1.5 * step for t in turns):
                out.append([round(float(times[a]), 2), round(float(times[n - 1]), 2)])
            a = None
    return out
