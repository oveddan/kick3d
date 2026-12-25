"""The two designs, driven from here one hosted request at a time. Both start from the hosted coarse answer (kick3d-contact, 36 tiles over the shot).
    halving   Dan's idea: a strip of K consecutive frames cropped on the kicker, "before / in tile k / after"; step out until the kick is enclosed, then halve
    sheets    a sheet of N tiles over the stretch in which the coarse answer can be wrong, then a sheet of N consecutive frames"""
import ask
import pictures as P
import shots

K = 9                                     # tiles of a strip; 3 and 5 were tried too (README)
BACK, AHEAD = 2.2, 0.6                    # seconds before and after the coarse answer that are searched: it is mostly late, by up to 1.9 s
N = 24


class Shot:
    def __init__(self, s):
        self.s, self.film, self.log = s, shots.film(s["clip"]), []
        self.a, self.b, self.fps, self.words = s["a"], s["b"], s["fps"], P.about(s["about"])
        self.at, self.box = [], []

    def clip(self, f):
        return int(min(max(round(f), self.a), self.b))

    def find(self, lo, hi, k=6):
        """the kicker's boxes in k frames spread over lo..hi: one picture, one call"""
        at = sorted({self.clip(lo + (hi - lo) * i / (k - 1)) for i in range(k)})
        g = self.film.grab(at, 1280)
        a = ask.ask([P.grid([g[f] for f in at], (960, 540), P.columns(len(at)))], P.BOXES % dict(k=len(at), about=self.words), self.log)[0]
        known = dict(zip(self.at, self.box))
        known.update({f: b for f, b in zip(at, P.to_tiles(a.get("boxes"), len(at))) if b or f not in known})
        self.at, self.box = sorted(known), [known[f] for f in sorted(known)]
        return any(self.box)

    def crops(self, frames):
        g = self.film.grab(frames)
        h, w = g[frames[0]].shape[:2]
        return [P.cut(g[f], x) for f, x in zip(frames, P.windows(self.box, self.at, frames, w, h))]


def halving(s, k=K, trace=None, spread=False):
    x, half, seen = Shot(s), k // 2, {}
    wide = max(1, round(x.fps / 20)) if spread else 1            # frames between two tiles while searching; always 1 for the last look
    if s["coarse"] is None or not x.find(s["coarse"] - BACK * x.fps, s["coarse"] + AHEAD * x.fps):
        return None, 0, x.log

    def strip(mid, gap=1):
        """-1 the kick is later, +1 it is earlier, 0 it is in the strip; and the frame"""
        reach = half * gap
        mid = min(max(int(mid), x.a + reach), x.b - reach)
        if (mid, gap) not in seen:
            a = ask.ask([P.grid(x.crops(list(range(mid - reach, mid + reach + 1, gap))), (640, 360), P.columns(k))], P.STRIP % dict(k=k, about=x.words, kind="consecutive video frames" if gap == 1 else "video frames, %d frames apart," % gap), x.log)[0]
            t = a.get("tile")
            seen[mid, gap] = (0, mid - reach + gap * (int(t) - 1)) if a.get("answer") == "in" and isinstance(t, (int, float)) and 1 <= t <= k else ({"before": -1, "after": 1}.get(a.get("answer"), 0), None)
        if trace is not None:
            trace.append((mid, gap, seen[mid, gap]))
        return seen[mid, gap]

    def close(frame):
        """ask again with the found frame in the middle; the second answer counts"""
        way, again = strip(frame)
        return (again, 0.9 if abs(again - frame) <= 2 else 0.6, x.log) if way == 0 and again is not None else (frame, 0.4, x.log)

    lo, hi, mid, step = None, None, s["coarse"], round(0.4 * x.fps)
    for _ in range(12):
        way, frame = strip(mid, wide)
        if frame is not None:
            return close(frame)
        if way > 0:
            hi = mid
        else:
            lo = mid
        if lo is None or hi is None:
            new = x.clip(mid + (step if hi is None else -step))
            step *= 2
            if new in (x.a, x.b) and mid in (x.a, x.b) or new == mid:
                return None, 0, x.log
            mid = new
        elif hi - lo <= half:
            break
        else:
            mid = (lo + hi) // 2
    if lo is None or hi is None:
        return None, 0, x.log
    # "before" is often said up to 6 frames too long (the ball has barely moved): look once more with the edge at the end of the strip
    way, frame = strip((lo + hi) // 2 - half)
    return close(frame) if frame is not None else ((lo + hi) // 2, 0.3, x.log)


def halving_spread(s, trace=None):
    """the same with the searching strips' tiles 1/20 s apart, so that a strip shows 0.4 s of motion; the last look is at consecutive frames"""
    return halving(s, trace=trace, spread=True)


def sheets(s, n=N, rebox=True, trace=None):
    x = Shot(s)
    if s["coarse"] is None:
        return None, 0, x.log
    lo, hi = x.clip(s["coarse"] - BACK * x.fps), x.clip(s["coarse"] + AHEAD * x.fps)
    if not x.find(lo, hi):
        return None, 0, x.log
    frames = sorted({x.clip(lo + (hi - lo) * i / (n - 1)) for i in range(n)})
    for last in (False, True):
        a = ask.ask([P.grid(x.crops(frames), (480, 270), 4)], P.FINE % dict(k=len(frames), kind="consecutive frames" if last else "evenly spaced frames", about=x.words), x.log)[0]
        t, sure = a.get("contact_tile"), a.get("confidence") or 0
        if trace is not None:
            trace.append((frames[0], frames[-1], t and frames[int(t) - 1], sure))
        if not isinstance(t, (int, float)) or not 1 <= t <= len(frames):
            return None, sure, x.log
        found = frames[int(t) - 1]
        if not last:
            first = min(max(found - round(n * 0.55), x.a), x.b - n + 1)
            frames = list(range(first, first + n))
            if rebox:
                x.find(frames[0], frames[-1], 4)
    return found, sure, x.log
