class _Named:
    def __init__(self, **k):
        self.__dict__.update(k)


def _module(name, **given):
    """A file of the live chain as a module: its own text (build.py cuts only imports and what reads pictures or asks models)."""
    space = dict(np=np, cv2=cv2, itertools=itertools, __name__=name, **given)
    exec(compile(FILES[name], name + ".py", "exec"), space)      # noqa: S102  (our own files, carried in this definition)
    return _Named(space=space, **{k: v for k, v in space.items() if not k.startswith("__") and k != "space"})


def _live():
    pose = _module("joints")
    body3d = _module("body3d", NAMES=pose.NAMES, TOE_NAMES=pose.TOE_NAMES)
    window = _module("sides", body3d=body3d)
    seq = _module("sequence", body3d=body3d, pose=pose, window=window, NAMES=pose.NAMES)
    seq.space["track"] = _Named(to_json=lambda c: c)
    ball = _module("ball", body3d=body3d)
    return pose, body3d, window, seq, ball


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else _plain(x.tolist()) if isinstance(x, np.ndarray) else x


def _camera(c):
    """position 3, rotation by rows 9, focal, k1 -> the live form"""
    return dict(position=c[:3], rotation=np.reshape(np.array(c[3:12], float), (3, 3)), focal=c[12], k1=c[13])


class _Shot:
    """live/sequence.py's Shot with everything it would have read from pictures given as numbers."""

    def __init__(self, v):
        self.v, self.shot, self.contact = v, v["shot"], v["contact"]
        self.cams = {int(k): _Named(**_camera(c)) for k, c in v["cameras"].items()}
        self.clk = {int(k): n for k, n in v["clock"].items()}
        self.repeated = {int(k) for k in v.get("repeated") or []}
        nan = lambda a: np.array([[np.nan if x is None else x for x in p] for p in a], float)      # noqa: E731
        self.joints = {int(k): (np.array(a, float), np.array(c, float)) for k, (a, c) in (v.get("joints") or {}).items()}
        self.toes = {int(k): (nan(q), np.array(w, float)) for k, (q, w) in (v.get("toes") or {}).items()}
        self.jobs, self.stops = {}, {}

    def settled(self):
        return self.cams, {}

    def clock(self):
        return self.clk, self.repeated


def _look(pose, everybody, box):
    """The second half of live/joints.py's `look`: who of everybody seen could be the kicker, given where he should be; best first."""
    c, tall, people = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]), max(box[2] - box[0], box[3] - box[1]), []
    for p in everybody:
        xy = np.array(p["xy"], float)
        far, size = np.linalg.norm(np.median(xy[5:], 0) - c) / tall, np.linalg.norm(np.ptp(xy[5:], axis=0)) / tall
        if p["score"] < pose.SCORE_OURS or far > 0.6 or not 0.45 < size < 1.9:
            continue
        people.append(dict(xy=xy, conf=np.array(p["conf"], float), score=p["score"], turn=p["turn"], least=pose.SCORE_OURS, rank=p["score"] - 0.8 * far + pose.UPRIGHT_BONUS * (p["turn"] == 0)))
    people.sort(key=lambda p: -p["rank"])
    kept = []
    for p in people:
        if not any(np.abs(p["xy"][5:] - q["xy"][5:]).max() < 0.03 * tall for q in kept):
            kept.append(p)
    return kept[:pose.KEEP]


def _follow(seq, pose, body3d, shots, J0):
    """The kicker from picture to picture, both ways from contact, by the live rule (sequence.follow)."""
    for s in shots:
        q = body3d.View(dict(shot=s.shot, people=[], camera=_camera(s.v["camera"]), score=s.v["score"])).px(J0[~np.isnan(J0[:, 0])])
        box, seen = seq.around(q, np.ones(len(q)), 0.2), {int(k): p for k, p in s.v["people"].items()}

        def asker(k, at):
            found = _look(pose, seen[k], at)
            return {"people": found or [dict(xy=np.zeros((17, 2)) - 1e4, conf=np.zeros(17), score=0.0, turn=0, least=pose.SCORE_OURS)]}       # nobody: a rejected picture
        ks = sorted((k for k in seen if k in s.cams), key=abs)
        got, why = seq.follow({k: k for k in ks}, [k for k in ks if k == 0], box, None, asker)
        for side in (-1, 1):
            first, at = (got[0][0], seq.around(*got[0])) if 0 in got else (None, box)
            more, why = seq.follow({k: k for k in ks}, [k for k in ks if k * side > 0], at, first, asker)
            s.joints.update(more)
            if why:
                s.stops["him %+d" % side] = why
        s.joints.update(got)


def _contact_body(pose, body3d, shots):
    """The one body at contact, from the same joints (live/body3d.py), when none is given."""
    return body3d.solve([dict(shot=s.shot, camera=_camera(s.v["camera"]), score=s.v["score"], people=_look(pose, s.v["people"].get("0") or [], s.v["box"])) for s in shots])


def _make(seq, pose, body3d, window, views, body, fps, sides):
    """live/sequence.py `make` from where the pictures are done with. The same calls in the same order; nothing is fetched further out, the given pictures reach there already."""
    if not body or not body.get("joints"):
        return seq.refuse("no 3D body at contact to start from")
    if len(views) < 2:
        return seq.refuse("only %d view with a camera; at least 2 are needed" % len(views))
    J0 = np.array([[np.nan] * 3 if p is None else p for p in body["joints"]], float)
    where = np.nanmean(J0[5:], 0)
    fit, chosen, dropped = {v["shot"]: v.get("miss_pct") or 99 for v in body["views"]}, [], {}
    for v in sorted(views, key=lambda v: (len(v["cameras"]) < 8, fit.get(v["shot"], 99))):      # of two copies of one camera, never the one with too few pictures given: the live step can fetch more, this cannot
        twin = next((c for c in chosen if np.linalg.norm(np.subtract(c["camera"][:3], v["camera"][:3])) < seq.SAME_PLACE), None)
        if twin:
            dropped[v["shot"]] = "the same camera as shot %s" % twin["shot"]
        else:
            chosen.append(v)
    if len(chosen) < 2:
        return seq.refuse("all views are from one camera", [dict(shot=v["shot"], used=False, why=dropped.get(v["shot"])) for v in views])
    apart_from = [dict(shot=n, used=False, why=w) for n, w in dropped.items()]
    shots = [_Shot(v) for v in sorted(chosen, key=lambda v: v["shot"])]
    back, ahead = -round(seq.BEFORE * fps), round(seq.AFTER * fps)
    if any(s.v.get("people") for s in shots):
        _follow(seq, pose, body3d, shots, J0)

    def tracks(live):
        T = []
        for s in live:
            clk, same = s.clock()
            t = seq.Track(dict(shot=s.shot, score=s.v["score"], joints=s.joints, cameras={k: vars(c) for k, c in s.cams.items()}, clock=clk))
            t.owner, t.same = s, same
            if len(t.k) < 8:
                dropped[s.shot] = "only %d pictures with a camera and joints" % len(t.k)
                continue
            t.steady()
            T.append(t)
        return T

    def places(T):
        return any(np.linalg.norm(a.pos - b.pos) > seq.SAME_PLACE for a, b in itertools.combinations(T, 2))
    T = tracks(shots)
    while True:
        if len(T) < 2 or not places(T):
            return seq.refuse("fewer than 2 directions left", seq.describe(shots, None, dropped, {}) + apart_from)
        at, how = seq.speeds(T, fps, where, None)
        fastest = max(s for s, _ in at)
        if fastest > 1.3:
            at = [(s / fastest, o) for s, o in at]
        times, settled = np.arange(back, ahead + 1) / fps, {}
        if sides == "window":
            settled = window.settle(T, at, times, fps, where, seq.GROUPS, seq.LIMB, seq.camera_at, seq.GAP)
            J, used, have, miss, trust = seq.bodies(T, at, times, fps, where, window.FIRM)
        else:
            J, used, have, miss, trust = seq.bodies(T, at, times, fps, where)
        middle = [float(np.median(m)) if len(m) else 1.0 for m in miss]
        v = int(np.argmax(middle))
        rest = T[:v] + T[v + 1:]
        if middle[v] > seq.WORST_VIEW and len(rest) >= 2 and places(rest):
            dropped[T[v].shot] = "does not fit the other views (%.0f cm off)" % (100 * middle[v])
            T = tracks([t.owner for t in rest])
            continue
        break
    J, k, says = seq.name(T, at, times, fps, J)
    used = used[:, k]
    r = seq.report(T, at, how, times, fps, J, used, have, miss, trust, says, J0, seq.toes(T, at, times, fps, where, J, trust))
    if sides == "window":
        doubt = {g: window.stretches(T, at, times, fps, J, seq.GROUPS[g], g) for g in seq.GROUPS}
        shown = np.array([[[np.nan] * 3 if p is None else p for p in P] for P in r["joints"] or []], float).reshape(-1, 17, 3)
        lost = {g: window.holes(np.array(r["times"][:len(shown)]), shown, seq.GROUPS[g], settled[g]["turns"]) for g in settled}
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
    r["views"] = seq.describe(shots, r.pop("rows"), dropped, dict(zip([t.shot for t in T], trust))) + apart_from
    r["fps"] = fps
    return r


def _ball_views(views, seq_event):
    """As ball.work: one camera twice places nothing."""
    same = {v["shot"] for v in (seq_event or {}).get("views", []) if str(v.get("why")).startswith("the same camera")}
    return [dict(shot=v["shot"], frame=v["contact"], camera=_camera(v["camera"]), score=v["score"]) for v in sorted(views, key=lambda v: v["shot"]) if v["shot"] not in same]


def run_motion(self, views, fps, sides, body):
    """views: one a camera, numbers only: {shot, contact (frame), score, camera, cameras {offset: ...}, clock {offset: new pictures since contact}, box, and either
    joints {offset: [17 x 2, 17]} with toes {offset: [2 x 2, 2]}, or people {offset: everybody the pose model saw}}. Offsets are pictures from the contact frame.
    body: a body3d event, or nothing: then it is worked out from `people` at contact. Also says which places of which pictures to look for the ball in."""
    started = time.time()
    pose, body3d, window, seq, ball = _live()
    if not body:
        body = _contact_body(pose, body3d, [_Shot(v) for v in views])
    r = _plain(_make(seq, pose, body3d, window, views, body, fps, sides))
    r["seconds_in_block"] = round(time.time() - started, 2)
    looks, (name, feet), at = [], ball.feet_of(body, r), _ball_views(views, r)
    if feet and len(at) > 1:
        foot = np.mean(feet, 0)
        for k in ball.looks(at, r if r.get("joints") else None, fps):
            crop = ball.window(k, foot, (1920, 1080))
            if crop:
                looks.append(dict(shot=k["shot"], frame=k["frame"], n=k["n"], t=k["t"], crop=crop))
    return {"motion": r, "body": _plain(body), "ball_looks": _plain(looks), "verdict": r["verdict"]}


def run_ball3d(self, views, motion, body, finds, fps, streaks):
    """finds: [{shot, frame, finds: [{ring, conf, by}]}], outlines in pixels of a 1920x1080 picture. streaks: rounds of [{shot, frame, found}] from `kick3d-ball-streaks`, or nothing."""
    pose, body3d, window, seq, ball = _live()
    name, feet = ball.feet_of(body, motion)
    at = _ball_views(views, motion)
    if not feet or len(at) < 2:
        return {"ball": _plain(ball.refused("no 3D foot to look round" if not feet else "fewer than 2 views with a camera")), "flight": {}, "streak_looks": []}
    foot, motion = np.mean(feet, 0), motion if motion.get("joints") else None
    todo, given = ball.looks(at, motion, fps), {(f["shot"], f["frame"]): f["finds"] for f in finds}
    for k in todo:
        mine = given.get((k["shot"], k["frame"])) or []
        k.update(crop=ball.window(k, foot, (1920, 1080)), scale=(1, 1), part=np.zeros((1, 1)))
        if k["crop"] is None:
            k["part"] = None
        corner = np.array([int(v) for v in (k["crop"] or [0, 0])[:2]])
        who = _Named(side=None, masks=lambda part: [(np.array(f["ring"], float) - corner, f["conf"]) for f in mine])
        (k["found"], k["seen"]), k["by"] = ball.ask(k, who), "the detector and SAM 3" if any(f["by"] == "sam3" for f in mine) else "the detector"
    real, flown = ball.space["flight"], []
    by = [{(s["shot"], s["frame"]): s["found"] for s in one} for one in streaks or []]

    def flight(all_looks, start):
        flown.append(real(all_looks, start))
        return flown[-1]

    def seen(look, others, X0, v):
        return [dict(xy=np.array(f["xy"]), ray=look["view"].ray(np.array(f["xy"])), conf=0.4, short=f["short"], long=f["long"], still=False, streak=True, look=look) for f in by[len(flown) - 1].get((look["shot"], look["frame"]), [])]
    ball.space.update(flight=flight, streaks=seen, range=lambda n: range(min(n, len(by))))       # as many rounds as there are streaks for; ball.py uses `range` only there
    e = _plain(_module("finish", joints=pose).beside_foot(ball.solve(todo, at, name, feet, motion), body, motion))      # with how far the ball is from the toe, where there is one
    X0, v, _ = flown[-1] if flown else (None, None, None)
    return {"ball": e, "flight": {} if v is None else {"start": _plain(X0), "velocity": _plain(v)}, "streak_looks": [] if v is None or len(flown) <= len(by) else _plain(_streak_looks(ball, todo, X0, v))}


def _streak_looks(ball, todo, X0, v):
    """Which part of which picture `run_streaks` needs for this flight: the places it searches, and the same directions in the pictures three before and after."""
    need = {}
    for k in todo:
        if k["n"] < 2:
            continue
        V, X = k["view"], ball.path(X0, v, k["t"])
        V.scale(X)
        p, gate = V.px(X), (0.5 + 5 * k["t"]) * V.ppm + V.ppm           # as in ball.streaks
        box = np.array([*np.maximum(0, p - gate), *np.minimum([1920, 1080], p + gate)])
        if box[2] - box[0] < 20 or box[3] - box[1] < 20:
            continue
        corners = box[[[0, 1], [2, 1], [2, 3], [0, 3]]]
        for o in todo:
            if o is k or o["shot"] == k["shot"] and abs(o["frame"] - k["frame"]) == 3:
                q = o["view"].px(o["view"].pos + 50 * V.ray(corners))
                need.setdefault((o["shot"], o["frame"]), [o]).append(np.array([*(q.min(0) - 6), *(q.max(0) + 6)]))
    out = []
    for (shot, frame), (o, *b) in need.items():
        b = np.array(b)
        crop = np.clip([*b[:, :2].min(0), *b[:, 2:].max(0)], 0, [1920, 1080] * 2).round().astype(int)
        if crop[2] - crop[0] > 20 and crop[3] - crop[1] > 20:
            c = o["view"]
            out.append(dict(shot=shot, frame=frame, n=o["n"], t=o["t"], crop=crop, camera=[*c.pos, *np.ravel(c.R), c.f, c.k1]))
    return out


def run_streaks(self, image, look, flight):
    """Pictures with where they were cut from; the pictures arrive here as JPEG once more."""
    pose, body3d, window, seq, ball = _live()
    X0, v, todo = np.array(flight["start"]), np.array(flight["velocity"]), []
    for im, k in zip(image, look):
        grey, (x0, y0) = np.zeros((1080, 1920), np.uint8), [int(a) for a in k["corner"]]
        part = cv2.cvtColor(im.numpy_image, cv2.COLOR_BGR2GRAY)
        grey[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = part
        todo.append(dict(k, grey=grey, view=ball.camera_view(k["shot"], k["camera"], 1.0)))
    out = []
    for k in todo:
        if k["n"] >= 2:
            near = [o for o in todo if o["shot"] == k["shot"] and abs(o["frame"] - k["frame"]) == 3]
            found = ball.streaks(k, near, X0, v)
            if found:
                out.append(dict(shot=k["shot"], frame=k["frame"], found=[dict(xy=c["xy"], short=c["short"], long=c["long"]) for c in found]))
    return {"streaks": _plain(out)}
