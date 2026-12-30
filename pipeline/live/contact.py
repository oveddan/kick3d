"""The contact frame of one shot. Four methods, chosen by name:

    decision  Gemini Decision 2 says for every frame how likely it is that the ball has been kicked; the frame is where that jumps.
    v2        the project's older method (experiments/contact/contact_frame/method_a.py, version v2): Gemini 4 Argon picks a tile on contact sheets.
    hybrid    coarse search by the decision model, last step (one tile out of 25) by Argon.
    direct    as hybrid, but Argon looks at the whole stretch at once, without the decision model's close reading.

Each returns {"frame": N or None, "confidence": 0..1, "method": name, "why": ...}.
"""
import cv2
import numpy as np

from models import jpeg

FINE_HALF, COARSE_N = 12, 36            # as in experiments/contact/contact_frame/common.py and experiments/contact/contact_frame/method_a.py
STEP, MOST = 10, 40                     # decision model: every 10th frame, at most 40 pictures a call
BACK, AHEAD = 0.75, 0.05                # seconds read closely before and after the coarse answer (it comes late, never early)
BOX_AT = (0.6, 0.35, 0.1)               # seconds before the coarse answer at which the kicker is boxed
LOW = {"reasoning": {"effort": "low"}}    # short thinking: as good on the 10 development shots, and quicker
SURE = 0.85                             # Argon's own confidence below which its tile is not trusted (right answers said 0.9 or more, wrong ones mostly 0.75 to 0.8)
YES, JUMP = 0.5, 0.5                    # the answer counts as yes above YES; a rise smaller than JUMP is not trusted

BOX = """This is one frame of a football (soccer) video, around the moment a player kicks the ball (the main kick of this shot, usually a shot at goal).
Give a box around that player (the kicker, whole body) and the ball.
Reply with strict JSON only: {"box": [ymin, xmin, ymax, xmax] in 0..1000 of this picture, or null if you cannot tell which player}"""
BOXES = """These are %d frames of a football (soccer) video, in time order, within about half a second. Around this moment one player makes the main kick of this shot, usually a shot at goal.%s
Find that player (the kicker: the one who strikes the ball, not a defender or the goalkeeper) and follow the same player through the frames.
For each frame give a box around his whole body, and the ball if it is at his feet.
Reply with strict JSON only: {"boxes": [one entry per frame, in order: [ymin, xmin, ymax, xmax] in 0..1000 of that picture, or null if he is not in it]}"""
SPLIT = "\nThe tiles are spread over several pictures, in order; the numbers run on from one picture to the next."
COARSE = """These are contact sheets of %d frames evenly spaced through one shot of a football (soccer) video, in time order, tiles numbered 1..%d, left to right then top to bottom. In this shot a player makes the kick (the main kick of the shot, usually a shot at goal).
Which tile is nearest the moment the kicker's boot strikes the ball?
Reply with strict JSON only: {"contact_tile": 1..%d, "confidence": number 0..1}""" + SPLIT
FINE = """These are contact sheets of %d consecutive video frames, in time order, tiles numbered 1..%d, left to right then top to bottom, cropped around a player making the kick.
Which tile is the moment the kicker's boot strikes the ball? Look at where the ball is relative to the boot, and at where the ball's direction of travel changes: once the ball is moving away from the boot, contact was earlier.
Reply with strict JSON only: {"contact_tile": 1..%d, or null if the boot never meets the ball in these frames, "confidence": number 0..1}""" + SPLIT
Q_COARSE = "In frame %d, has the shot at goal (the main kick) already been struck (the kicker's foot has already hit the ball)?"
Q_TOUCH = "In frame %d, has the kicker's foot already made contact with the ball (it is touching the ball now, or has already kicked it away)?"
Q_GONE = "In frame %d, has the ball already been struck (it has left, or is leaving, the kicker's foot)?"


def sheets(pictures, per_sheet=9, columns=3, size=(640, 360)):
    """Numbered tiles on a few pictures, as experiments/contact/contact_frame/method_a.py draws them."""
    tiles = []
    for k, p in enumerate(pictures):
        t = cv2.resize(p, (size[0] - 4, size[1] - 4), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (44, 24), (0, 0, 0), -1)
        cv2.putText(t, str(k + 1), (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    out = []
    for i in range(0, len(tiles), per_sheet):
        part = tiles[i:i + per_sheet]
        part += [np.zeros_like(tiles[0])] * (-len(part) % columns)
        out.append(np.vstack([np.hstack(part[j:j + columns]) for j in range(0, len(part), columns)]))
    return out


def crop_window(box, width, height, least, times):
    """16:9 window in pixels around the box, at least `least` px wide and `times` the box."""
    y0, x0, y1, x1 = box[0] / 1000 * height, box[1] / 1000 * width, box[2] / 1000 * height, box[3] / 1000 * width
    w = int(round(min(width, max(least, times * (x1 - x0), times * (y1 - y0) * 16 / 9))))
    h = int(round(w * 9 / 16))
    left = int(round(min(max((x0 + x1) / 2 - w / 2, 0), width - w)))
    top = int(round(min(max((y0 + y1) / 2 - h / 2, 0), height - h)))
    return left, top, w, h


def check_box(d):
    b = d.get("box")
    if b is not None and not (isinstance(b, list) and len(b) == 4 and all(0 <= v <= 1000 for v in b) and b[2] > b[0] and b[3] > b[1]):
        raise ValueError("bad box")
    return b


def check_tile(n, may_be_null):
    def check(d):
        t = d["contact_tile"]
        if not (t is None and may_be_null) and (type(t) is not int or not 1 <= t <= n):
            raise ValueError("bad tile %r" % (t,))
        return t, float(d.get("confidence") or 0)
    return check


def ask_sheets(models, prompt, pictures, tag, may_be_null, per_sheet, size=(640, 360), **extra):
    n = len(pictures)
    return models.ask(prompt % (n, n, n), sheets(pictures, per_sheet, size=size), tag, check_tile(n, may_be_null), **extra)


def coarse_decision(video, models, a, b, tag, trace):
    """The first frame of the evenly spaced ones for which "already kicked" is a yes, or None; and the size of the jump."""
    step = max(STEP, -(-(b - a + 1) // MOST))
    frames = list(range(a + min(step // 2, (b - a) // 2), b + 1, step))
    pictures = video.grab(frames, 448)
    state, ask = ["Frames from one shot of a football (soccer) video, in time order. In this shot a player makes the main kick, usually a shot at goal."], {}
    for f in frames:
        state += ["Frame %d:" % f, jpeg(pictures[f], 75)]
        ask[str(f)] = Q_COARSE % f
    p = {int(k): v for k, v in models.decide(state, ask, tag + "_coarse").items() if v is not None}
    trace["coarse"] = {k: round(v, 3) for k, v in p.items()}
    return jump(p)


def jump(p):
    """(first frame above YES after the best split, size of the jump there). The best split has low answers before it and high ones after."""
    frames = sorted(p)
    if len(frames) < 2:
        return None, 0.0
    v = np.array([p[f] for f in frames])
    # split k: frames[:k] should say no, frames[k:] yes
    cost = [v[:k].sum() + (1 - v[k:]).sum() for k in range(len(v) + 1)]
    k = int(np.argmin(cost))
    if k == len(v):
        return None, 0.0
    before = float(np.mean(v[max(0, k - 5):k])) if k else 0.0
    return frames[k], float(np.mean(v[k:k + 5])) - before


def check_boxes(n):
    def check(d):
        out = [check_box({"box": b}) for b in d["boxes"]]
        if len(out) != n:
            raise ValueError("%d boxes for %d frames" % (len(out), n))
        return out
    return check


def follow(boxes, frames, wanted, w, h, least=400, times=2.0):
    """A crop window for every wanted frame: one size, centre moving along the boxes."""
    seen = [(f, b) for f, b in zip(frames, boxes) if b]
    windows = [crop_window(b, w, h, least, times) for _, b in seen]
    cw = sorted(x[2] for x in windows)[len(windows) // 2]
    ch = int(round(cw * 9 / 16))
    at = [f for f, _ in seen]
    cx = np.interp(wanted, at, [(b[1] + b[3]) / 2000 * w for _, b in seen])
    cy = np.interp(wanted, at, [(b[0] + b[2]) / 2000 * h for _, b in seen])
    return [(int(min(max(x - cw / 2, 0), w - cw)), int(min(max(y - ch / 2, 0), h - ch)), cw, ch) for x, y in zip(cx, cy)]


def find_box(models, picture, tag):
    return models.ask(BOX, [picture], tag + "_box", check_box, max_tokens=3000)


def fine_decision(models, frames, crops, tag, trace):
    state, ask = ["Consecutive frames of a football (soccer) video, in time order, cropped around a player who kicks the ball."], {}
    for f, c in zip(frames, crops):
        state += ["Frame %d:" % f, jpeg(cv2.resize(c, (640, 360), interpolation=cv2.INTER_AREA if c.shape[1] > 640 else cv2.INTER_CUBIC), 80)]
        ask["t%d" % f], ask["g%d" % f] = Q_TOUCH % f, Q_GONE % f
    p = {k: v for k, v in models.decide(state, ask, tag + "_fine").items() if v is not None}
    touch, gone = ({int(k[1:]): v for k, v in p.items() if k[0] == c} for c in "tg")
    trace["touch"], trace["gone"] = ({k: round(v, 3) for k, v in d.items()} for d in (touch, gone))
    (t, jt), (g, jg) = jump(touch), jump(gone)
    if t is None or g is None:
        return None, min(jt, jg)
    return int(np.floor((t + max(t, g - 1)) / 2)), min(jt, jg)      # the foot is on the ball from `t` until the frame before `g`


def find(method, video, models, shot, n, trace=None, about=None):
    trace = {} if trace is None else trace
    a, b, tag = shot[0], shot[1], "s%d" % n
    no = lambda why, c=0.0: {"frame": None, "confidence": round(c, 3), "method": method, "why": why}      # noqa: E731
    if method == "v2":
        frames = [a + int((b - a + 1) * (k + 0.5) / COARSE_N) for k in range(COARSE_N)]
        pictures = video.grab(frames, 640)
        tile, _ = ask_sheets(models, COARSE, [pictures[f] for f in frames], tag + "_coarse", False, 12)
        centre = box_frame = frames[tile - 1]
    else:
        first, size = coarse_decision(video, models, a, b, tag, trace)
        if first is None or size < JUMP:
            return no("the answer never jumps from no to yes across the shot", max(size, 0))
        centre = first
    trace["centre"] = centre
    if method == "v2":
        frames = list(range(max(a, centre - FINE_HALF), min(b, centre + FINE_HALF) + 1))
        full = video.grab(frames)
        h, w = full[centre].shape[:2]
        box = trace["box"] = find_box(models, full[centre], tag)
        windows = [crop_window(box, w, h, 768, 1.6) if box else (0, 0, w, h)] * len(frames)
    else:
        frames = list(range(max(a, centre - round(BACK * video.fps)), min(b, centre + round(AHEAD * video.fps)) + 1))
        full = video.grab(frames)
        h, w = full[centre].shape[:2]
        at = sorted({max(a, centre - round(s * video.fps)) for s in BOX_AT})
        boxes = trace["box"] = models.ask(BOXES % (len(at), '\nA viewer who saw 6 frames of the whole shot described it so (it may be wrong): "%s"' % about if about else ""), [cv2.resize(full[f], (1280, round(1280 * h / w)), interpolation=cv2.INTER_AREA) for f in at],
                                          tag + "_box", check_boxes(len(at)), max_tokens=4000)
        if not any(boxes):
            return no("the kicker could not be found in the picture")
        windows = follow(boxes, at, frames, w, h)
    crops = [full[f][t:t + ch, l:l + cw] for f, (l, t, cw, ch) in zip(frames, windows)]
    if method in ("decision", "hybrid"):
        frame, size = fine_decision(models, frames, crops, tag, trace)
        if method == "decision":
            return no("the jump close to the kick is too weak", max(size, 0)) if frame is None or size < JUMP else \
                {"frame": frame, "confidence": round(size, 3), "method": method, "why": None}
        middle = frame if frame is not None else centre - 6
        keep = [k for k, f in enumerate(frames) if abs(f - middle) <= FINE_HALF]
        frames, crops = [frames[k] for k in keep], [crops[k] for k in keep]
    tile, sure = ask_sheets(models, FINE, crops, tag + "_sheet", True, 9) if method == "v2" else ask_sheets(models, FINE, crops, tag + "_sheet", True, 12, (480, 270), **LOW)
    return no("the model saw no contact in the frames around the kick", sure) if tile is None else \
        no("a frame was named, %d, but without enough confidence" % frames[tile - 1], sure) if sure < SURE and method != "v2" else \
        {"frame": frames[tile - 1], "confidence": round(sure, 3), "method": method, "why": None}
