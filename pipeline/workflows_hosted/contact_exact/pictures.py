"""The pictures and questions of both designs. Plain numpy and OpenCV, so that the same code can run inside a Workflow block."""
import cv2
import numpy as np

STRIP = """This is a strip of %(k)d %(kind)s of a football (soccer) match, in time order, tiles numbered 1..%(k)d, left to right then top to bottom, cropped around the player who makes the main kick of this shot (usually a shot at goal).%(about)s
Compare the tiles and follow the ball and the kicking boot from tile to tile. In which of these tiles, if any, does the boot first touch the ball for that kick?
"before": in all tiles the kick is still to come (the ball has not been struck yet, even in tile %(k)d; the player may be running up, or have the ball at his feet or on its way to him).
"in": the boot first touches the ball in one of these tiles; give its number.
"after": in tile 1 the ball has already been struck (it has left the boot and is moving away from it, or is gone from the picture, or the player is following through or celebrating).
Reply with strict JSON only: {"seen": "at most 12 words on what the ball does from tile to tile", "answer": "before" or "in" or "after", "tile": number 1..%(k)d or null, "confidence": number 0..1}"""
BOXES = """This picture shows %(k)d frames of one shot of a football (soccer) video, in time order, tiles numbered 1..%(k)d, left to right then top to bottom. In this shot one player makes the main kick, usually a shot at goal.%(about)s
Find that player (the kicker: the one who strikes the ball, not a defender or the goalkeeper) and follow the same player through the tiles.
For each tile give a box around his whole body, and the ball if it is at his feet.
Reply with strict JSON only: {"boxes": [one entry per tile, in order: [ymin, xmin, ymax, xmax] in 0..1000 of this whole picture with all its tiles, or null if he is not in that tile]}"""
# "0..1000 of that tile alone" was tried first: for 4 of 13 shots the answer was in the whole picture's coordinates all the same

FINE = """This is a contact sheet of %(k)d %(kind)s of a football (soccer) video, in time order, tiles numbered 1..%(k)d, left to right then top to bottom, cropped around the player who makes the main kick of this shot (usually a shot at goal).%(about)s
Which tile is the moment that player's boot strikes the ball for that kick? Look at where the ball is relative to the boot, and at where the ball's direction of travel changes: once the ball is moving away from the boot, contact was earlier. Touches while dribbling or controlling the ball are not the kick.
Reply with strict JSON only: {"contact_tile": 1..%(k)d, or null if the boot never meets the ball in these tiles, "confidence": number 0..1}"""

KICKER = """The large picture at the top is one frame of a football (soccer) video, said to be the moment a player's boot strikes the ball for the main kick of this shot, usually a shot at goal.%(about)s The four small pictures under it show the same place just before (the two on the left) and just after (the two on the right).
Find the ball in all five pictures and follow it. First say where it is in the large picture: "at the boot" of the player who strikes it, "gone" if it has left him already, "not yet" if it has not reached him, "not seen" if it cannot be seen in any of them.
Then see who strikes it: not a defender who tackles or blocks him, and not the goalkeeper. Give a box around that player's whole body, arms and legs included, in the large picture.
Reply with strict JSON only: {"ball": "at the boot", "gone", "not yet" or "not seen", "player": "at most 12 words: his shirt, and what he does", "box": [ymin, xmin, ymax, xmax] in 0..1000 of this whole picture, or null if he is not in the large picture}"""


def about(words):
    return '\nA viewer who saw 6 frames of the whole shot described it so (it may be wrong): "%s"' % words if words else ""


def columns(k):
    return {1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3}.get(k, 4 if k <= 16 else 6)


def grid(tiles, size, across):
    """numbered tiles on one picture"""
    out = []
    for k, p in enumerate(tiles):
        t = cv2.resize(p, (size[0] - 4, size[1] - 4), interpolation=cv2.INTER_AREA if p.shape[1] > size[0] else cv2.INTER_CUBIC)
        cv2.rectangle(t, (0, 0), (44, 24), (0, 0, 0), -1)
        cv2.putText(t, str(k + 1), (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        out.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    out += [np.zeros_like(out[0])] * (-len(out) % across)
    return np.vstack([np.hstack(out[j:j + across]) for j in range(0, len(out), across)])


def good(b):
    return isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in b) and b[2] > b[0] and b[3] > b[1]


def to_tiles(boxes, k):
    """boxes in 0..1000 of a grid of k tiles -> the same in 0..1000 of each tile; None where a box does not lie in its own tile"""
    across, out = columns(k), []
    down = -(-k // across)
    for i, b in enumerate((list(boxes or []) + [None] * k)[:k]):
        if good(b):
            top, left = 1000 / down * (i // across), 1000 / across * (i % across)
            y, x = (b[0] + b[2]) / 2 - top, (b[1] + b[3]) / 2 - left
            b = [min(max((v - o) * n, 0), 1000) for v, o, n in zip(b, (top, left) * 2, (down, across) * 2)] if 0 <= y * down <= 1000 and 0 <= x * across <= 1000 else None
        out.append([round(v) for v in b] if good(b) else None)
    return out


def windows(boxes, frames, wanted, w, h, least=400, times=2.0):
    """One 16:9 crop window per wanted frame, all of one size, following the kicker's boxes (0..1000, or None). As live/contact.py `follow`."""
    seen = [(f, b) for f, b in zip(frames, boxes) if good(b)]
    if not seen:
        return [(0, 0, w, h)] * len(wanted)
    size = sorted(min(w, max(least, times * (b[3] - b[1]) / 1000 * w, times * (b[2] - b[0]) / 1000 * h * 16 / 9)) for _, b in seen)
    cw = int(round(size[len(size) // 2]))
    ch = min(h, int(round(cw * 9 / 16)))
    at = [f for f, _ in seen]
    cx = np.interp(wanted, at, [(b[1] + b[3]) / 2000 * w for _, b in seen])
    cy = np.interp(wanted, at, [(b[0] + b[2]) / 2000 * h for _, b in seen])
    return [(int(min(max(x - cw / 2, 0), w - cw)), int(min(max(y - ch / 2, 0), h - ch)), cw, ch) for x, y in zip(cx, cy)]


def cut(picture, window):
    l, t, w, h = window
    return picture[t:t + h, l:l + w]
