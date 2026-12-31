import json
import re

# build.py puts pictures.py before this file. All frames come as one batch of pictures, `numbers` are their frame numbers, in the same order.
TILES = 24
LARGE, SMALL = (1280, 720), (320, 180)      # the contact frame, and the four frames round it in one row below
LARGE_PART = LARGE[1] / (LARGE[1] + SMALL[1])      # of the height of that picture


def _json(text):
    try:
        return json.loads(re.search(r"\{.*\}", str(text), re.S).group(0))
    except (AttributeError, ValueError):
        return {}


def _spread(n, k):
    """k places spread over 0..n-1, both ends included"""
    return sorted({round((n - 1) * i / (k - 1)) for i in range(k)})


def _asked(answer, places):
    """the place of the named tile among the frames, or None; and the model's confidence"""
    d = _json(answer)
    t = d.get("contact_tile")
    return (places[int(t) - 1] if isinstance(t, (int, float)) and 1 <= t <= len(places) else None), float(d.get("confidence") or 0)


def _last(n, found):
    first = max(min(found - round(TILES * 0.55), n - TILES), 0)
    return list(range(first, min(first + TILES, n)))


def _sheet(frames, places, boxes_answer, kind, words):
    at = _spread(len(frames), 6)
    boxes = to_tiles(_json(boxes_answer).get("boxes"), len(at))
    h, w = frames[0].numpy_image.shape[:2]
    # a kicker less than 400 of 1920 pixels wide is shown with the same surroundings whatever the size of the pictures sent
    crops = [cut(frames[p].numpy_image, x) for p, x in zip(places, windows(boxes, at, places, w, h, least=400 * w / 1920))]
    return WorkflowImageData.copy_and_replace(origin_image_data=frames[0], numpy_image=grid(crops, (480, 270), 4)), FINE % dict(k=len(places), kind=kind, about=about(words))


def run_boxes(self, frames, words):
    at = _spread(len(frames), 6)
    return {"picture": WorkflowImageData.copy_and_replace(origin_image_data=frames[0], numpy_image=grid([frames[p].numpy_image for p in at], (960, 540), columns(len(at)))),
            "prompt": BOXES % dict(k=len(at), about=about(words))}


def run_search(self, frames, boxes_answer, words):
    picture, prompt = _sheet(frames, _spread(len(frames), TILES), boxes_answer, "evenly spaced frames", words)
    return {"picture": picture, "prompt": prompt}


def run_last(self, frames, boxes_answer, search_answer, words):
    found, _ = _asked(search_answer, _spread(len(frames), TILES))
    picture, prompt = _sheet(frames, _last(len(frames), len(frames) // 2 if found is None else found), boxes_answer, "consecutive frames", words)
    return {"picture": picture, "prompt": prompt}


def _named_place(n, search_answer, last_answer):
    """(the place of the contact frame among the n frames, the model's confidence, why there is none)"""
    found, sure = _asked(search_answer, _spread(n, TILES))
    if found is None:
        return None, sure, "no contact seen in the stretch"
    exact, sure = _asked(last_answer, _last(n, found))
    return exact, sure, "no contact seen in the consecutive frames" if exact is None else None


def _contact_window(count, exact, boxes_answer, frame_width, frame_height):
    """The part of the contact frame in which the kicker is looked for: round the tile in which the contact was seen, twice as wide."""
    at = _spread(count, 6)
    boxes = to_tiles(_json(boxes_answer).get("boxes"), len(at))
    left, top, tile_width, tile_height = windows(boxes, at, [exact], frame_width, frame_height, least=400 * frame_width / 1920)[0]
    width, height = min(2 * tile_width, frame_width), min(2 * tile_height, frame_height)
    left, top = left + tile_width // 2 - width // 2, top + tile_height // 2 - height // 2
    return min(max(left, 0), frame_width - width), min(max(top, 0), frame_height - height), width, height


def _about_kicker(answer):
    """(the first box in what Gemini said of the contact frame, where it says the ball is). It may give its own `box_2d`, or a list."""
    text = str(answer)
    try:
        said = json.loads(text[text.index("["):text.rindex("]") + 1]) if re.match(r"[^{]*\[\s*\{", text) else _json(text)
    except ValueError:
        said = {}
    boxes, ball, to_read = [], None, [said]
    while to_read:
        part = to_read.pop(0)
        if good(part):
            boxes.append(part)
        elif isinstance(part, dict):
            ball = ball or part.get("ball")
            to_read += [part[name] for name in ("box", "box_2d", "boxes") if name in part]
        elif isinstance(part, list):
            to_read += part
    return boxes[0] if boxes else None, ball if ball in ("at the boot", "gone", "not yet", "not seen") else None


def _in_whole_frame(box, window):
    """A box in 0..1000 of the picture that `run_kicker` makes -> in 0..1000 of the whole frame; None if it is not in the large part."""
    if box is None or (box[0] + box[2]) / 2000 > LARGE_PART:
        return None
    left, top, width, height = window
    ymin, xmin, ymax, xmax = box
    down = [round(top + min(y / 1000 / LARGE_PART, 1) * height) for y in (ymin, ymax)]
    across = [round(left + x / 1000 * width) for x in (xmin, xmax)]
    return [down[0], across[0], down[1], across[1]]


def run_kicker(self, frames, boxes_answer, search_answer, last_answer, words):
    """The contact frame round the kick, large, over four small frames from just before and after it, and the question where the kicker and the ball are.
    Nothing if no contact was named: then Gemini is not asked. `window`: what the large picture shows, [left, top, width, height] in 0..1000 of the frame."""
    count = len(frames)
    exact = _named_place(count, search_answer, last_answer)[0]
    if exact is None:
        return {"picture": None, "prompt": None, "window": None}
    frame_height, frame_width = frames[0].numpy_image.shape[:2]
    window = _contact_window(count, exact, boxes_answer, frame_width, frame_height)
    step = max(1, round(count / 35))      # 0.08 s: the frames are 2.8 s

    def show(place, size):
        return cv2.resize(cut(frames[min(max(place, 0), count - 1)].numpy_image, window), size, interpolation=cv2.INTER_CUBIC)
    small = np.hstack([show(exact + away * step, SMALL) for away in (-2, -1, 1, 2)])
    picture = np.vstack([show(exact, LARGE), small])
    return {"picture": WorkflowImageData.copy_and_replace(origin_image_data=frames[0], numpy_image=picture), "prompt": KICKER % dict(about=about(words)),
            "window": [1000 * pixels / size for pixels, size in zip(window, (frame_width, frame_height) * 2)]}


def run_contact(self, numbers, boxes_answer, search_answer, last_answer, kicker_answer, window):
    """The contact frame, or None with a reason; and the kicker's box there, 0..1000 [ymin, xmin, ymax, xmax].
    The box is only ever the one measured on the contact frame: a box of another frame misses a small player, and the camera pans.
    `ball`: where Gemini sees the ball in that frame. If it is "gone", the contact was earlier (workflows_run/run.py then looks again).
    `boxes_seen`: every box Gemini gave, as [frame number, box or None]: of the six frames, and of the contact frame."""
    count = len(numbers)
    six = list(zip(_spread(count, 6), to_tiles(_json(boxes_answer).get("boxes"), 6)))
    exact, sure, why = _named_place(count, search_answer, last_answer)
    measured, ball = (None, None) if exact is None else _about_kicker(kicker_answer)
    box = _in_whole_frame(measured, window)
    boxes_seen = {"six_frames": [[int(numbers[place]), seen] for place, seen in six],
                  "contact_frame": None if exact is None else [int(numbers[exact]), box]}
    if why is None and box is None:
        why = "the kicker was not found on the contact frame"
    return {"frame": None if why else int(numbers[exact]), "confidence": sure, "kicker_box": None if why else box, "why": why, "ball": ball,
            "boxes_seen": boxes_seen}
