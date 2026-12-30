import json
import re

# build.py puts pictures.py before this file. All frames come as one batch of pictures, `numbers` are their frame numbers, in the same order.
TILES = 24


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


def run_contact(self, numbers, boxes_answer, search_answer, last_answer):
    """The contact frame, or None with a reason; and the kicker's box there, 0..1000 [ymin, xmin, ymax, xmax], drawn between the boxes of the six frames."""
    n = len(numbers)
    at = _spread(n, 6)
    seen = [(p, b) for p, b in zip(at, to_tiles(_json(boxes_answer).get("boxes"), len(at))) if b]
    found, sure = _asked(search_answer, _spread(n, TILES))
    if not seen or found is None:
        return {"frame": None, "confidence": sure, "kicker_box": None, "why": "the kicker was not found" if not seen else "no contact seen in the stretch"}
    exact, sure = _asked(last_answer, _last(n, found))
    if exact is None:
        return {"frame": None, "confidence": sure, "kicker_box": None, "why": "no contact seen in the consecutive frames"}
    box = [round(float(np.interp(exact, [p for p, _ in seen], [b[i] for _, b in seen]))) for i in range(4)]
    return {"frame": int(numbers[exact]), "confidence": sure, "kicker_box": box, "why": None}
