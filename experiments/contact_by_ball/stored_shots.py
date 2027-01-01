"""The picked shots of stored live runs: what the model answered, and where to look for the kick."""
import json
from pathlib import Path
from typing import Any, NamedTuple

WIDTH, HEIGHT = 1920, 1080  # pixels; the stored boxes are in thousandths of the picture
SECONDS_BEFORE, SECONDS_AFTER = 1.5, 1.0  # of the rough frame, in the shot's own pictures

Box = list[float]  # left, top, right, bottom in pixels
Event = dict[str, Any]  # one line of a run's recorded.jsonl


class Shot(NamedTuple):
    """One shot that the run picked as showing the kick."""

    number: int  # from 0; the page counts from 1
    first: int  # its first and last frame
    last: int
    rough: int  # the model's contact frame, or the rough tile's where it gave none
    by_model: int | None  # the model's contact frame
    kicker_box: Box | None
    box_frame: int | None  # the frame that box was drawn in

    def window(self, frames_per_second: float) -> tuple[int, int]:
        """The frames looked at."""
        return (max(self.first, self.rough - round(SECONDS_BEFORE * frames_per_second)),
                min(self.last, self.rough + round(SECONDS_AFTER * frames_per_second)))


def read_run(folder: Path) -> tuple[str, float, list[Shot]]:
    """The video's path from the project folder, its frames a second, and the picked shots."""
    events = [json.loads(line) for line in (folder / "recorded.jsonl").read_text().splitlines()]
    of_step = {name: [event for event in events if event["step"] == name]
               for name in ("replay_of", "cuts", "pick", "contact", "rough_contact")}
    cuts = next(event for event in reversed(of_step["cuts"]) if event.get("shots"))
    contacts = {event["shot"]: event for event in of_step["contact"]}
    rough = {event["shot"]: event.get("frame") for event in of_step["rough_contact"]}
    shots = []
    for number in sorted(event["shot"] for event in of_step["pick"] if event["picked"]):
        contact = contacts.get(number, {})
        by_model = contact.get("frame")
        near = by_model if by_model is not None else contact.get("coarse") or rough.get(number)
        if near is not None:
            box, box_frame = box_near(contact, near)
            first, last = cuts["shots"][number][:2]
            shots.append(Shot(number, first, last, near, by_model, box, box_frame))
    return of_step["replay_of"][0]["video"], float(cuts["fps"]), shots


def box_near(contact: Event, frame: int) -> tuple[Box | None, int | None]:
    """The kicker's box in the contact frame, or the nearest of those drawn on the way to it."""
    if contact.get("kicker_box") and contact.get("frame") is not None:
        return in_pixels(contact["kicker_box"]), contact["frame"]
    drawn = [(seen, box) for seen, box in (contact.get("boxes_seen") or {}).get("six_frames", [])
             if box]
    if not drawn:
        return None, None
    seen, box = min(drawn, key=lambda pair: abs(pair[0] - frame))
    return in_pixels(box), seen


def in_pixels(box: list[float]) -> Box:
    """From [top, left, bottom, right] in thousandths."""
    top, left, bottom, right = box
    return [left * WIDTH / 1000, top * HEIGHT / 1000, right * WIDTH / 1000, bottom * HEIGHT / 1000]
