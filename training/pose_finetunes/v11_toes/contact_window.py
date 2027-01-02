"""The teacher's looks at every frame near contact, and at every instant with solved cameras.

    $PYTHON contact_window.py       # after follow.py; adds to work/followed/<clip>.json

follow.py looks every 1/30 s. Blur and the ball hide the foot round contact, so there every frame is
looked at, and so is every frame for which several cameras can be compared (consensus.py).
"""
from typing import Any

import numpy as np

import cameras
import places
from places import WORK, Clip
from follow import BOX_MARGIN, RUN_WIDTH, Box, Film, add_toes, look_along
from solved_views import body_array

SECONDS_ROUND_CONTACT = 0.25
LONGEST_GAP = 6                 # frames between two looks that a box may be drawn from


def main() -> None:
    """Each clip once."""
    for name in [*places.training_clips(), *places.OLD_CLIPS]:
        path = WORK / "followed" / f"{name}.json"
        followed = places.read(path) if path.is_file() else empty(name)
        if followed.get("window done"):
            continue
        added = complete(name, followed)
        places.write(path, followed | {"window done": True})
        print(name, {shot: count for shot, count in added.items() if count}, flush=True)


def empty(name: str) -> dict[str, Any]:
    """An old clip has no looks yet; its contact is at time 0 of its motion."""
    motion, film = places.solved_motion(name), Film(Clip(places.video_of(name), ""))
    times = np.diff(motion["times"])
    return dict(fps=round(1 / float(np.median(times)), 3), step=2 if np.median(times) < 1 / 40 else 1, size=film.size, shots={})


def complete(name: str, followed: dict[str, Any]) -> dict[str, int]:
    """Add the missing looks in place; {shot: how many}."""
    wanted: dict[str, dict[int, Box]] = {}
    for shot, contact in contact_frames(name).items():
        reach = int(SECONDS_ROUND_CONTACT * followed["fps"]) + followed["step"]
        boxes = {int(frame): look["box"] for frame, look in followed["shots"].get(shot, {}).items()}
        for frame in range(contact - reach, contact + reach + 1):
            box = box_between(boxes, frame)
            if box is not None:
                wanted.setdefault(shot, {})[frame] = box
    for shot, boxes in boxes_of_bodies(name, followed["size"][0] / RUN_WIDTH).items():
        wanted.setdefault(shot, {}).update(boxes)
    film, added = Film(Clip(places.video_of(name), "")), {}
    for shot, boxes in wanted.items():
        stored = followed["shots"].setdefault(shot, {})
        missing = {frame: box for frame, box in boxes.items() if str(frame) not in stored}
        looks = look_along(film, missing)
        add_toes(film, looks)
        stored.update({str(frame): look for frame, look in looks.items()})
        added[shot] = len(looks)
    return added


def contact_frames(name: str) -> dict[str, int]:
    """{shot: contact frame} as the stored run found them; for the old clips from their 3D motion."""
    if name not in places.OLD_CLIPS:
        return {str(event["shot"]): event["frame"] for event in places.events(places.training_clips()[name])
                if event["step"] == "contact" and event.get("frame") is not None}
    motion = places.solved_motion(name)
    at_contact = int(np.argmin(np.abs(motion["times"])))
    return {str(view["shot"]): view["frames"][at_contact] for view in motion["views"]
            if view.get("frames") and view["frames"][at_contact] is not None}


def box_between(boxes: dict[int, Box], frame: int) -> Box | None:
    """The box at a frame, on a line between the looks before and after it."""
    earlier = max((other for other in boxes if other <= frame), default=None)
    later = min((other for other in boxes if other >= frame), default=None)
    if earlier is None or later is None or later - earlier > LONGEST_GAP:
        return None
    share = (frame - earlier) / max(later - earlier, 1)
    return ((1 - share) * np.array(boxes[earlier]) + share * np.array(boxes[later])).tolist()


def boxes_of_bodies(name: str, zoom: float) -> dict[str, dict[int, Box]]:
    """{shot: {frame: box}} of the 3D body wherever a camera is solved, in the video's own pixels."""
    motion = places.solved_motion(name)
    found: dict[str, dict[int, Box]] = {}
    for view in motion["views"] if motion else []:
        for frame, body, camera in zip(view.get("frames") or [], motion["joints"], view.get("cameras") or []):
            if frame is None or camera is None:
                continue
            points = body_array(body)
            seen = cameras.project(np.array(camera), points[np.isfinite(points).all(axis=1)]) * zoom
            low, high = seen.min(axis=0), seen.max(axis=0)
            room = BOX_MARGIN * (high - low).max()
            found.setdefault(str(view["shot"]), {})[frame] = [*(low - room).tolist(), *(high + room).tolist()]
    return found


if __name__ == "__main__":
    main()
