"""Follow the kicker through the frames round contact: his 2D joints in every sampled frame.

From the project root, with the ViTPose service of pipeline/live/vitpose_server.py running:
    pipeline/workflow/.venv/bin/python -B experiments/embeddings/video/follow_kicker.py

The stored run has everybody's joints for the views with a camera. There he is picked out; in the
other kick shots the ViTPose service is asked, frame by frame outwards from contact. Every shot is
followed by itself: no joint comes from the 3D body, which was made from lined-up views.

Writes out/tracks/<shot>.npz (not in git): "frames" and "joints". A shot that has a file is not
followed again.
"""
import base64
import json
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import kicks
from descriptors import JOINT_NUMBER, body_scale, middle_of_pair

TRACKS = kicks.OUT / "tracks"
VITPOSE_URL = "http://127.0.0.1:8782/"

# The run asked for every 3rd frame at 50 and 60 a second. Its extra frames next to contact are not
# used at those rates: a denser middle would give the contact frame away.
STEP_OF_FAST_FILM = 3           # frames
STEP_OF_SLOW_FILM = 1           # frames, at 25 a second, for the stored joints
STEP_ASKED_OF_SLOW_FILM = 2     # frames, at 25 a second, to spare the service
FAST_FILM = 40                  # frames a second; between the rates that occur

SUREST_NEEDED = 0.5             # a joint below this confidence is not known (as in experiments/embeddings/pose)
FARTHEST_MOVE = 1.0             # metres he may move in the picture from one sample to the next
MARGIN = 0.35                   # room round his box in the crop, as a share of its longer side
FEWEST_JOINTS = 8               # of 17, chosen by hand; with fewer he counts as lost
FEWEST_SAMPLES = 6              # chosen by hand; with fewer a shot is left out
BEFORE_CONTACT = -1
AFTER_CONTACT = 1

ColourImage = NDArray[np.uint8]     # shape (height, width, 3), blue-green-red
JointPixels = NDArray[np.float64]   # shape (17, 2): column, row of the video frame; NaN: not known
PixelBox = NDArray[np.float64]      # left, top, right, bottom, in pixels of the video frame
Track = dict[int, JointPixels]      # {frame number: his joints}


def main() -> None:
    """Follow the kicker in every kick shot with a contact frame and store the joints."""
    TRACKS.mkdir(parents=True, exist_ok=True)
    for shot in kicks.kick_shots():
        if shot.run_contact and not track_path(shot).is_file():
            save_track(shot, follow(shot))


def track_path(shot: kicks.Shot) -> Path:
    """Where the joints of a shot are kept."""
    return TRACKS / f"{shot.name}.npz"


def save_track(shot: kicks.Shot, track: Track) -> None:
    """Store the joints of one shot in the order of the frames."""
    frames = sorted(track)
    np.savez(track_path(shot), frames=frames, joints=[track[frame] for frame in frames])


def load_track(shot: kicks.Shot) -> Track:
    """The stored joints of a shot; empty if he was followed for too short a time."""
    if not track_path(shot).is_file():
        return {}
    with np.load(track_path(shot)) as stored:
        track = dict(zip(stored["frames"].tolist(), stored["joints"]))
    return track if len(track) >= FEWEST_SAMPLES else {}


def follow(shot: kicks.Shot) -> Track:
    """His joints from the stored run, or from ViTPose where the run has too few."""
    track = follow_in_stored_run(shot)
    source = "stored"
    if len(track) < FEWEST_SAMPLES:
        track = follow_with_vitpose(shot)
        source = "ViTPose"
    print(f"{shot.name}: {len(track)} samples, {source}", flush=True)
    return track


# ---- from the joints of everybody that the run stored
def follow_in_stored_run(shot: kicks.Shot) -> Track:
    """Pick him out in every sampled frame, outwards from contact."""
    given = kicks.stored_motion(shot.clip)["given"]
    people_at = next((view["people"] for view in given if view["shot"] == shot.number), {})
    step = STEP_OF_FAST_FILM if shot.frames_per_second > FAST_FILM else STEP_OF_SLOW_FILM
    offsets = [int(offset) for offset in people_at if int(offset) % step == 0]
    if 0 not in offsets:
        return {}
    at_contact = nearest_to_box(everybody(people_at["0"]), pixel_box(shot))
    track = {shot.run_contact: at_contact}
    for direction in (BEFORE_CONTACT, AFTER_CONTACT):
        last_seen = at_contact
        for offset in sorted((o for o in offsets if o * direction > 0), key=abs):
            found = nearest_to_pose(everybody(people_at[str(offset)]), last_seen)
            if found is None:
                break
            track[shot.run_contact + offset] = last_seen = found
    return track


def everybody(people: list[dict[str, Any]]) -> list[JointPixels]:
    """The joints of each person the model found whose hips are known."""
    found = [sure_joints(person) for person in people]
    return [joints for joints in found if np.isfinite(middle_of_pair(joints, "hip")).all()]


def sure_joints(person: dict[str, Any]) -> JointPixels:
    """The joints of one answer, with those the model is unsure of made NaN."""
    is_sure = np.array(person["conf"]) >= SUREST_NEEDED
    return np.where(is_sure[:, None], np.array(person["xy"], float), np.nan)


def pixel_box(shot: kicks.Shot) -> PixelBox:
    """The kicker's box at contact in pixels."""
    width, height = kicks.film_shots.film(shot.clip).size
    return np.array(shot.kicker_box) * [width, height, width, height]


def nearest_to_box(people: list[JointPixels], box: PixelBox) -> JointPixels:
    """The person whose own box has its corners nearest to the given box."""
    return min(people, key=lambda joints: np.abs(box_round(joints) - box).sum())


def box_round(joints: JointPixels) -> PixelBox:
    """The box round the known joints."""
    return np.concatenate([np.nanmin(joints, axis=0), np.nanmax(joints, axis=0)])


def nearest_to_pose(people: list[JointPixels], last_seen: JointPixels) -> JointPixels | None:
    """The person whose joints moved least since the last sample; None if all moved too far."""
    if not people:
        return None
    nearest = min(people, key=lambda joints: middle_move(joints, last_seen))
    return nearest if is_near(nearest, last_seen) else None


def middle_move(joints: JointPixels, last_seen: JointPixels) -> float:
    """The middle distance the shared joints moved, pixels; infinite if none is shared."""
    moves = np.linalg.norm(joints - last_seen, axis=1)
    known = moves[np.isfinite(moves)]
    return float(np.median(known)) if len(known) else np.inf


def is_near(joints: JointPixels, last_seen: JointPixels) -> bool:
    """Whether enough of him is seen and he moved less than FARTHEST_MOVE."""
    moved_little = middle_move(joints, last_seen) < FARTHEST_MOVE * body_scale(last_seen)
    return is_seen(joints) and bool(moved_little)


def is_seen(joints: JointPixels) -> bool:
    """Whether enough of his joints are known."""
    return bool(np.isfinite(joints[:, 0]).sum() >= FEWEST_JOINTS)


# ---- with the ViTPose service
def follow_with_vitpose(shot: kicks.Shot) -> Track:
    """Ask for him in every sampled frame, each time in the box of the sample before."""
    pictures = sampled_pictures(shot)
    at_contact = ask_vitpose(pictures[shot.run_contact], pixel_box(shot))
    if not is_seen(at_contact):
        return {}
    track = {shot.run_contact: at_contact}
    for direction in (BEFORE_CONTACT, AFTER_CONTACT):
        last_seen = at_contact
        side = [frame for frame in pictures if (frame - shot.run_contact) * direction > 0]
        for frame in sorted(side, key=lambda frame: abs(frame - shot.run_contact)):
            found = ask_vitpose(pictures[frame], box_round(last_seen))
            if not is_near(found, last_seen):
                break
            track[frame] = last_seen = found
    return track


def sampled_pictures(shot: kicks.Shot) -> dict[int, ColourImage]:
    """The frames to look at, at full size: the same stretch as the run's, every few frames."""
    first, last = kicks.range_round(shot, shot.run_contact, kicks.NARROW_BEFORE,
                                    kicks.NARROW_AFTER)
    is_fast = shot.frames_per_second > FAST_FILM
    step = STEP_OF_FAST_FILM if is_fast else STEP_ASKED_OF_SLOW_FILM
    frames = [frame for frame in range(first, last + 1) if (frame - shot.run_contact) % step == 0]
    return kicks.film_shots.film(shot.clip).grab(frames)


def ask_vitpose(picture: ColourImage, box: PixelBox) -> JointPixels:
    """The joints of the person in this box, in pixels of the picture."""
    margin = MARGIN * max(box[2] - box[0], box[3] - box[1])
    height, width = picture.shape[:2]
    left, top = np.maximum(box[:2] - margin, 0).astype(int)
    right, bottom = np.minimum(box[2:] + margin, [width, height]).astype(int)
    _, encoded = cv2.imencode(".png", picture[top:bottom, left:right])
    item = {"image": base64.b64encode(encoded.tobytes()).decode(),
            "box": (box - [left, top, left, top]).tolist()}
    request = urllib.request.Request(VITPOSE_URL, json.dumps({"items": [item]}).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        answer = json.loads(response.read())["items"][0]
    # The first person is the one it is surest of; a second one is the same crop turned over.
    return sure_joints(answer["people"][0]) + [left, top]


if __name__ == "__main__":
    main()
