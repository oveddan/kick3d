"""Try to give the refused shots of the stored run a camera from the kicker's body.

    pipeline/workflow/.venv/bin/python -B experiments/camera/camera_from_body/measure_refused.py

The 27 shots are those of experiments/embeddings/failures/out/shots.json whose camera the pitch lines could not
give. There is no truth for them, so a camera is accepted by a rule set on the held-out views, where
there is (`measure_held_out.py`), and then checked for sense. Each is fitted again with the contact
frame moved by one and two pictures. Writes out/refused.json and, with footage, out/refused/*.jpg:
the body, the goal and the ball drawn through each solved camera.

Joints come from the earlier test's cache (pipeline/live/cam_from_body/work/looks). Shots it does not hold
are looked at once, through the ViTPose service on this machine, and kept in out/looks.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import cv2
import numpy as np
from body_camera import BodyCamera, solve_camera_from_body
from measure_circularity import is_used, miss_in_view, with_solved_camera
from numpy.typing import NDArray
from scoring import PITCH_POINTS, body_in_view, draw_solved, timing_of
from stored import (BALL, CLIPS, LOOKS, OUT, PICTURE_SIZE, POINT_COUNT, ROOT, Look, Motion, Pixels,
                    body_without, frame_rate_of, given_views, join_points, rebuild_body,
                    solved_looks)

SHOTS = ROOT / "experiments/embeddings/failures/out/shots.json"
RUN = ROOT / "pipeline/workflows_run/out/run5"
OWN_LOOKS = OUT / "looks"
PICTURES = OUT / "refused"
RESULTS = OUT / "refused.json"
WORKERS = 10
NOBODY = -1                 # no shot is held out: the body comes from all solved views

# The rule. On the held-out views it accepts 28 of 79 fits; 27 look from within 5 degrees of the
# true direction and the worst is 7 off (README, "The rule").
MOST_MISS = 3.0             # % of his height, middle miss of the fit
LEAST_RIVAL = 1.5           # the best other direction must fit this much worse
FEWEST_PICTURES = 8         # a single picture shows the direction much less well

# What a real broadcast camera can be, in metres and pixels.
LOWEST_CAMERA = 0.3
HIGHEST_CAMERA = 60.0
ZOOMS = (400, 20000)        # the longest zoom among the solved cameras is 18650
PITCH_LENGTH = 105.0
PITCH_HALF_WIDTH = 34.0
ADDED_SCORE = 0.5           # the motion step's own score for a camera without one
SHIFTS = (-2, -1, 1, 2)     # pictures by which the contact frame is moved

BONES = [(5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15),
         (12, 14), (14, 16), (15, 17), (16, 18)]
DRAWN_COLOUR = (0, 255, 255)        # the 3D body through the solved camera: yellow
SEEN_COLOUR = (255, 120, 0)         # ViTPose's joints: blue
BALL_COLOUR = (0, 0, 255)           # the 3D ball at contact: red
PITCH_COLOUR = (255, 0, 255)        # goal posts and corners of the areas: pink

Row = dict[str, Any]


def main() -> None:
    """Try every refused shot and write the rows."""
    refused = [shot for shot in json.loads(SHOTS.read_text()) if shot["camera"] == "refused"]
    PICTURES.mkdir(parents=True, exist_ok=True)
    look_at_missing(refused)
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(try_shot, refused))
    RESULTS.write_text(json.dumps(rows, indent=1))
    for clip in CLIPS:
        own = [row for row in rows if row["clip"] == clip]
        accepted = sum(row.get("accepted", False) for row in own)
        print(clip, len(own), "refused,", accepted, "accepted")


# ---------------------------------------------------------------- the 2D joints

def has_solved_views(clip: str) -> bool:
    """Whether two or more views of the clip have a camera, so that there can be a 3D body."""
    return len(given_views(clip)) >= 2


def look_path(clip: str, shot: int) -> Any:
    """Where the joints of a shot are kept: the earlier test's cache, else this folder's."""
    earlier = LOOKS / f"{clip}_{shot}.pkl"
    return earlier if earlier.exists() else OWN_LOOKS / f"{clip}_{shot}.pkl"


def look_at_missing(refused: list[Row]) -> None:
    """Find the joints in the shots the earlier test did not have, with its own code."""
    missing = [shot for shot in refused if has_solved_views(shot["clip"])
               and not look_path(shot["clip"], shot["shot"]).exists()]
    if not missing:
        return
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "pipeline/live/cam_from_body"))
    import collect
    from finish import stored_video
    OWN_LOOKS.mkdir(parents=True, exist_ok=True)
    for shot in missing:
        clip, number = shot["clip"], shot["shot"]
        lines = (RUN / clip / "events.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in lines]
        cuts = [event for event in events if event["step"] == "cuts"][-1]
        trace = json.loads((RUN / clip / f"trace_{number}.json").read_text())
        video = stored_video(collect.videos()[clip])
        look = collect.look(video, cuts["shots"][number], shot["frames"]["contact"], trace)
        look_path(clip, number).write_bytes(pickle.dumps(look))
        print(clip, number, "looked at", len(look["motion"]), "pictures")


def load_look(clip: str, shot: int) -> Look | None:
    """The stored joints of a shot, in the pictures to which its background was followed."""
    path = look_path(clip, shot)
    if not path.exists():
        return None
    stored = pickle.loads(path.read_bytes())
    if stored.get("failed"):
        return None
    offsets = sorted(offset for offset in stored["motion"]
                     if offset in stored["H"] and offset in stored["clock"])
    if not offsets:
        return None
    pixels = np.full((len(offsets), POINT_COUNT, 2), np.nan)
    sureness = np.zeros((len(offsets), POINT_COUNT))
    for index, offset in enumerate(offsets):
        toes = stored["toe"].get(offset)
        pixels[index], sureness[index] = join_points(stored["motion"][offset], toes)
    return Look(clip, shot, stored["frame"], frame_rate_of(clip), offsets,
                np.array([stored["clock"][offset] for offset in offsets], float), pixels, sureness,
                np.array([stored["H"][offset] for offset in offsets]))


# ---------------------------------------------------------------- one shot

def try_shot(shot: Row) -> Row:
    """What came of one refused shot."""
    clip, number = shot["clip"], shot["shot"]
    row: Row = {"clip": clip, "shot": number, "contact_run5": shot["frames"]["contact"]}
    motion = body_without(clip, NOBODY) if has_solved_views(clip) else None
    if motion is None:
        return {**row, "why_not": ["no 3D body: fewer than two solved views"]}
    look = load_look(clip, number)
    if look is None:
        return {**row, "why_not": ["no joints"]}
    row.update(contact_used=look.contact_frame, pictures=len(look.offsets))
    solved = solve_camera_from_body(motion, look)
    if solved is None:
        return {**row, "why_not": ["too few joints"]}
    why_not = reasons_against(solved, look)
    if look.contact_frame == shot["frames"]["contact"]:     # else the stored picture is another
        draw_check(motion, look, solved)
    row.update(facts(solved, motion), why_not=why_not, accepted=not why_not,
               odd_place=odd_place(solved), turned_by_shift=turned_by_shift(motion, look, solved))
    return {**row, "witnessed": ask_solved_views(look) if not why_not else []}


def facts(solved: BodyCamera, motion: Motion) -> Row:
    """The numbers of a solved camera."""
    return {"fit_miss": solved.miss, "rival": solved.rival, "speed": solved.speed,
            "shift": solved.shift, "naming": solved.naming, "focal": solved.camera.focal,
            "position": solved.camera.position.tolist(), "distance": solved.distance,
            "pixels_tall": 1.8 * solved.camera.pixels_per_metre(motion.middle())}


def reasons_against(solved: BodyCamera, look: Look) -> list[str]:
    """Why the camera's direction is not accepted; empty if it is."""
    checks = {f"only {len(look.offsets)} pictures": len(look.offsets) >= FEWEST_PICTURES,
              f"misses him by {solved.miss:.1f}%": solved.miss <= MOST_MISS,
              "another direction fits nearly as well": solved.rival >= LEAST_RIVAL}
    return [reason for reason, passed in checks.items() if not passed]


def odd_place(solved: BodyCamera) -> list[str]:
    """What no real camera would do. This judges the distance, which the body hardly shows, so it is
    reported and does not refuse the direction."""
    along, across, up = solved.camera.position
    on_pitch = 0 < along < PITCH_LENGTH and abs(across) < PITCH_HALF_WIDTH
    focal = solved.camera.focal
    checks = {f"stands {up:.1f} m high": LOWEST_CAMERA < up < HIGHEST_CAMERA,
              "stands on the pitch": not on_pitch,
              f"zoom of {focal:.0f} pixels": ZOOMS[0] < focal < ZOOMS[1]}
    return [reason for reason, passed in checks.items() if not passed]


def ask_solved_views(look: Look) -> list[Row]:
    """Does this view make the body better? Each solved view is left out in turn: the body of the
    rest, and that body with this view added, are both judged by the one left out."""
    rows = []
    clock = {str(offset): int(count) for offset, count in zip(look.offsets, look.clock)}
    for witness in solved_looks(look.clip):
        without = body_without(look.clip, witness.shot)
        solved = solve_camera_from_body(without, look) if without else None
        if solved is None:
            continue
        others = [view for view in given_views(look.clip) if view["shot"] != witness.shot]
        view = {"score": ADDED_SCORE, "clock": clock, "contact": look.contact_frame}
        added = with_solved_camera(view, look, solved)
        body = rebuild_body([*others, added], look.frame_rate)
        rows.append({"witness": witness.shot, "used": is_used(body),
                     "without": miss_in_view(without, witness),
                     "with": miss_in_view(body, witness)})
    return rows


def direction(solved: BodyCamera, motion: Motion) -> NDArray[np.float64]:
    """The unit direction from him to the camera."""
    towards = solved.camera.position - motion.middle()
    return towards / np.linalg.norm(towards)


def turned_by_shift(motion: Motion, look: Look, solved: BodyCamera) -> dict[str, list[float]]:
    """For each shift of the contact frame: degrees the view turns, and the fit's new miss."""
    turned = {}
    for shift in SHIFTS:
        other = solve_camera_from_body(motion, look, shift=shift)
        cosine = np.clip(direction(solved, motion) @ direction(other, motion), -1, 1)
        turned[str(shift)] = [float(np.degrees(np.arccos(cosine))), other.miss]
    return turned


# ---------------------------------------------------------------- a picture to judge by eye

def draw_check(motion: Motion, look: Look, solved: BodyCamera) -> None:
    """Save the contact picture with the body, ball and pitch points through the solved camera."""
    picture = cv2.imread(str(RUN / look.clip / f"contact_{look.shot}.jpg"))
    if picture is None:
        return
    picture = cv2.resize(picture, PICTURE_SIZE)
    contact = look.only([look.contact_index])
    body = body_in_view(motion, contact, timing_of(solved))
    drawn = draw_solved(solved, contact, body)[0]
    draw_bones(picture, look.pixels[look.contact_index], SEEN_COLOUR)
    draw_bones(picture, drawn, DRAWN_COLOUR)
    mark(picture, drawn[BALL], BALL_COLOUR)
    for point in solved.camera.project(PITCH_POINTS):
        mark(picture, point, PITCH_COLOUR)
    cv2.imwrite(str(PICTURES / f"{look.clip}_{look.shot}.jpg"), picture)


def draw_bones(picture: NDArray[np.uint8], points: Pixels, colour: tuple[int, int, int]) -> None:
    """Draw the limbs whose two ends are known."""
    for start, end in BONES:
        if not np.isnan(points[[start, end]]).any():
            cv2.line(picture, points[start].astype(int).tolist(), points[end].astype(int).tolist(),
                     colour, 3)


def mark(picture: NDArray[np.uint8], point: Pixels, colour: tuple[int, int, int]) -> None:
    """Draw a ring at a point that lies in the picture."""
    if not np.isnan(point).any() and (point >= 0).all() and (point < PICTURE_SIZE).all():
        cv2.circle(picture, point.astype(int).tolist(), 12, colour, 3)


if __name__ == "__main__":
    main()
