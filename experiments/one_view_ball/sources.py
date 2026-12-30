"""Every stored sighting of the ball in one view, with that view's camera, its time and the several-view answer.

A Stretch is what one view saw of one free piece of the ball's way: from a touch or a bounce to the next.
Two kinds of stored result are read, and nothing is written:

- live:  the `ball` event of a run. 12 pictures after the shot, 0.2 to 0.48 s. The case the live step needs.
- long:  the ball over the whole move, from pipeline/whole_move/out (made without a person) and pipeline/passer/out_* (with one).

The several-view answer at a picture's own time is read off between the two nearest instants of the stored track,
never across a touch.
"""
import glob
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
for folder in (ROOT / "pipeline", ROOT / "pipeline/workflows_run"):
    sys.path.insert(0, str(folder))
import blocks_track  # noqa: E402  the project's flight with drag, and its rule for touches
from pitchcam.camera import Camera  # noqa: E402

SCRATCH = ROOT / "pipeline/body_solver/work"       # stored runs, not in git
CLIP_OF_FRAMES = {7519: "Serie A", 6244: "Lamine Yamal", 7754: "nQh0", 5310: "Pulisic", 4743: "Bellingham"}
CLIP_OF_FOLDER = {"seriea": "Serie A", "yamal": "Lamine Yamal", "nq": "nQh0", "modric": "nQh0", "pulisic": "Pulisic",
                  "bellingham": "Bellingham", "debruyne": "De Bruyne", "ronaldo": "Ronaldo", "vinicius": "Vinícius"}
CLIPS = ["Serie A", "Lamine Yamal", "nQh0", "Pulisic", "Bellingham", "De Bruyne", "Ronaldo", "Vinícius"]
VIDEO = {"Serie A": "4ow3pfN9g88/source.mp4", "Lamine Yamal": "7fq5-PfVlCg/source.f299.mp4", "nQh0": "nQh0yHggxbQ/source.mp4",
         "Pulisic": "pulisic-bicycle-kick.mp4", "Bellingham": "yfbTTmvIGG0/source.mp4", "De Bruyne": "RNVDMLhgVbk/source.f137.mp4",
         "Ronaldo": "Nt8198a0acA/source.f616.mp4", "Vinícius": "PfofPAS4M2I/source.mp4"}
# the long tracks that are scored; the others in pipeline/whole_move/out are earlier or later runs over the same footage
LONG_WHOLE_MOVE = {"fixes_seriea": "Serie A", "20261229-102425-88c0dd": "Serie A", "20261229-114835-8b7c64": "Serie A",
                   "20261229-112502-bed508": "Serie A", "fixes_yamal": "Lamine Yamal", "fixes_modric": "nQh0",
                   "fixes_pulisic": "Pulisic", "fixes_bellingham": "Bellingham", "fixes_debruyne": "De Bruyne"}
LONG_PASSER = {"out_yamal": "Lamine Yamal", "out_modric": "nQh0", "out_pulisic_fitted": "Pulisic",
               "out_bellingham_fitted": "Bellingham", "out_ronaldo_fitted": "Ronaldo"}
TOUCH_RULE = dict(window=0.12, change=3.5, friction=0.7, low=0.2)     # the defaults of kick3d-ball-track
NEAR_TOUCH = 0.03           # seconds left out on both sides of a touch
SHORTEST_STRETCH = 0.12     # seconds
FEWEST_PICTURES = 5
LONGEST_HOLE = 0.13         # seconds between two stored instants to read a place off between them
ONE_OF_SEVERAL = 0.5        # metres from the stored track: which of several finds was the ball
ROLLING_BELOW = 0.35        # metres: a ball whose centre stays under this is on the grass


@dataclass
class Sighting:
    frame: int
    seconds: float                      # after the shot
    pixel: np.ndarray
    camera: Camera
    reference: np.ndarray | None        # the several-view answer at this time, metres
    reference_views: int                # views behind it; the fewer of the two instants it is read off between
    box: tuple[float, float] | None     # the stored box, short and long side, pixels
    only_longer: bool = False           # passer/ stored the longer side alone: with blur, longer than the ball is wide


@dataclass
class Stretch:
    clip: str
    source: str
    kind: str
    shot: int
    start: float
    end: float
    sightings: list[Sighting] = field(default_factory=list)
    launch: dict | None = None          # the stored launch, for a live run
    foot: np.ndarray | None = None      # the kicking ankle at the shot, for a live run
    contact: np.ndarray | None = None

    @property
    def name(self) -> str:
        return "%s | %s | shot %d | %.2f to %.2f s" % (self.clip, self.source, self.shot, self.start, self.end)

    @property
    def views(self) -> int:
        """How many views the several-view answer rests on, at most of its instants."""
        counts = [each.reference_views for each in self.sightings if each.reference is not None]
        return int(np.median(counts)) if counts else 0


def camera_of(stored: dict | list) -> Camera:
    if isinstance(stored, dict):
        return Camera(float(stored["focal"]), np.array(stored["rotation"], float), np.array(stored["position"], float),
                      tuple(stored.get("size", (1920, 1080))), float(stored["k1"]))
    return Camera(float(stored[12]), np.array(stored[3:12], float).reshape(3, 3), np.array(stored[:3], float), (1920, 1080), float(stored[13]))


class Track:
    """The stored several-view places of the ball."""

    def __init__(self, seconds, places, views, cuts=()):
        order = np.argsort(seconds)
        self.seconds = np.array(seconds, float)[order]
        self.places = np.array(places, float).reshape(-1, 3)[order]
        self.views = np.array(views, int)[order]
        self.cuts = sorted(cuts)

    def at(self, seconds: float) -> tuple[np.ndarray | None, int]:
        if not len(self.seconds):
            return None, 0
        after = int(np.searchsorted(self.seconds, seconds))
        nearest = int(np.argmin(np.abs(self.seconds - seconds)))
        if abs(self.seconds[nearest] - seconds) < 0.002:
            return self.places[nearest], int(self.views[nearest])
        if after == 0 or after == len(self.seconds):
            return None, 0
        earlier, later = self.seconds[after - 1], self.seconds[after]
        if later - earlier > LONGEST_HOLE or any(earlier + 1e-6 < cut < later - 1e-6 for cut in self.cuts):
            return None, 0
        share = (seconds - earlier) / (later - earlier)
        place = (1 - share) * self.places[after - 1] + share * self.places[after]
        # a ball in the air is above the straight line between two of its places
        if min(self.places[after - 1][2], self.places[after][2]) > ROLLING_BELOW:
            place = place + [0, 0, 9.81 / 2 * (seconds - earlier) * (later - seconds)]
        return place, int(min(self.views[after - 1], self.views[after]))


# ---- the stored boxes: a video frame shows the same ball in every run
def read_events(path: Path) -> list[dict]:
    events = []
    for line in open(path):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        events.append(event["event"] if isinstance(event.get("event"), dict) else event)
    return events


def boxes_in_answers() -> dict[tuple[str, int], list[tuple[np.ndarray, float, float]]]:
    """{(clip, frame): [(middle, short side, long side)]} from the stored answers of the ball finders. The answers do
    not name their frame; a sighting that was made from one has the same middle to the last pixel."""
    kept: dict = {}
    for folder in sorted((ROOT / "pipeline/whole_move/out").glob("**/sightings.json")):
        clip = next((name for key, name in CLIP_OF_FOLDER.items() if key in str(folder.parent)), "Serie A")
        rings = {}
        for answer in folder.parent.glob("answers/kick3d-ball-looks*.json"):
            for row in json.loads(answer.read_text()):
                for find in (row.get("found") or {}).get("finds", []):
                    ring = np.array(find["ring"], float)
                    low, high = ring.min(0), ring.max(0)
                    middle = (low + high) / 2
                    key = (round(middle[0], 2), round(middle[1], 2), round(find["conf"], 3))
                    rings[key] = (middle, float(min(high - low)), float(max(high - low)))
        for row in json.loads(folder.read_text()):
            for find in row["finds"]:
                match = rings.get((round(find["xy"][0], 2), round(find["xy"][1], 2), round(find["conf"], 3)))
                if match:
                    kept.setdefault((clip, row["frame"]), []).append(match)
    return kept


def box_near(boxes: dict, clip: str, frame: int, pixel: np.ndarray) -> tuple[float, float] | None:
    near = [(float(np.linalg.norm(middle - pixel)), short, long) for middle, short, long in boxes.get((clip, frame), [])]
    near = [each for each in near if each[0] < 6]
    return min(near)[1:] if near else None


# ---- the live runs
def live_files() -> list[tuple[str, str, Path]]:
    """(clip, name, events) of each stored run of the present chain, copies of a run once."""
    files = []
    for batch in ("early", "pershot"):
        for path in sorted((SCRATCH / batch).glob("*/*/events.jsonl")):
            folder = path.parent.parent.name
            clip = CLIP_OF_FOLDER.get(folder) or CLIP_OF_FOLDER.get(path.parent.name)
            files.append((clip, "%s/%s/%s" % (batch, folder, path.parent.name), path))
    for path in sorted(glob.glob(str(ROOT / "app/explorer/runs/*/*.jsonl"))):
        if Path(path).name in ("recorded.jsonl", "replay.jsonl", "events.jsonl"):
            files.append((None, "explorer/" + Path(path).parent.name, Path(path)))
    return files


def live_stretches(boxes: dict) -> tuple[list[Stretch], list[dict]]:
    """-> (stretches, one row a run). Several live runs of a clip often hold the same numbers: only the first is kept."""
    stretches, runs, known = [], [], set()
    for clip, name, path in live_files():
        events = read_events(path)
        balls = [event for event in events if event.get("step") == "ball" and not event.get("provisional")]
        if clip is None:
            cuts = [event for event in events if event.get("step") == "cuts" and event.get("frames_read")]
            clip = CLIP_OF_FRAMES.get(cuts[-1].get("frames_read")) if cuts else None
        if not balls or clip is None:
            continue
        ball = balls[-1]
        identity = json.dumps([clip, ball.get("launch"), ball.get("track"), [row.get("flight") for row in ball.get("views", [])]], sort_keys=True)
        if identity in known:
            continue
        known.add(identity)
        motions = [event for event in events if event.get("step") == "body3d_seq" and event.get("views")]
        launch, contact = ball.get("launch"), ball.get("contact")
        points = ball.get("track") or []
        runs.append(dict(clip=clip, run=name, verdict=ball.get("verdict"), views_at_contact=(contact or {}).get("n_views"),
                         speed_ms=(launch or {}).get("speed_ms"), use=(launch or {}).get("use"), why_not=(launch or {}).get("why_not"),
                         instants_by_2=sum(len(point["shots"]) == 2 for point in points),
                         instants_by_3=sum(len(point["shots"]) >= 3 for point in points)))
        if not motions or not launch:
            continue
        rows = {row["shot"]: row for row in motions[-1]["views"] if row.get("cameras")}
        fps = next(event["fps"] for event in events if event.get("step") == "cuts" and event.get("fps"))
        track = Track([point["t"] for point in points], [point["position"] for point in points], [len(point["shots"]) for point in points])
        for view in ball["views"]:
            row = rows.get(view["shot"])
            if row is None or not view.get("flight"):
                continue
            cameras = {frame: (camera, seconds) for frame, camera, seconds in zip(row["frames"], row["cameras"], motions[-1]["times"]) if frame is not None}
            seen = []
            for find in view["flight"]:
                camera, instant = cameras[find["frame"]]
                seconds = instant if row.get("repeated") else (find["frame"] - row["contact"] - row["shift"]) * row["speed"] / fps
                pixel = np.array(find["xy"], float)
                place, count = track.at(seconds)
                if place is None and points:            # beside the first or last instant: carried with the launch
                    nearest = int(np.argmin(np.abs(track.seconds - seconds)))
                    gap = seconds - track.seconds[nearest]
                    if abs(gap) <= 0.021:
                        fall = -9.81 * (track.seconds[nearest] * gap + gap * gap / 2)
                        place, count = track.places[nearest] + np.array(launch["velocity"]) * gap + [0, 0, fall], int(track.views[nearest])
                seen.append(Sighting(find["frame"], float(seconds), pixel, camera_of(camera), place, count, box_near(boxes, clip, find["frame"], pixel)))
            seen.sort(key=lambda each: each.seconds)
            stretches.append(Stretch(clip, name, "live", view["shot"], 0.0, seen[-1].seconds, seen, launch,
                                     np.array(ball["ankle"], float) if ball.get("ankle") else None,
                                     np.array(contact["position"], float) if contact else None))
    return stretches, runs


# ---- the whole move
def pieces(track: Track) -> list[tuple[float, float]]:
    """The free pieces of a track: between touches and bounces, by the project's own rule, and holes of the track."""
    rule = blocks_track.TouchRule(*TOUCH_RULE.values())
    touches, _ = blocks_track.find_touches(track.seconds, track.places, rule)
    track.cuts = sorted({touch["t"] for touch in touches} | {0.0} | set(track.cuts))
    edges = [track.seconds[0] - NEAR_TOUCH, *[cut for cut in track.cuts if track.seconds[0] < cut < track.seconds[-1]], track.seconds[-1] + NEAR_TOUCH]
    return [(start + NEAR_TOUCH, end - NEAR_TOUCH) for start, end in zip(edges, edges[1:]) if end - start - 2 * NEAR_TOUCH >= SHORTEST_STRETCH]


def long_stretches(boxes: dict) -> tuple[list[Stretch], list[dict]]:
    stretches, tracks = [], []
    for folder, clip, looks, track, cameras in [*whole_move_tracks(), *passer_tracks()]:
        free = pieces(track)
        tracks.append(dict(clip=clip, run=folder, instants_by_2=int((track.views == 2).sum()), instants_by_3=int((track.views >= 3).sum()),
                           first=float(track.seconds[0]), last=float(track.seconds[-1]), touches=[round(cut, 3) for cut in track.cuts],
                           pieces=[[round(float(edge), 2) for edge in piece] for piece in free]))
        for start, end in free:
            by_shot: dict[int, list[Sighting]] = {}
            for shot, frame, seconds, finds in looks:
                if not start <= seconds <= end or frame not in cameras[shot]:
                    continue
                place, count = track.at(seconds)
                if place is None:
                    continue
                camera = cameras[shot][frame]
                metres = [(np.linalg.norm(camera.project(place[None])[0] - pixel) * camera.depth(place[None])[0] / camera.focal, number)
                          for number, (pixel, _) in enumerate(finds)]
                if not metres or min(metres)[0] > ONE_OF_SEVERAL:
                    continue
                pixel, longer = finds[min(metres)[1]]
                box = box_near(boxes, clip, frame, pixel)
                only_longer = box is None and longer is not None
                by_shot.setdefault(shot, []).append(Sighting(
                    frame, seconds, pixel, camera, place, count, (longer, longer) if only_longer else box, only_longer))
            for shot, seen in sorted(by_shot.items()):
                seen = sorted({each.frame: each for each in seen}.values(), key=lambda each: each.seconds)
                if len(seen) >= FEWEST_PICTURES and seen[-1].seconds - seen[0].seconds >= SHORTEST_STRETCH - 0.02:
                    stretches.append(Stretch(clip, folder, "long", shot, start, end, seen))
    return stretches, tracks


def cameras_in(path: Path) -> dict[int, dict[int, Camera]]:
    stored = pickle.load(open(path, "rb"))
    return {int(shot): {frame: camera_of(camera) for frame, camera in entry["cams"].items()} for shot, entry in stored.items()}


def whole_move_tracks():
    for folder, clip in LONG_WHOLE_MOVE.items():
        out = ROOT / "pipeline/whole_move/out" / folder
        points = [point for point in json.loads((out / "ball.json").read_text())["ball"] if point["kind"] == "measured"]
        track = Track([point["t"] for point in points], [point["xyz"] for point in points], [len(point["views"]) for point in points],
                      [touch["t"] for touch in json.loads((out / "ball.json").read_text())["touches"]])
        looks = [(row["shot"], row["frame"], row["t"], [(np.array(find["xy"], float), None) for find in row["finds"]])
                 for row in json.loads((out / "sightings.json").read_text())]
        yield "whole_move/" + folder, clip, looks, track, cameras_in(out / "long_cams.pkl")


def passer_tracks():
    for folder, clip in LONG_PASSER.items():
        out = ROOT / "pipeline/passer" / folder
        ball = json.loads((out / "window_ball.json").read_text())
        points = [point for point in ball["points"] if point["kind"] == "measured"]
        track = Track([point["t"] for point in points], [point["xyz"] for point in points], [point["views"] for point in points])
        # points of several clocks: the shift that the flying ball gave each view, in pictures
        fps = {"Ronaldo": 25.0, "nQh0": 50.0, "Pulisic": 60.0}.get(clip, 59.94005994)
        seen = pickle.load(open(out / "window_ball_seen.pkl", "rb"))["seen"]
        shifts = ball["facts"]["clock_shift_pictures"]
        looks = [(shot, look["frame"], step / fps + look["late"] - shifts.get(str(shot), 0.0) / fps, [(find["xy"], find["wide"]) for find in look["found"]])
                 for step, of_step in seen.items() for shot, look in of_step.items()]
        yield "passer/" + folder, clip, looks, track, cameras_in(out / "long_cams.pkl")


def rolling(stretch: Stretch) -> bool:
    heights = [each.reference[2] for each in stretch.sightings if each.reference is not None]
    return bool(heights) and np.percentile(heights, 90) < ROLLING_BELOW


if __name__ == "__main__":
    all_boxes = boxes_in_answers()
    live, live_runs = live_stretches(all_boxes)
    long, long_runs = long_stretches(all_boxes)
    print("boxes", sum(len(each) for each in all_boxes.values()))
    for each in long_runs:
        print(each)
    for each in live + long:
        misses = [np.linalg.norm(sight.camera.project(sight.reference[None])[0] - sight.pixel) for sight in each.sightings if sight.reference is not None]
        print(each.name, "| pictures", len(each.sightings), "with answer", len(misses), "views", each.views, "rolling" if rolling(each) else "air",
              "boxes", sum(sight.box is not None for sight in each.sightings), "px off", np.round(np.median(misses), 1) if misses else None)
