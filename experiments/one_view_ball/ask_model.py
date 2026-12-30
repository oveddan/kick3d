"""C: a vision-language model asked for the ball's x, y, z, through the Workflow kick3d-ball-xyz-one-view.

    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/ask_model.py            # chooses and draws the sheets, asks nothing
    KICK3D_KEYHELPER=http://127.0.0.1:8797 pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/ask_model.py ask

One stretch a clip, by one rule: of the free flights that three or more views placed, up to 1.5 s long, the one in which the
height changes most (height is what the post is about). A clip without one: the live flight that two views placed at the most
instants. Up to four views of it, those with the most pictures. Every view is asked plainly and with help, each twice.
Answers are kept in results/model_answers.jsonl; what is there is not asked again. results/model_calls.jsonl counts the calls.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock

import cv2
import numpy as np

from sources import CLIPS, ROOT, VIDEO, Stretch, boxes_in_answers, live_stretches, long_stretches, rolling

sys.path.insert(0, str(ROOT / "pipeline/workflows_hosted"))
import hosted  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS, SHEETS = HERE / "results", HERE / "sheets"
WORKFLOW = "../experiments/one_view_ball/kick3d-ball-xyz-one-view"
FRAMES, ACROSS = 6, 2
TILE = (960, 540)
MOST_CALLS = 130
AT_ONCE = 2
MOST_VIEWS = 4
LONGEST = 1.5
KNOWN_POINTS = {"foot of the goal post at y = -3.66": (0, -3.66, 0), "foot of the goal post at y = +3.66": (0, 3.66, 0),
                "top corner of the goal at y = -3.66": (0, -3.66, 2.44), "top corner of the goal at y = +3.66": (0, 3.66, 2.44),
                "goal area corner": (5.5, -9.16, 0), "goal area corner ": (5.5, 9.16, 0), "penalty spot": (11, 0, 0),
                "penalty area corner": (16.5, -20.16, 0), "penalty area corner ": (16.5, 20.16, 0),
                "penalty area line meets goal line": (0, -20.16, 0), "penalty area line meets goal line ": (0, 20.16, 0),
                "corner flag": (0, -34, 0), "corner flag ": (0, 34, 0), "halfway line meets touchline": (52.5, -34, 0),
                "halfway line meets touchline ": (52.5, 34, 0), "centre spot": (52.5, 0, 0)}
LOCK = Lock()


def height_change(stretch: Stretch) -> float:
    heights = [each.reference[2] for each in stretch.sightings]
    return max(heights) - min(heights)


def choose(live: list[Stretch], long: list[Stretch]) -> list[Stretch]:
    chosen = []
    for clip in CLIPS:
        flights: dict = {}
        for each in long:
            if each.clip == clip and each.views >= 3 and not rolling(each) and each.end - each.start <= LONGEST and len(each.sightings) >= FRAMES:
                flights.setdefault((each.source, each.start), []).append(each)
        flights = {key: views for key, views in flights.items() if len(views) >= 3}
        if flights:
            views = max(flights.values(), key=lambda views: np.median([height_change(each) for each in views]))
        else:
            runs: dict = {}
            for each in live:
                if each.clip == clip and sum(sight.reference is not None for sight in each.sightings) >= 3:
                    runs.setdefault(each.source, []).append(each)
            views = max(runs.values(), key=lambda views: sum(len(each.sightings) for each in views)) if runs else []
        chosen += sorted(views, key=lambda each: -len(each.sightings))[:MOST_VIEWS]
    return chosen


def frames_of(stretch: Stretch) -> list:
    known = [each for each in stretch.sightings if each.reference is not None]
    return [known[number] for number in sorted({int(round(at)) for at in np.linspace(0, len(known) - 1, FRAMES)})]


def draw(stretch: Stretch, frames: list) -> bytes:
    film = cv2.VideoCapture(str(ROOT / "video" / VIDEO[stretch.clip]))
    tiles = []
    for number, each in enumerate(frames, 1):
        film.set(cv2.CAP_PROP_POS_FRAMES, each.frame)
        read, picture = film.read()
        if not read:
            raise RuntimeError("no frame %d in %s" % (each.frame, stretch.clip))
        tile = cv2.resize(picture, TILE, interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (52, 34), (0, 0, 0), -1)
        cv2.putText(tile, str(number), (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(tile)
    while len(tiles) % ACROSS:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[start:start + ACROSS]) for start in range(0, len(tiles), ACROSS)])
    return cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def layout(frames: list) -> dict:
    times = ", ".join("frame %d at %.2f s" % (number, each.seconds - frames[0].seconds) for number, each in enumerate(frames, 1))
    return dict(layout="The picture is a sheet of %d frames, %d across, in reading order; each frame has its number in its top left corner. Real time of each: %s."
                % (len(frames), ACROSS, times), y_grows_to="right")


def in_tile(camera, place) -> tuple[int, int] | None:
    pixel = camera.project(np.array([place], float))[0]
    if not (np.isfinite(pixel).all() and 0 <= pixel[0] < 1920 and 0 <= pixel[1] < 1080):
        return None
    return int(round(pixel[0] / 2)), int(round(pixel[1] / 2))


def help_for(frames: list) -> str:
    position = frames[0].camera.position
    parts = ["The camera stands still and turns. It is at x = %.1f, y = %.1f, z = %.1f." % tuple(position),
             "Positions below are pixels inside one frame, which is %d wide and %d high, from its top left corner (right, down)." % TILE]
    for number, each in enumerate(frames, 1):
        points = [(name.strip(), place, in_tile(each.camera, place)) for name, place in KNOWN_POINTS.items()]
        known = "; ".join("%s (x %.2f, y %.2f, z %.2f) at (%d, %d)" % (name, *place, *pixel) for name, place, pixel in points if pixel)
        parts.append("Frame %d: the ball is at (%d, %d). %s" % (number, *np.round(each.pixel / 2).astype(int), known or "No known point is in the picture."))
    return "\n".join(parts)


def main() -> None:
    boxes = boxes_in_answers()
    views = choose(live_stretches(boxes)[0], long_stretches(boxes)[0])
    SHEETS.mkdir(exist_ok=True)
    kept_file, calls_file = RESULTS / "model_answers.jsonl", RESULTS / "model_calls.jsonl"
    kept = {(row["clip"], row["shot"], row["prompt"], row["round"]) for row in map(json.loads, open(kept_file))} if kept_file.exists() else set()
    jobs = []
    for stretch in views:
        frames = frames_of(stretch)
        sheet = draw(stretch, frames)
        (SHEETS / ("%s_%d.jpg" % (stretch.clip.replace(" ", "_"), stretch.shot))).write_bytes(sheet)
        print(stretch.name, "| views", stretch.views, "| heights", [round(float(each.reference[2]), 2) for each in frames])
        jobs += [(stretch, frames, sheet, prompt, number) for prompt in ("plain", "helped") for number in (1, 2)
                 if (stretch.clip, stretch.shot, prompt, number) not in kept]
    made = len(calls_file.read_text().splitlines()) if calls_file.exists() else 0
    print(len(views), "views,", len(jobs), "questions to ask,", made, "calls made so far")
    if "ask" not in sys.argv:
        print(help_for(frames_of(views[0])))
        return
    if made + len(jobs) > MOST_CALLS:
        raise SystemExit("more than %d calls" % MOST_CALLS)

    failed = Event()

    def ask(job) -> None:
        if failed.is_set():             # the workspace's limit is shared with other work: stop, and ask the rest later
            return
        stretch, frames, sheet, prompt, number = job
        inputs = dict(sheet=hosted.image(sheet), frames=layout(frames), help_given=help_for(frames) if prompt == "helped" else "", count=len(frames))
        try:
            rows, seconds = hosted.run(WORKFLOW, inputs, tries=1)
            answer, error = rows[0], None
        except (RuntimeError, OSError) as failure:
            answer, seconds, error = {}, None, str(failure)[:600]
        with LOCK:
            with open(calls_file, "a") as file:
                file.write(json.dumps(dict(clip=stretch.clip, shot=stretch.shot, prompt=prompt, round=number, seconds=seconds, error=error), ensure_ascii=False) + "\n")
            if error:
                failed.set()
                print("FAILED", stretch.clip, stretch.shot, prompt, error[:300])
                return
            with open(kept_file, "a") as file:
                file.write(json.dumps(dict(
                    clip=stretch.clip, source=stretch.source, kind=stretch.kind, shot=stretch.shot, start=round(stretch.start, 2), prompt=prompt, round=number,
                    seconds=round(seconds, 1), understood=answer["understood"], frames=[each.frame for each in frames], places=answer["places"],
                    said=answer["said"][:3000]), ensure_ascii=False) + "\n")
    if "first" in sys.argv:
        jobs = jobs[:1]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        list(pool.map(ask, jobs))


if __name__ == "__main__":
    main()
