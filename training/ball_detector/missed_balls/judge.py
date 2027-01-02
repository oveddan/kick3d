"""A second, blind judge for this round's ball boxes: Gemini, through a Roboflow Workflow sent with each call.

    export KICK3D_DATA=... KICK3D_KEYHELPER=http://127.0.0.1:8798
    python -B judge.py calibrate   -> how often it is right where the truth is known (judge_calibration.json)
    python -B judge.py run         -> every kept box, and every proposal of the frames that were left out
    python -B judge.py report      -> the tables, and work/judge/*.jpg, sheets of the disagreements. No network

It changes no label. Every raw answer is kept in judge_verdicts.json, so a stopped run goes on where it was.
"""
import base64
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from judge_picture import judge_picture
from places import CODE, FRAMES, HERE, WORK, read, write

sys.path.insert(0, str(CODE / "tools/keyhelper"))
import client  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"
WORKFLOW = HERE / "judge_workflow.json"
VERDICTS = HERE / "judge_verdicts.json"
CALIBRATION = HERE / "judge_calibration.json"
SHEETS = WORK / "judge"
OLDER_FRAMES = SHEETS / "older_frames"
CALL_LOG = SHEETS / "calls.jsonl"
MOST_CALLS, AT_ONCE, ATTEMPTS = 2500, 8, 3
MOST_FAILED = 20  # boxes without an answer in one run: more than this is not chance
NO_ACCESS = (401, 402, 403)
SAVE_EVERY = 20

PROMPT_NAME = "first"
PROMPT = """The picture has two halves showing the same place in one frame of a football (soccer) broadcast.
Left half: the place with its surroundings. Four magenta corner marks, added by us, enclose one small region.
Right half: the same place enlarged further, with that region in the exact middle and no marks.
Gray areas are beyond the edge of the frame.

What is inside the marked region? Look at its shape, its surface and what it touches. The picture may be blurred. A ball in
fast flight can look like a pale or yellow streak or an oval smear. A ball may be partly hidden by a foot, a player or the net.
Boots, socks, gloves, hands, heads, caps, bottles, flags, microphones, camera covers, printed logos and pitch lines can look
like a ball. The region may also hold nothing but grass or crowd.

Answer with one JSON object and nothing else:
{"content": "match_ball" | "other_ball" | "not_a_ball" | "cannot_tell",
 "what": "a short name of the object if it is not_a_ball: boot, glove, cap, flag, logo, line marking, grass or other; else empty",
 "streaked": true | false,
 "box_fits": true | false}

match_ball: a ball that is in play. other_ball: a real ball that is not in play, such as a spare ball beside the pitch, on a cone
or held by a ball boy. cannot_tell: the picture really does not settle it.
streaked: the ball is drawn out by motion blur. box_fits: the marked region covers the whole ball and little else; false if there
is no ball."""

CONTENTS = ("match_ball", "other_ball", "not_a_ball", "cannot_tell")
UNREADABLE = "unreadable"
KEPT, LEFT_OUT, CALIBRATION_GROUP = "kept", "left out", "calibration"
OLDER_SCORING = "older scoring"  # the balls of ../score.py's pictures, asked about by match_round.py
Row = dict[str, Any]


# ---- which boxes
def clip_of(name: str) -> str:
    return name.rsplit("_", 1)[0]


def same_box(one: list[float], other: list[float]) -> bool:
    return all(abs(first - second) < 0.05 for first, second in zip(one, other))


def boxes_to_judge(records: list[Row], proposals: dict[str, list[Row]], shown: dict[str, list[Row]]) -> list[Row]:
    """Every distinct label box once, on its own frame, and every proposal of a frame that was left out.

    Copies of another moment, which were taken out of the labels, are skipped.
    """
    rows = []
    for record in records:
        about = dict(id=record["id"], clip=clip_of(record["id"]), held_out=record["held_out"])
        if record["verdict"] == "ball":
            rows += [dict(about, group=KEPT, box=ball["box"], source=ball["source"]) for ball in record["boxes"]]
        elif record["verdict"] == LEFT_OUT:
            rows += [dict(about, group=LEFT_OUT, box=one["box"], source=one["source"],
                          shown=any(same_box(one["box"], other["box"]) for other in shown[record["id"]]))
                     for one in proposals[record["id"]]]
    return rows


def calibration_boxes() -> list[Row]:
    return [dict(row, clip=clip_of(row["id"]), group=CALIBRATION_GROUP) for row in read(CALIBRATION)]


def key_of(row: Row) -> str:
    """The frame, the box and the wording of the question."""
    return "%s %s %s" % (row["id"], ",".join("%.1f" % value for value in row["box"]), row.get("prompt", PROMPT_NAME))


# ---- the answer
def parse_answer(text: Any) -> Row:
    """{content, what, streaked, box_fits}. Anything that is not the JSON asked for is 'unreadable'."""
    found = re.search(r"\{.*\}", str(text), re.S)
    try:
        answer = json.loads(found.group(0)) if found else {}
    except ValueError:
        answer = {}
    content = answer.get("content")
    if content not in CONTENTS or not all(isinstance(answer.get(name), bool) for name in ("streaked", "box_fits")):
        return dict(content=UNREADABLE, what="", streaked=False, box_fits=False)
    return dict(content=content, what=str(answer.get("what") or "").strip().lower() if content == "not_a_ball" else "",
                streaked=answer["streaked"], box_fits=answer["box_fits"])


def is_ball(row: Row) -> bool:
    return row["content"] in ("match_ball", "other_ball")


# ---- asking
class Stop(SystemExit):
    """The service or the key helper said no: the run ends."""


class CallFailed(Exception):
    """One box got no answer. The run goes on; the box is asked about again next time."""


LOCK = threading.Lock()


def count_call() -> None:
    """Notes a call before it is made. This judge's own log, apart from the round's."""
    with LOCK:
        CALL_LOG.parent.mkdir(parents=True, exist_ok=True)
        used = len(CALL_LOG.read_text().splitlines()) if CALL_LOG.exists() else 0
        if used >= MOST_CALLS:
            raise Stop("STOP: %d calls were allowed for the judge" % MOST_CALLS)
        with CALL_LOG.open("a") as log:
            log.write(json.dumps(dict(at=round(time.time()), what="judge")) + "\n")


def ask(picture: np.ndarray) -> str:
    """The raw words of the model about one picture."""
    encoded = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    image = dict(type="base64", value=base64.b64encode(encoded).decode())
    body = json.dumps(dict(specification=read(WORKFLOW), inputs=dict(image=image, prompt=PROMPT))).encode()
    said, helper_silent = "", False
    for attempt in range(ATTEMPTS):
        count_call()
        try:
            status, headers, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, 180)
        except client.KeyHelperError as error:
            if error.refused:
                raise Stop("STOP: the key helper refused: %s" % error) from error
            status, headers, data = 0, {}, str(error).encode()
        helper_silent = status == 0
        if status == 200:
            try:
                return str(json.loads(data)["outputs"][0]["answer"])
            except (ValueError, KeyError, IndexError, TypeError) as error:
                raise CallFailed("an answer of another form: %s" % data[:400].decode("utf8", "replace")) from error
        said = "HTTP %d %s" % (status, data[:400].decode("utf8", "replace"))
        if any(name.lower() == "x-keyhelper-error" for name in headers) or status in NO_ACCESS:
            raise Stop("STOP: " + said)
        if 400 <= status < 500 and status != 429:
            raise CallFailed(said)
        time.sleep(4 * (attempt + 1))
    if helper_silent:
        raise Stop("STOP: no answer: " + said)
    raise CallFailed(said)


def frame_of(name: str) -> np.ndarray:
    path = FRAMES / (name + ".png")
    picture = cv2.imread(str(path if path.exists() else OLDER_FRAMES / (name + ".png")))
    if picture is None:
        raise FileNotFoundError(name)
    return picture


def save(answered: dict[str, Row]) -> None:
    """One line a box, written beside the file and then moved, so a stopped run never leaves half a file."""
    lines = [json.dumps(row) for _, row in sorted(answered.items())]
    fresh = VERDICTS.with_suffix(".tmp")
    fresh.write_text("[\n" + ",\n".join(lines) + "\n]\n")
    fresh.replace(VERDICTS)


def answers_so_far() -> dict[str, Row]:
    return {key_of(row): row for row in read(VERDICTS)} if VERDICTS.exists() else {}


def judge_all(rows: list[Row]) -> list[Row]:
    """Asks about the boxes without an answer. -> every row that has one now, with its answer."""
    answered = answers_so_far()
    rows = [dict(row, prompt=PROMPT_NAME) for row in rows]
    waiting = [row for row in rows if key_of(row) not in answered]
    print("boxes", len(rows), "to ask", len(waiting), flush=True)

    failed: list[str] = []

    def judge_one(row: Row) -> None:
        try:
            raw = ask(judge_picture(frame_of(row["id"]), row["box"]))
        except CallFailed as error:
            with LOCK:
                failed.append(key_of(row))
                print("failed:", key_of(row), error, flush=True)
                if len(failed) > MOST_FAILED:
                    raise Stop("STOP: %d boxes got no answer" % len(failed)) from error
            return
        with LOCK:
            answered[key_of(row)] = dict(row, raw=raw)
            if len(answered) % SAVE_EVERY == 0:
                save(answered)
                print(len(answered), flush=True)

    pool = ThreadPoolExecutor(AT_ONCE)
    try:
        for _ in pool.map(judge_one, waiting):
            pass
    finally:
        pool.shutdown(cancel_futures=True)
        save(answered)
    print("failed calls", len(failed), flush=True)
    return [with_answer(answered[key_of(row)]) for row in rows if key_of(row) in answered]


def with_answer(row: Row) -> Row:
    return dict(row, **parse_answer(row["raw"]))


# ---- counting
def tally(rows: Iterable[Row]) -> Counter:
    """How often each content was said, how many boxes there are, and how many balls whose box does not fit."""
    count: Counter = Counter()
    for row in rows:
        count["boxes"] += 1
        count[row["content"]] += 1
        count["loose box"] += is_ball(row) and not row["box_fits"]
    return count


def by_clip(rows: list[Row]) -> dict[str, Counter]:
    """{clip: tally}, and a line for all of them."""
    clips = sorted({row["clip"] for row in rows})
    return {**{clip: tally(row for row in rows if row["clip"] == clip) for clip in clips}, "all": tally(rows)}


COLUMNS = ("boxes", "match_ball", "other_ball", "not_a_ball", "cannot_tell", UNREADABLE, "loose box")


def print_table(title: str, rows: list[Row]) -> None:
    print("\n%s\n%-20s" % (title, ""), *("%11s" % column for column in COLUMNS))
    for clip, count in by_clip(rows).items():
        print("%-20s" % clip, *("%11d" % count[column] for column in COLUMNS))


def calibration_result(rows: list[Row]) -> dict[str, tuple[int, int]]:
    """{kind of box: (right, out of)}. Right: a ball called a ball, anything else called not a ball."""
    result: dict[str, tuple[int, int]] = {}
    for row in rows:
        right = is_ball(row) if row["truth"] == "ball" else row["content"] == "not_a_ball"
        before = result.get(row["made"], (0, 0))
        result[row["made"]] = (before[0] + right, before[1] + 1)
    return result


# ---- sheets
TILE_WIDTH, TILES_ACROSS, TILES_DOWN = 480, 4, 8


def sheets(name: str, rows: list[Row]) -> list[Path]:
    """Contact sheets of the pictures the judge saw, numbered, with its answer."""
    tiles = []
    for number, row in enumerate(rows):
        picture = judge_picture(frame_of(row["id"]), row["box"])
        height = round(TILE_WIDTH * picture.shape[0] / picture.shape[1])
        tile = cv2.resize(picture, (TILE_WIDTH, height), interpolation=cv2.INTER_AREA)
        words = "%d %s %s%s" % (number, row["id"], row["what"] or row["content"], " HELD" if row.get("held_out") else "")
        for color, thickness in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(tile, words, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, thickness)
        tiles.append(tile)
    paths = []
    for start in range(0, len(tiles), TILES_ACROSS * TILES_DOWN):
        part = tiles[start:start + TILES_ACROSS * TILES_DOWN]
        part += [np.zeros_like(tiles[0])] * (-len(part) % TILES_ACROSS)
        lines = [np.hstack(part[at:at + TILES_ACROSS]) for at in range(0, len(part), TILES_ACROSS)]
        paths.append(SHEETS / ("%s_%d.jpg" % (name, len(paths))))
        cv2.imwrite(str(paths[-1]), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return paths


# ---- the three commands
def round_boxes() -> list[Row]:
    return boxes_to_judge(read(HERE / "label_record.json"), read(WORK / "proposals.json"), read(WORK / "shown.json"))


def calibrate() -> None:
    rows = judge_all(calibration_boxes())
    for made, (right, many) in calibration_result(rows).items():
        print("%-28s right %d of %d" % (made, right, many))
    print("balls called match_ball", sum(row["content"] == "match_ball" for row in rows if row["truth"] == "ball"))
    for row in rows:
        if is_ball(row) != (row["truth"] == "ball") or row["content"] in ("cannot_tell", UNREADABLE):
            print("  wrong or unsettled:", row["id"], row["box"], "is", row["truth"], "said", row["content"], row["what"])


def report() -> None:
    answered = answers_so_far()
    rows = [with_answer(answered[key]) for key in map(key_of, round_boxes()) if key in answered]
    kept, left_out = ([row for row in rows if row["group"] == group] for group in (KEPT, LEFT_OUT))
    print_table("kept boxes, training frames", [row for row in kept if not row["held_out"]])
    print_table("kept boxes, held-out frames", [row for row in kept if row["held_out"]])
    print_table("kept boxes, all", kept)
    print_table("of these, placed by hand", [row for row in kept if row["source"] == "placed by hand"])
    print_table("proposals of left-out frames", left_out)
    print_table("of these, on the review sheets", [row for row in left_out if row["shown"]])
    groups = {
        "kept_not_a_ball": [row for row in kept if row["content"] == "not_a_ball"],
        "kept_cannot_tell": [row for row in kept if row["content"] in ("cannot_tell", UNREADABLE)],
        "kept_other_ball": [row for row in kept if row["content"] == "other_ball"],
        "kept_loose_box": [row for row in kept if is_ball(row) and not row["box_fits"]],
        "left_out_match_ball": [row for row in left_out if row["content"] == "match_ball"],
        "left_out_other_ball": [row for row in left_out if row["content"] == "other_ball"]}
    print()
    for name, group in groups.items():
        paths = sheets(name, group)
        print("%-20s %4d boxes, %3d frames, %3d held out, %d sheets" % (
            name, len(group), len({row["id"] for row in group}), sum(row["held_out"] for row in group), len(paths)))
    write(SHEETS / "groups.json", groups)


if __name__ == "__main__":
    commands = dict(calibrate=calibrate, run=lambda: judge_all(round_boxes()), report=report)
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()
