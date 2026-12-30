"""Runs pipeline/workflows_run/run.py as its command line does; a story answers for everything outside it.

    run_chain_with_stand_ins.py STORY OUT_FOLDER ASKED_FILE [--threads] [options of run.py]

STORY is the name of a fixture made by chain_stories.py. ASKED_FILE gets one line for each Workflow
asked: its definition and its inputs. This is a program of its own because run.py ends its process
and forbids it to open files of stored runs. No video is read, no worker started, no network used.
"""
import base64
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import fixture_files
import names
from stand_ins import PoolThatWorksAtOnce

# Decoded JSON: the inputs and outputs of a Workflow, whose shape depends on the Workflow.
Json = dict[str, Any]

LONGEST_TEXT = 200                  # characters; a longer text is written as its length and hash
CALLS_BEFORE = 1000                 # what the key helper says it had counted before this run
BIG_PICTURE = 7_000_000             # characters: three of these need two requests of 18 MB
BIG_PICTURES_SHOT = 0               # the shot whose first ring of crops has such pictures
FURTHER_SHOT = 8                    # the shot the motion step asks to look at further out
HTTP_OK, HTTP_BAD_REQUEST, HTTP_UNAVAILABLE = 200, 400, 503


def picture(label: str) -> Json:
    """A picture as the Workflows pass it on; the bytes only name the picture."""
    return {"type": "base64", "value": base64.b64encode(label.encode()).decode()}


def shortened(value: Any) -> Any:
    """The value with every long text replaced by its length and hash."""
    if isinstance(value, dict):
        return {key: shortened(item) for key, item in value.items()}
    if isinstance(value, list):
        return [shortened(item) for item in value]
    if isinstance(value, str) and len(value) > LONGEST_TEXT and " " not in value:
        return "%d characters, sha1 %s" % (len(value), hashlib.sha1(value.encode()).hexdigest())
    return value


class StoryTeller:
    """Gives each Workflow the answer it has in the story. One method per Workflow definition."""

    def __init__(self, story: Json) -> None:
        """story: see chain_stories.py."""
        self.story = story
        self.times_asked: Counter = Counter()
        self.lock = threading.Lock()

    def answer(self, definition: str, inputs: Json) -> list[Json]:
        """The rows of outputs of one call."""
        with self.lock:
            self.times_asked[definition] += 1
        method = getattr(self, definition.removeprefix("kick3d-").replace("-", "_"))
        found = method(inputs)
        return found if isinstance(found, list) else [found]

    # ---- cuts, pick and contact
    def video_to_shots(self, inputs: Json) -> Json:
        """The shots of the stored run."""
        return self.story["cuts"]

    def video_to_pieces(self, inputs: Json) -> Json:
        """Two pieces of video."""
        cuts = self.story["cuts"]
        pieces = [{"start": 0, "video": "piece one"}, {"start": 700, "video": "piece two"}]
        return {"pieces": pieces, "fps": cuts["fps"], "frames": cuts["frames"]}

    def piece_cuts(self, inputs: Json) -> Json:
        """One candidate cut in each piece."""
        return {"candidates": [[inputs["piece"]["start"] + 160, "cut"]]}

    def join_cuts(self, inputs: Json) -> Json:
        """The shots of the stored run."""
        return {"shots": self.story["cuts"]["shots"]}

    def sheet_frames(self, inputs: Json) -> Json:
        """The pictures of one shot's sheets, and which frames they are."""
        shot, (first, last, _) = inputs["n"], inputs["shot"]
        row = {"shot": shot, "frames": [first, (first + last) // 2, last]}
        return {"pictures": [picture("shot %d" % shot)], "row": row}

    def sheets(self, inputs: Json) -> Json:
        """Two sheets, as text."""
        shot = inputs["row"]["shot"]
        return {"shot": shot, "sheet": picture("sheet %d" % shot)["value"],
                "coarse": picture("coarse %d" % shot)["value"]}

    def pick(self, inputs: Json) -> Json:
        """Which shots show the kick."""
        return {"picks": self.story["picks"]}

    def contact(self, inputs: Json) -> Json:
        """The rough contact frame of the shot whose sheet this is."""
        shot = base64.b64decode(inputs["sheet"][0]["value"]).decode().split()[-1]
        return {"frame": self.story["contacts"].get(shot, {}).get("coarse")}

    def contact_frames(self, inputs: Json) -> Json:
        """Two pictures round the rough contact."""
        coarse = inputs["coarse"]
        return {"pictures": [picture("near %d" % coarse)], "numbers": [coarse, coarse + 1]}

    def contact_exact(self, inputs: Json) -> Json:
        """The exact contact frame and the kicker's box."""
        coarse = inputs["numbers"][0]
        stored = next(c for c in self.story["contacts"].values() if c["coarse"] == coarse)
        return {"frame": stored["frame"], "confidence": stored["confidence"],
                "why": stored["why"], "kicker_box": stored["box"]}

    # ---- camera and joints of one view
    def contact_to_camera(self, inputs: Json) -> Json:
        """The camera of one shot; without an accepted one there is no view."""
        shot, found = inputs["n"], self.story["cameras"][str(inputs["n"])]
        view = {"shot": shot, "contact": inputs["frame"], "range": inputs["shot"][:2],
                "camera": found["camera"], "score": found["score"], "box": inputs["kicker_box"]}
        return {"found": found, "view": view if found["accepted"] else None,
                "jpeg": picture("contact %d" % shot)}

    def _joints_of(self, picture_of_contact: Json) -> Json:
        """The stored joints of the shot this contact picture belongs to."""
        shot = base64.b64decode(picture_of_contact["value"]).decode().split()[-1]
        return self.story["joints"][shot]

    def picture(self, inputs: Json) -> Json:
        """The people and the ball in the contact picture."""
        joints = self._joints_of(inputs["image"][0])
        return {"people": joints["people"], "ball": joints["ball"]}

    def contact_toes(self, inputs: Json) -> Json:
        """The same people with the tips of their boots."""
        joints = self.story["joints"][str(inputs["view"]["shot"])]
        with_toes = [dict(person, toes=joints["toes"], toe_conf=joints["toe_conf"])
                     for person in inputs["people"]]
        return {"people": with_toes, "note": joints["note"] or ""}

    def follow_camera(self, inputs: Json) -> Json:
        """Rings of pictures to ask about; the last view of the story is lost further out."""
        if inputs["reach"]:
            return {"failed": "the picture could not be followed", "rings": []}
        return {"failed": "", "rings": [[0, 1, 2], list(range(-45, 0)), []]}

    def kicker_crops(self, inputs: Json) -> Json:
        """One crop for each picture of the ring."""
        shot, ring = inputs["view"]["shot"], inputs["ring"]
        rows = [{"offset": offset, "corner": [offset, shot], "expected": [1, 2, 3, 4],
                 "box": [5, 6, 7, 8], "image": picture("crop %d %d" % (shot, offset))}
                for offset in ring]
        if shot == BIG_PICTURES_SHOT and ring and ring[0] == 0:
            rows = [dict(row, image={"type": "base64", "value": "A" * BIG_PICTURE}) for row in rows]
        return {"rows": rows}

    def motion_joints(self, inputs: Json) -> list[Json]:
        """One person in each crop."""
        return [{"people": [{"score": 0.5, "box": box}]} for box in inputs["kicker_box"]]

    def view_to_numbers(self, inputs: Json) -> Json:
        """One view in numbers; the first view's toes could not be asked for."""
        shot = inputs["view"]["shot"]
        note = "no toe service" if shot == BIG_PICTURES_SHOT else ""
        return {"numbers": self.story["numbers"][str(shot)], "toe_note": note}

    # ---- all views together
    def body(self, inputs: Json) -> Json:
        """The 3D body at contact."""
        rows = [{key: item for key, item in row.items() if key != "frame"}
                for row in self.story["body"]["views"]]
        return {"body": dict(self.story["body"], views=rows)}

    def motion_further(self, inputs: Json) -> Json:
        """The 3D motion; the first time with a view to look at further out."""
        first = self.times_asked["kick3d-motion-further"] == 1
        looks = [{"shot": 0, "frame": number} for number in range(self.story["ball_looks"])]
        return {"motion": self.story["motion"], "body": self.story["body"], "ball_looks": looks,
                "further": {str(FURTHER_SHOT): [-20, 10], "77": [-9, 9]} if first else {}}

    def ball_crops(self, inputs: Json) -> Json:
        """One crop for each picture to look for the ball in."""
        return {"rows": [{"image": picture("ball %d" % look["frame"]), "crop": [0, 0, 9, 9],
                          "rule": "if nothing", "corner": [1, 2], "place": look, "look": look}
                         for look in inputs["looks"]]}

    def ball_looks(self, inputs: Json) -> list[Json]:
        """Nothing found, but the place is handed back."""
        return [{"found": dict(place, finds=[])} for place in inputs["place"]]

    def ball(self, inputs: Json) -> Json:
        """The ball in 3D. It always wants more streaks: the runner has to stop by itself."""
        looks = [{"shot": 0, "frame": 100 + len(inputs["streaks"])}]
        return {"ball": self.story["ball"], "streak_looks": looks, "flight": {"start": [1, 2, 3]}}

    def ball_streaks(self, inputs: Json) -> Json:
        """One streak in each picture."""
        return {"streaks": [dict(look, found=[]) for look in inputs["look"]]}

    def combine(self, inputs: Json) -> Json:
        """The scene of the stored run."""
        return {"scene": self.story["scene"]}


class Outside:
    """What run.py sees of the engine, the key helper and the camera workers."""

    def __init__(self, story: Json, asked_file: Path, troubles: Json) -> None:
        """`troubles`: {definition: [HTTP status of its first call, second call, ...]}"""
        self.teller = StoryTeller(story)
        self.asked = asked_file.open("w")
        self.troubles = {name: list(statuses) for name, statuses in troubles.items()}
        self.definitions = _definitions_by_content()
        self.hosted_calls = 0
        self.lock = threading.Lock()

    def _name_of(self, specification: Json) -> str:
        """The name of the definition file with exactly this content."""
        return self.definitions[_content_key(specification)]

    def _write_asked(self, side: str, definition: str, inputs: Json, **more: Any) -> None:
        """One line of the file with everything that was asked."""
        line = {"side": side, "definition": definition, "inputs": shortened(inputs), **more}
        with self.lock:
            self.asked.write(json.dumps(line) + "\n")
            self.asked.flush()

    def run_locally(self, specification: Json, inputs: Json) -> tuple[list[Json], float, list]:
        """In place of engine.run: (rows, seconds, requests sent)."""
        definition = self._name_of(specification)
        self._write_asked("laptop", definition, inputs)
        return self.teller.answer(definition, json.loads(json.dumps(inputs))), 0.0, []

    def request(self, method: str, url: str, headers: Json, body: bytes, timeout: float
                ) -> tuple[int, Json, bytes]:
        """In place of the key helper's client.request: (HTTP status, headers, answer)."""
        sent = json.loads(body)
        definition = self._name_of(sent.pop("specification"))
        self._write_asked("hosted", definition, sent.pop("inputs"), method=method, url=url,
                          headers=headers, timeout=timeout, other_fields=sent)
        with self.lock:
            self.hosted_calls += 1
            status = (self.troubles.get(definition) or [HTTP_OK]).pop(0)
        if status != HTTP_OK:
            return status, {}, b"made-up trouble"
        rows = self.teller.answer(definition, json.loads(body)["inputs"])
        return status, {}, json.dumps({"outputs": rows}).encode()

    def status(self) -> Json:
        """In place of client.status: how many calls the key helper has counted."""
        return {"services": {"roboflow": {"calls": CALLS_BEFORE + self.hosted_calls}}}


def _all_refused(story: Json) -> Json:
    """The story with a refused body, motion and ball, as pipeline/live/ and the blocks refuse."""
    refused = {name: names.look_up(file, name_there)("made up") for name, file, name_there in
               (("motion", names.SEQUENCE, "refuse"), ("ball", names.BALL, "refused"))}
    return dict(story, **refused, body=names.look_up(names.BODY3D, "refuse")("made up", []))


def _content_key(definition: Json) -> str:
    """A text that is equal for equal definitions."""
    return json.dumps(definition, sort_keys=True)


def _definitions_by_content() -> dict[str, str]:
    """{content: name} of every Workflow definition of the chain."""
    found = {}
    for folder in ("workflows_hosted", "workflows_local", "workflows_run"):
        for file in sorted((names.SOURCE / "pipeline" / folder).rglob("*.json")):
            if "out" in file.relative_to(names.SOURCE).parts:
                continue
            content = json.loads(file.read_text())
            if isinstance(content, dict) and "steps" in content:
                found[_content_key(content)] = file.stem
    return found


def _same(value: Any) -> Any:
    """In place of engine.plain, which turns the engine's answers into plain values."""
    return value


def _nothing() -> None:
    """In place of starting and stopping the camera workers."""


def _put_in_place(outside: Outside, threads: bool) -> None:
    """Replaces the modules run.py imports, before it does."""
    engine, kit = types.ModuleType("engine"), types.ModuleType("kit")
    engine.run, engine.plain = outside.run_locally, _same
    kit.start = kit.stop = kit.paths = _nothing
    sys.modules.update(engine=engine, kit=kit)
    sys.path.insert(0, str(names.SOURCE / "tools/keyhelper"))
    import client       # only now: which copy is found depends on the source tree under test
    client.request, client.status = outside.request, outside.status
    if not threads:
        concurrent.futures.ThreadPoolExecutor = PoolThatWorksAtOnce
    time.sleep = lambda seconds: None


def main() -> None:
    """Sets the stage and hands over to run.py."""
    story_name, out_folder, asked_file, *options = sys.argv[1:]
    threads = "--threads" in options
    story = fixture_files.read("inputs", "chain_" + story_name)
    troubles = json.loads(options.pop(options.index("--troubles") + 1)) \
        if "--troubles" in options else {}
    if "--refused" in options:
        story = _all_refused(story)
    own_options = ("--threads", "--troubles", "--refused")
    options = [option for option in options if option not in own_options]
    _put_in_place(Outside(story, Path(asked_file), troubles), threads)
    video = Path(asked_file).parent / "video.mp4"
    video.write_bytes(b"not a video")
    runner = names.module("pipeline/workflows_run/run.py")
    sys.argv = ["run.py", str(video), "--out", out_folder, *options]
    runner.main()


if __name__ == "__main__":
    main()
