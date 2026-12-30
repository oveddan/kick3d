"""Scenarios for the contact-frame comparisons: experiments/contact/contact_frame/decision_series, contact_decision_sheet and
experiments/contact/evals/contact. The scripts run from a copy of the project with the stored answers of two clips."""
import base64
import contextlib
import hashlib
import io
import json
import time
import types
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from email.message import Message
from typing import Any
from unittest import mock

import cv2
import numpy as np
from numpy.typing import NDArray

import fixture_files
import names
from block_code import Picture, run_function
from copied_tree import CopiedTree, copied_tree, module_with
from scenarios import scenario
from stand_ins import refuse_to_call

ColourImage = NDArray[np.uint8]     # shape (height, width, 3), blue-green-red
# Decoded JSON of requests, answers and definitions, whose shape varies.
Json = dict[str, Any]

SERIES = "experiments/contact/contact_frame/decision_series"
SHEETS = "pipeline/workflows_hosted/contact_decision_sheet"
EVALS = "experiments/contact/evals/contact"
HOSTED = "pipeline/workflows_hosted"
KEY_HELPER = "tools/keyhelper"
FROZEN_DATE = "20261228-120000"
TILE, BORDER = (480, 270), 2        # pixels of one tile of a contact sheet and its white border


# ---- helpers
def _short(text: str | bytes) -> str:
    """A long text or picture as its length and hash."""
    data = text.encode() if isinstance(text, str) else text
    return "%d bytes, sha1 %s" % (len(data), hashlib.sha1(data).hexdigest())


def _pictures_shortened(value: Any) -> Any:
    """Decoded JSON with each long text without spaces (a picture) shortened."""
    if isinstance(value, dict):
        return {key: _pictures_shortened(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_pictures_shortened(item) for item in value]
    is_picture = isinstance(value, str) and len(value) > 200 and " " not in value
    return _short(value) if is_picture else value


def _without_code(definition: Any) -> Any:
    """A Workflow definition without the text of its Python blocks: that text may be tidied, and
    what the blocks do is pinned by running them."""
    if isinstance(definition, dict):
        return {key: "the code" if key == "run_function_code" else _without_code(item)
                for key, item in definition.items()}
    if isinstance(definition, list):
        return [_without_code(item) for item in definition]
    return definition


def _test_picture(frame: int, width: int = 640, height: int = 360) -> ColourImage:
    """A smooth picture that differs from frame to frame."""
    across = np.linspace(0, 6, width) + 0.35 * frame
    down = np.linspace(0, 4, height)[:, None] + 0.2 * frame
    waves = np.sin(across) * np.cos(down)
    return np.stack([127 + 100 * waves, 127 - 90 * waves, 60 + 50 * np.sin(across + down)],
                    2).astype(np.uint8)


def _closed_client() -> types.ModuleType:
    """In place of the key helper's client where nothing may be asked."""
    return module_with("client", request=refuse_to_call)


def _as_jpeg(picture: ColourImage, quality: int = 88) -> bytes:
    """In place of ask.jpg."""
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def _as_input(jpeg: bytes) -> Json:
    """In place of ask.b64."""
    return {"type": "base64", "value": base64.b64encode(jpeg).decode()}


def _stand_in_ask(post: Callable) -> types.ModuleType:
    """In place of contact_exact/ask.py, which sends pictures to a hosted Workflow."""
    return module_with("ask", client=_closed_client(), post=post, jpg=_as_jpeg, b64=_as_input,
                       count={"requests": 1})


# ---- experiments/contact/contact_frame/decision_series
def _put_series(tree: CopiedTree) -> Json:
    """The kicks and the stored answers, where series.py looks for them."""
    stored = fixture_files.read("inputs", "contact_series")
    tree.put(SERIES + "/frames.json", json.dumps(stored["kicks"]))
    for name, answer in stored["answers"].items():
        tree.put("%s/answers/%s" % (SERIES, name), json.dumps(answer))
    tree.put(SERIES + "/answers/calls.log", "one call\nanother call\n")
    return stored


@scenario("contact")
def series_table() -> Json:
    """`series.py table`: the printed tables and both result files."""
    with copied_tree([SERIES, SHEETS, KEY_HELPER], {}) as tree:
        _put_series(tree)
        answer = tree.run(SERIES + "/series.py", "table")
        written = {name: json.loads(tree.read("%s/%s" % (SERIES, name)))
                   for name in ("results.json", "results_wide.json")}
    return dict(answer, written=written)


class RecordingClient:
    """In place of the key helper's client: keeps every request, gives a fixed answer."""

    def __init__(self, status: int, answer: Json) -> None:
        """status and answer: what every request gets."""
        self.status, self.answer = status, json.dumps(answer).encode()
        self.requests: list[Json] = []

    def request(self, method: str, url: str, headers: Json, body: bytes, timeout: float = 0
                ) -> tuple[int, Json, bytes]:
        """In place of client.request."""
        self.requests.append({"method": method, "url": url, "headers": headers,
                              "timeout": timeout, "bytes": _short(body),
                              "body": _pictures_shortened(json.loads(body))})
        return self.status, {}, self.answer


@scenario("contact", "a", "wa")
def series_requests(run: str) -> Json:
    """`series.py ask`: the request for one kick with small and with wide pictures."""
    answer = {"answers": {"contact": {"choice": "3", "probabilities": {"3": 0.9}}}, "usage": {}}
    client = RecordingClient(200, answer)
    stand_in = module_with("client", request=client.request)
    with copied_tree([SERIES, SHEETS, KEY_HELPER], {"client": stand_in}) as tree:
        stored = _put_series(tree)
        kick = "pulisic_0"
        for old in (tree.root / SERIES / "answers").glob("*.json"):
            old.unlink()
        folder = "frames_wide" if run == "wa" else "frames"
        for number in range(1, len(stored["kicks"][kick]["frames"]) + 1):
            tree.put("%s/%s/%s/%d.jpg" % (SERIES, folder, kick, number), b"picture %d" % number)
        printed = tree.run(SERIES + "/series.py", "ask", "gemini", run, kick)
        kept = json.loads(tree.read("%s/answers/gemini_%s_%s.json" % (SERIES, run, kick)))
        log = tree.read(SERIES + "/answers/calls.log")
    kept.pop("seconds")
    return {"requests": client.requests, "lines": len(printed["printed"]), "kept": kept, "log": log}


@scenario("contact")
def tile_found_in_frame() -> list[Any]:
    """crops.py: where a tile of a contact sheet lies in the frame it was cut from."""
    frame = _test_picture(5, 960, 540)
    window = frame[100:100 + 270, 200:200 + 480]
    tile = cv2.resize(window, (476, 266), interpolation=cv2.INTER_AREA)
    shots = _stand_in_shots(fixture_files.read("inputs", "contact_sheets"))
    stand_ins = {"shots": shots, "client": _closed_client()}
    with copied_tree([SERIES, HOSTED], stand_ins) as tree:
        _place_shots(shots, tree)
        match = names.find_in(tree.load(names.CROPS), names.CROPS, "match")
        return [match(tile, frame, width, quick)
                for width, quick in ((480, True), (480, False), (500, False), (4000, True))]


# ---- pipeline/workflows_hosted/contact_decision_sheet
def _stand_in_shots(stored: Json) -> types.ModuleType:
    """In place of contact_exact/shots.py, which reads stored runs and films."""
    clip_names = {"pulisic": "Pulisic", "ronaldo": "Ronaldo"}

    def shots_of(clip: str) -> list[Json]:
        """The picked shots of one clip."""
        return stored["shots"][clip]

    def film(clip: str) -> types.SimpleNamespace:
        """A film of made-up pictures."""
        def grab(frames: list[int], width: int | None = None) -> dict[int, ColourImage]:
            """{frame number: picture}."""
            return {frame: _test_picture(frame) for frame in frames}
        return types.SimpleNamespace(grab=grab)
    return module_with("shots", clips=module_with("clips", NAME=clip_names), WEAK={},
                       shots=shots_of, film=film)


def _place_shots(shots: types.ModuleType, tree: CopiedTree) -> None:
    """Gives the stand-in the two folders the real shots.py names, in the copy."""
    shots.HERE = tree.root / HOSTED / "contact_exact"
    shots.OUT = shots.HERE / "out"


@contextlib.contextmanager
def _sheet_tree(**stand_ins: types.ModuleType) -> Iterator[tuple[CopiedTree, Json]]:
    """The copy with sheet.py, its shots and its stored answers."""
    stored = fixture_files.read("inputs", "contact_sheets")
    modules = {"shots": _stand_in_shots(stored), "client": _closed_client(), **stand_ins}
    with copied_tree([HOSTED, KEY_HELPER], modules) as tree:
        _place_shots(modules["shots"], tree)
        tree.put(SHEETS + "/out/offsets.json", json.dumps(stored["offsets"]))
        for name, answer in stored["answers"].items():
            tree.put("%s/out/%s" % (SHEETS, name), json.dumps(answer))
        yield tree, stored


@scenario("contact")
def sheet_table() -> Json:
    """`sheet.py table`: the printed tables and results.json."""
    with _sheet_tree() as (tree, _):
        answer = tree.run(SHEETS + "/sheet.py", "table")
        return dict(answer, results=json.loads(tree.read(SHEETS + "/results.json")))


@scenario("contact")
def sheet_definitions() -> Json:
    """`sheet.py build`: the four definitions, without the text of their Python blocks."""
    with _sheet_tree() as (tree, _):
        folder = tree.root / SHEETS
        for old in folder.glob("*.json"):
            old.unlink()
        tree.run(SHEETS + "/sheet.py", "build")
        return {file.name: _without_code(json.loads(file.read_text()))
                for file in sorted(folder.glob("*.json"))}


def _sheet_picture(frames: list[int]) -> bytes:
    """A contact sheet of up to 24 tiles, four across, as a JPEG."""
    width, height = TILE
    sheet = np.full((6 * height, 4 * width, 3), 255, np.uint8)
    for number, frame in enumerate(frames):
        top, left = number // 4 * height + BORDER, number % 4 * width + BORDER
        tile = _test_picture(frame, width - 2 * BORDER, height - 2 * BORDER)
        sheet[top:top + tile.shape[0], left:left + tile.shape[1]] = tile
    return cv2.imencode(".jpg", sheet)[1].tobytes()


@scenario("contact")
def sheet_offsets() -> Json:
    """`sheet.py offsets`: where the last sheet starts, on made-up sheets of Pulisic's shots."""
    with _sheet_tree() as (tree, stored):
        sheet = tree.load(names.SHEET)
        spread, last_places = (names.find_in(sheet, names.SHEET, name)
                               for name in ("spread", "last"))
        with mock.patch.dict("sys.modules", tree.stand_ins):
            for shot in [one for rows in stored["shots"].values() for one in rows]:
                numbers = sheet.stretch(shot)
                chosen = spread(len(numbers))
                last = last_places(len(numbers), chosen[13])
                name = "%s/contact_exact/out/exact/%s" % (HOSTED, sheet.key(shot))
                for kind, places in (("search", chosen), ("last", last)):
                    frames = [numbers[place] for place in places]
                    tree.put("%s_%s_sheet.jpg" % (name, kind), _sheet_picture(frames))
        printed = tree.run(SHEETS + "/sheet.py", "offsets")
        return dict(printed, written=json.loads(tree.read(SHEETS + "/out/offsets.json")))


@scenario("contact", "whole", "same")
def sheet_requests(way: str) -> Json:
    """`sheet.py ask`: what is sent for one kick, as frames or as the two stored sheets."""
    asked = []

    def post(specification: Json, inputs: Json, timeout: float) -> tuple[list[Json], float]:
        """In place of ask.post: keeps the request."""
        asked.append({"specification": _without_code(specification), "timeout": timeout,
                      "inputs": _pictures_shortened(inputs)})
        return [{"frame": 271, "search_choice": "3", "last_look_choice": "none of these",
                 "last_sheet": {"value": base64.b64encode(b"a sheet").decode()}}], 1.23
    with _sheet_tree(ask=_stand_in_ask(post)) as (tree, _):
        for old in (tree.root / SHEETS / "out").glob("*"):
            old.unlink()
        for kind in ("search", "last"):
            tree.put("%s/contact_exact/out/exact/pulisic_0_%s_sheet.jpg" % (HOSTED, kind),
                     b"the %s sheet" % kind.encode())
        tree.run(SHEETS + "/sheet.py", "ask", way, "gpt-6-luna", "pulisic:0")
        files = {file.name: file.read_text() for file in (tree.root / SHEETS / "out").glob("*")}
    kept = json.loads(files["%s_gpt-6-luna_pulisic_0.json" % way])
    kept.pop("seconds_with_retries")
    return {"asked": asked, "kept": kept, "files": sorted(files), "log": files["requests.log"]}


# ---- experiments/contact/evals/contact
@contextlib.contextmanager
def _evals_tree(**stand_ins: types.ModuleType) -> Iterator[CopiedTree]:
    """The copy with the first Cases and stand-ins for their pictures."""
    with copied_tree([EVALS, HOSTED, KEY_HELPER], stand_ins) as tree:
        cases = fixture_files.read("inputs", "contact_cases")["cases"]
        tree.put(EVALS + "/cases/cases.json", json.dumps(cases))
        for case in cases:
            for file in case["film"]["files"] + case["strips"]["files"]:
                tree.put("%s/cases/%s" % (EVALS, file), b"picture " + file.encode())
        yield tree


DRY_RUNS = {"contact": ["contact"], "compare": ["compare", "--limit", "2", "--fresh"],
            "check": ["--check"], "list": ["--list-decision-models"]}


def _frozen_date(*arguments: Any) -> str:
    """In place of time.strftime."""
    return FROZEN_DATE


def _without_sizes_of_code(line: str) -> str:
    """A line of the dry run; the byte count goes where a request holds a whole definition."""
    ends = ("/bindings/validate  ", "workflow-evals  ", "/runs  ")
    holds_definition = line.startswith("POST") and any(end in line for end in ends)
    return line.rsplit("  ", 1)[0] if holds_definition else line


@scenario("contact", *DRY_RUNS)
def eval_dry_run(case: str) -> Json:
    """`run_eval.py --dry-run`: every line it prints."""
    clock = mock.patch.object(time, "strftime", _frozen_date)
    with _evals_tree() as tree, clock:
        answer = tree.run(EVALS + "/run_eval.py", *DRY_RUNS[case], "--dry-run")
    return dict(answer, printed=[_without_sizes_of_code(line) for line in answer["printed"]])


class PretendService:
    """In place of Roboflow's eval service behind the key helper."""

    TROUBLE_AT = 2                      # this request is refused once with HTTP 429

    def __init__(self, cases: list[Json]) -> None:
        """cases: the eval cases the service pretends to have."""
        self.cases, self.requests, self.made = cases, [], 0
        self.names_of_cases: dict[str, str] = {}

    def open(self, request: urllib.request.Request, timeout: float = 0) -> io.BytesIO:
        """In place of the opener's `open`."""
        body = json.loads(request.data) if request.data else None
        headers = {key: value for key, value in request.header_items() if key != "Idempotency-key"}
        self.requests.append({"method": request.get_method(), "url": request.full_url,
                              "headers": headers, "body": _without_code(body)})
        if len(self.requests) == self.TROUBLE_AT:
            wait = Message()
            wait["Retry-After"] = "1"
            raise urllib.error.HTTPError(request.full_url, 429, "busy", wait, io.BytesIO(b"busy"))
        return io.BytesIO(json.dumps(self._answer(request.full_url, body)).encode())

    def _answer(self, url: str, body: Json | None) -> Json:
        """A new thing for each POST, results for the run, and nothing there before."""
        path = url.split("?")[0]
        if path.endswith("/executions"):
            workflows = [one["subject"]["subjectKey"] for one in self._executions_started()]
            return {"items": [{"id": "E%d" % n, "workflow": w} for n, w in enumerate(workflows)]}
        if "/executions/" in path and path.endswith("/cases"):
            return {"items": [self._result(number, identity) for number, identity
                              in enumerate(self.names_of_cases)]}
        if body is None:
            return {"items": [], "state": "completed"}
        self.made += 1
        identity = "ID%d" % self.made
        if path.endswith("/cases"):
            self.names_of_cases[identity] = body["name"]
        return {"id": identity, "uploadId": "U%d" % self.made, "artifactId": "A%d" % self.made,
                "uploadUrl": "https://storage.googleapis.com/made-up", "valid": True}

    def _executions_started(self) -> list[Json]:
        """What the request that started the run asked for."""
        started = [one for one in self.requests if one["url"].endswith("/runs")]
        return started[-1]["body"]["executions"]

    @staticmethod
    def _result(number: int, identity: str) -> Json:
        """One case's row: right, off by five, or without an answer."""
        differences = (1, -5, None)
        return {"caseId": identity, "latencyMs": 21_440 + number,
                "checks": [{"signedDelta": differences[number % 3]}]}


@scenario("contact", "contact", "compare")
def eval_whole_run(which: str) -> Json:
    """`run_eval.py` against a pretend service: every request body, the table, the results."""
    client = module_with("client", available=lambda service: True)
    cases = fixture_files.read("inputs", "contact_cases")["cases"]
    service, uploaded = PretendService(cases), []

    def upload(request: urllib.request.Request, timeout: float = 0) -> io.BytesIO:
        """In place of urllib.request.urlopen, used for the pictures only."""
        uploaded.append([request.get_method(), request.full_url, request.data.decode()])
        return io.BytesIO()
    with _evals_tree(client=client) as tree, \
            mock.patch.dict("os.environ", {"KICK3D_KEYHELPER": "http://pretend"}), \
            mock.patch.object(urllib.request, "build_opener", lambda *handlers: service), \
            mock.patch.object(urllib.request, "urlopen", upload), \
            mock.patch.object(time, "sleep"), \
            mock.patch.object(time, "strftime", _frozen_date):
        printed = tree.run(EVALS + "/run_eval.py", which, "--limit", "3")
        out = tree.root / EVALS / "out" / which / FROZEN_DATE
        files = sorted(file.name for file in out.glob("*"))
        results = json.loads((out / "results.json").read_text())
        table = (out / "table.md").read_text()
    return dict(printed, requests=service.requests, uploaded=uploaded, files=files,
                results=results, table=table.splitlines())


@scenario("contact")
def eval_details() -> Json:
    """The checks, the list of models, and how answers are searched."""
    blocks = [{"manifest_type_identifier": "rf/decision_model@v1", "block_schema": {
                   "name": "Decision", "properties": {
                       "model_version": {"anyOf": [{"enum": ["a", "b"]}, {"const": "c"}]},
                       "question_type": {"type": "string"}}}},
              {"manifest_type_identifier": "rf/other@v1"}]
    with _evals_tree() as tree:
        run_eval, printed = tree.load(names.RUN_EVAL), io.StringIO()
        ident, named = (names.find_in(run_eval, names.RUN_EVAL, name)
                        for name in ("ident", "named"))
        with contextlib.redirect_stdout(printed):
            run_eval.show_models(blocks)
        nested = {"rows": [{"x": None}, {"x": 7}]}
        return {"spec": [run_eval.spec(name) for name in ("contact", "compare")],
                "models": printed.getvalue(), "find": run_eval.find(nested, "x"),
                "ident": ident({"spec": {"id": 5}}, "eval", "spec"),
                "named": [named([{"name": "n", "id": 1}], name) for name in ("n", "m")]}


@scenario("contact")
def eval_definitions() -> Json:
    """`experiments/contact/evals/contact/build.py`: its three definitions, without the text of their blocks."""
    with _evals_tree() as tree:
        folder = tree.root / EVALS
        for old in folder.glob("*.json"):
            old.unlink()
        answer = tree.run(EVALS + "/build.py")
        written = {file.name: _without_code(json.loads(file.read_text()))
                   for file in sorted(folder.glob("*.json"))}
    return dict(answer, written=written)


@scenario("contact", "4", "2")
def eval_pictures(pieces: str) -> Json:
    """build_cases.py: frames as tiles of a few large pictures, and the JPEG quality found again."""
    tiles = [_test_picture(frame, 150, 90) for frame in range(11)]
    shots = _stand_in_shots(fixture_files.read("inputs", "contact_sheets"))
    stand_ins = {"shots": shots, "ask": _stand_in_ask(refuse_to_call), "client": _closed_client()}
    with _evals_tree(**stand_ins) as tree:
        _place_shots(shots, tree)
        build_cases = tree.load(names.EVAL_CASES)
        films, film, quality_of = (names.find_in(build_cases, names.EVAL_CASES, name)
                                   for name in ("films", "film", "quality_of"))
        made = films("made-up", tiles, 75, int(pieces))
        written = {name: _short((tree.root / EVALS / "cases" / name).read_bytes())
                   for name in made["files"]}
        large = film(tiles)
        quality = quality_of(_as_jpeg(tiles[0], 60), tiles[0])
    return {"made": made, "written": written, "quality": quality,
            "one_picture": [list(large.shape), _short(large.tobytes())]}


@scenario("contact", "4", "2")
def film_blocks(pieces: str) -> Json:
    """The three blocks that cut the large pictures of a Case into frames and number the answer."""
    tiles = [_test_picture(frame, 150, 90) for frame in range(11)]
    with _evals_tree() as tree:
        tree.run(EVALS + "/build.py")
        definition = json.loads(tree.read(EVALS + "/kick3d-contact-exact-film.json"))
    take, cut, number = (run_function(definition, kind)
                         for kind in ("TakeFilm", "CutFilm", "ContactNumber"))
    films = _films_of(tiles, int(pieces))
    taken = take(**{name: [film] for name, film in films.items()})
    frames = [row["frames"].numpy_image for row in cut(list(range(11)), 150, 90, **taken)]
    return {"taken": sorted(taken), "shapes": [list(frame.shape) for frame in frames],
            "same_as_the_tiles": [bool(np.array_equal(*pair)) for pair in zip(frames, tiles)],
            "numbers": [number(frame) for frame in (None, 0, 271)]}


def _films_of(tiles: list[ColourImage], pieces: int) -> dict[str, Picture]:
    """The tiles in some large pictures, three across, each filled up to 160 x 96 pixels."""
    films, blank = {}, np.zeros((96, 160, 3), np.uint8)
    ends = [round(len(tiles) * piece / pieces) for piece in range(pieces + 1)]
    for piece, (start, end) in enumerate(zip(ends, ends[1:])):
        cells = [cv2.copyMakeBorder(tile, 0, 6, 0, 10, cv2.BORDER_REPLICATE)
                 for tile in tiles[start:end]]
        cells += [blank] * (-len(cells) % 3)
        rows = [np.hstack(cells[first:first + 3]) for first in range(0, len(cells), 3)]
        films["film_%d" % (piece + 1) if piece else "film"] = Picture(np.vstack(rows))
    return films
