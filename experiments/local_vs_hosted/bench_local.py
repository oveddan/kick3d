"""Times the unchanged hosted definitions in the engine on this laptop, on recorded inputs.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/local_vs_hosted/bench_local.py WORK_FOLDER RESULT.json DEFINITION...
    options: --together 4 (also 1, 8): so many calls at once, in threads as run.py does
             --repeat 5: at least so many calls; the recorded inputs are used again in turn
             --most 1: only so many of the recorded calls
             --canned-gemini: Gemini is not asked. An answer that leads to the stored result is
               given at once, so the seconds are those of the Python blocks alone
             --shortest: the recorded calls with the least input first

A definition with one of our models or SAM 3 runs here, but its model steps ask Roboflow's hosted
model, because the weights are not on this laptop.
"""
import argparse
import json
import os

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline/workflows_local"), str(ROOT / "pipeline/workflows_run")]
started_import = time.time()
import engine  # noqa: E402
import run as chain  # noqa: E402

IMPORT_SECONDS = round(time.time() - started_import, 1)
TILES_OF_BOX_SHEET, BOX_COLUMNS, BOX_ROWS, SEARCH_TILES = 6, 2, 3, 24
gemini_bytes: list[int] = []
gemini_lock = threading.Lock()


# ---- Gemini's answers, made up so that the blocks come to the stored result
def spread(length: int, places: int) -> list[int]:
    """As `_spread` in the blocks."""
    return sorted({round((length - 1) * place / (places - 1)) for place in range(places)})


def canned_answers(recorded: dict[str, Any]) -> dict[str, Any]:
    """The JSON texts for one recorded call, by a word of the question."""
    name, inputs, answer = recorded["name"], recorded["inputs"], recorded["answers"][0]
    if name == "kick3d-contact":
        frames = inputs["frames"][0]
        tile = frames.index(answer["frame"]) + 1 if answer["frame"] in frames else None
        return {"These are contact sheets": {"contact_tile": tile, "confidence": 0.9}}
    if name == "kick3d-pick":
        verdicts = [{"shot": pick["shot"], "kind": pick["kind"], "shows_main_action": pick["picked"],
                     "confidence": 0.95, "reason": pick["why"]} for pick in answer["picks"]]
        label = {"description": "a player kicks the ball", "kind": "replay", "framing": "wide",
                 "kick_visible": False, "contact_tile": None, "slow_motion": False,
                 "pitch_lines_visible": "few", "confidence": 0.9}
        main = [pick["shot"] for pick in answer["picks"] if pick["picked"]]
        return {"You are looking at a whole": {"clusters": [{"id": 1, "shots": main}],
                                               "main_cluster": 1, "shots": verdicts},
                "This is a contact sheet of ONE shot": label}
    numbers, box = inputs["numbers"], answer["kicker_box"] or [300, 400, 700, 500]
    boxes = [[(box[0] + 1000 * row) / BOX_ROWS, (box[1] + 1000 * column) / BOX_COLUMNS,
              (box[2] + 1000 * row) / BOX_ROWS, (box[3] + 1000 * column) / BOX_COLUMNS]
             for row in range(BOX_ROWS) for column in range(BOX_COLUMNS)][:TILES_OF_BOX_SHEET]
    length = len(numbers)
    exact = numbers.index(answer["frame"]) if answer["frame"] is not None else length // 2
    searched = spread(length, SEARCH_TILES)
    found = min(range(len(searched)), key=lambda place: abs(searched[place] - exact))
    first = max(min(searched[found] - round(SEARCH_TILES * 0.55), length - SEARCH_TILES), 0)
    last = exact - first + 1 if answer["frame"] is not None else None
    return {"give a box around his whole body": {"boxes": boxes},
            "evenly spaced frames": {"contact_tile": found + 1, "confidence": 0.9},
            "consecutive frames": {"contact_tile": last, "confidence": answer["confidence"]}}


def use_canned_gemini(recorded_calls: list[dict[str, Any]]) -> None:
    """From now on a question to Gemini is answered from `recorded_calls`, and nothing is sent."""
    answers_by_call = [canned_answers(recorded) for recorded in recorded_calls]
    real_request = engine.client.request

    def request(method: str, url: str, headers: Any = None, body: bytes | None = None,
                timeout: float = 120) -> tuple[int, dict[str, str], bytes]:
        """In place of the key helper's client."""
        if not url.endswith("/apiproxy/gemini"):
            return real_request(method, url, headers, body, timeout)
        with gemini_lock:
            gemini_bytes.append(len(body))
        text = json.loads(body)["contents"]["parts"][-1]["text"]
        answers = answers_by_call[current_call.number]
        reply = next(answer for words, answer in answers.items() if words in text)
        part = {"content": {"parts": [{"text": json.dumps(reply)}]}, "finishReason": "STOP"}
        return 200, {"content-type": "application/json"}, json.dumps(
            {"candidates": [part]}).encode()

    engine.client.request = request


class CurrentCall:
    """Which recorded call is running: canned answers need calls one at a time."""

    number = 0


current_call = CurrentCall()


# ---- are the answers the same
def largest_difference(here: Any, there: Any, path: str = "") -> tuple[float, str, int]:
    """(largest difference between two numbers, where, how many other values differ)."""
    if isinstance(here, bool) or isinstance(there, bool) or here is None or there is None \
            or isinstance(here, str) or isinstance(there, str):
        return 0.0, path, int(here != there)
    if isinstance(here, (int, float)) and isinstance(there, (int, float)):
        return abs(here - there), path, 0
    if isinstance(here, dict) and isinstance(there, dict):
        keys = [key for key in set(here) | set(there) if "seconds" not in key]
        found = [largest_difference(here.get(key), there.get(key), path + "/" + key)
                 for key in keys]
    elif isinstance(here, list) and isinstance(there, list):
        if len(here) != len(there):
            return 0.0, path + "(length %d, %d)" % (len(here), len(there)), 1
        found = [largest_difference(one, other, path + "/%d" % place)
                 for place, (one, other) in enumerate(zip(here, there))]
    else:
        return 0.0, path, 1
    if not found:
        return 0.0, path, 0
    number, where, _ = max(found, key=lambda each: each[0])
    others = [each for each in found if each[2]]
    return number, where + (" | " + others[0][1] if others else ""), sum(e[2] for e in found)


# ---- timing
def main() -> None:
    """Runs the definitions named and adds the figures to the result file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("definitions", nargs="+")
    parser.add_argument("--together", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--most", type=int, default=99)
    parser.add_argument("--canned-gemini", action="store_true")
    parser.add_argument("--shortest", action="store_true")
    arguments = parser.parse_args()
    results = json.loads(arguments.result.read_text()) if arguments.result.exists() else []
    for name in arguments.definitions:
        files = sorted(arguments.work.glob("calls/*_%s.json" % name))
        if arguments.shortest:
            files.sort(key=lambda file: file.stat().st_size)
        recorded_calls = [json.loads(file.read_text()) for file in files[:arguments.most]]
        if arguments.canned_gemini:
            use_canned_gemini(recorded_calls)
        definition = json.loads((ROOT / "pipeline" / chain.STEPS[name][1]).read_text())
        order = [place % len(recorded_calls)
                 for place in range(max(len(recorded_calls), arguments.repeat))]
        rows: list[dict[str, Any]] = []

        def one_call(place: int, recorded_calls: Any = recorded_calls, name: str = name,
                     definition: Any = definition, rows: Any = rows) -> None:
            """One request, timed; the comparison is not in the time."""
            recorded = recorded_calls[place]
            current_call.number = place
            sent_before, started = len(engine.sent), time.time()
            try:
                answers = engine.plain(engine.run(definition, recorded["inputs"])[0])
                error = None
            except Exception as problem:  # noqa: BLE001
                answers, error = None, "%s: %s" % (type(problem).__name__, str(problem)[:500])
            seconds = round(time.time() - started, 3)
            row = dict(call=place, seconds=seconds, hosted_seconds=recorded["seconds"],
                       pictures=len(answers or []), error=error)
            if arguments.together == 1:
                sent = engine.sent[sent_before:]
                row["model_requests"] = len(sent)
                row["model_request_seconds"] = [each["seconds"] for each in sent]
                row["refused"] = sorted({"%s %s: %s" % (each["method"], each["url"],
                                                        each["refused"])
                                         for each in sent if each["refused"]})
            if answers is not None and recorded["ran"] != "local":
                row["difference"] = largest_difference(answers, recorded["answers"])
            rows.append(row)

        load_before, started = os.getloadavg()[0], time.time()
        if arguments.together == 1:
            for place in order:
                one_call(place)
        else:
            one_call(0)     # so that nothing is loaded in the timed part
            rows.clear()
            started = time.time()
            with ThreadPoolExecutor(arguments.together) as threads:
                list(threads.map(one_call, order))
        result = dict(name=name, together=arguments.together, canned=arguments.canned_gemini,
                      import_seconds=IMPORT_SECONDS, at=time.strftime("%H:%M:%S"),
                      load=[round(load_before, 1), round(os.getloadavg()[0], 1)],
                      wall=round(time.time() - started, 2), gemini_bytes=gemini_bytes[:], rows=rows)
        gemini_bytes.clear()
        results.append(result)
        arguments.result.write_text(json.dumps(results, indent=1))
        seconds = [row["seconds"] for row in rows]
        print(name, "x%d" % arguments.together, "wall", result["wall"], "load", result["load"],
              "seconds", seconds, "\n   ", [row.get("difference") for row in rows][:6],
              [row["error"] for row in rows if row["error"]][:1],
              [row.get("refused") for row in rows if row.get("refused")][:1],
              "requests", [row.get("model_requests") for row in rows], flush=True)


if __name__ == "__main__":
    main()
