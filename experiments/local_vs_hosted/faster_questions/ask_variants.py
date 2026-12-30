"""Sends recorded inputs to variants of a Workflow, as unsaved definitions, and keeps every answer.

    KICK3D_KEYHELPER=http://127.0.0.1:8797 python3 -B \\
        experiments/local_vs_hosted/faster_questions/ask_variants.py WORK KIND VARIANT... [options]

KIND: rough, exact, pick, or label (the pick's question about one shot, a request per shot). A variant is a file definitions/VARIANT.json (build_variants.py), or
`now`, the definition the chain uses. `now` with --again N is the same question asked once more.
--only CLIP:SHOT,...   --clips a,b   --labelled: only shots with a known contact frame
--width 960 --quality 80: the pictures made this wide first (exact only)   --at-once 8
--inputs NAME: WORK/NAME/ in place of WORK/inputs/ (rough only: sheets of JPEG tiles, jpeg_tiles.py)
Answers go to WORK/answers/KIND.jsonl; what is there already is not asked again.
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/keyhelper"))
import client  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"
MOST_CALLS_IN_ALL = 2400
NOW = {"label": "experiments/local_vs_hosted/faster_questions/definitions/pick-no-judge.json",
       "rough": "pipeline/workflows_hosted/kick3d-contact.json", "pick": "pipeline/workflows_hosted/kick3d-pick.json",
       "exact": "pipeline/workflows_hosted/contact_exact/kick3d-contact-exact.json"}
lock = threading.Lock()


def known_frames() -> dict[str, list[int]]:
    """{clip: contact frames known from labels}."""
    rows = json.loads((ROOT / "pipeline/workflows_hosted/e2e/results.json").read_text())
    return {row["clip"]: [contact["known"] for contact in row["contacts"]] for row in rows}


def smaller(pictures: list[dict[str, str]], width: int, quality: int) -> list[dict[str, str]]:
    """The JPEGs made `width` pixels wide."""
    import cv2
    import numpy as np
    out = []
    for picture in pictures:
        image = cv2.imdecode(np.frombuffer(base64.b64decode(picture["value"]), np.uint8), 1)
        if image.shape[1] > width:
            size = width, round(image.shape[0] * width / image.shape[1])
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
            picture = dict(type="base64", value=base64.b64encode(data).decode())
        out.append(picture)
    return out


def without_pictures(answer: Any) -> Any:
    """An answer without the pictures in it."""
    if isinstance(answer, dict):
        if answer.get("type") == "base64" and "value" in answer:
            return "picture, %d kB" % (len(answer["value"]) * 0.75 / 1000)
        return {key: without_pictures(value) for key, value in answer.items()}
    return [without_pictures(value) for value in answer] if isinstance(answer, list) else answer


def main() -> None:
    """Asks what is not there yet."""
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("kind", choices=NOW)
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--again", type=int, default=0)
    parser.add_argument("--only")
    parser.add_argument("--clips")
    parser.add_argument("--labelled", action="store_true")
    parser.add_argument("--most", type=int, default=9999)
    parser.add_argument("--width", type=int)
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--inputs", default="inputs")
    parser.add_argument("--at-once", type=int, default=8)
    options = parser.parse_args()
    (options.work / "answers").mkdir(exist_ok=True)
    store = options.work / "answers" / (options.kind + ".jsonl")
    rows = [json.loads(line) for line in store.open()] if store.exists() else []
    done = {(row["variant"], row["again"], row["clip"], row["shot"]) for row in rows
            if not row["error"]}
    counter = options.work / "answers/calls.txt"
    calls = int(counter.read_text()) if counter.exists() else 0
    known, jobs = known_frames(), []
    suffix = "-w%d-q%d" % (options.width, options.quality) if options.width else ""
    suffix += "" if options.inputs == "inputs" else "-" + options.inputs
    only = set(options.only.split(",")) if options.only else None
    for file in sorted(options.work.glob("%s/*/%s*.json" % (options.inputs, options.kind))):
        clip, shot = file.parent.name, file.stem.partition("_")[2]
        if options.clips and clip not in options.clips.split(","):
            continue
        if only and "%s:%s" % (clip, shot) not in only:
            continue
        recorded = json.loads(file.read_text())
        if options.kind == "rough" and not recorded["picked"]:
            continue
        numbers = (recorded["inputs"]["frames"][0] if options.kind == "rough"
                   else recorded["inputs"].get("numbers", [0]))
        if options.labelled and not any(numbers[0] <= frame <= numbers[-1]
                                        for frame in known.get(clip, [])):
            continue
        jobs.append((file, clip, shot))
    jobs = jobs[:options.most]

    def one(job: tuple[str, tuple[Path, str, str]]) -> None:
        """One request."""
        nonlocal calls
        variant, (file, clip, shot) = job
        name = variant + suffix
        if (name, options.again, clip, shot) in done:
            return
        path = ROOT / NOW[options.kind] if variant == "now" else HERE / "definitions" / (variant + ".json")
        inputs = json.loads(file.read_text())["inputs"]
        if options.width:
            inputs["frames"] = smaller(inputs["frames"], options.width, options.quality)
        body = json.dumps(dict(specification=json.loads(path.read_text()), inputs=inputs)).encode()
        with lock:
            if calls >= MOST_CALLS_IN_ALL:
                return
            calls += 1
            counter.write_text(str(calls))
        started, error, answer = time.time(), None, None
        try:
            status, _, data = client.request("POST", URL, {"Content-Type": "application/json"},
                                             body, 300)
            if status == 200:
                answer = without_pictures(json.loads(data)["outputs"])
            else:
                error = "HTTP %d %s" % (status, data[:600].decode("utf8", "replace"))
        except client.KeyHelperError as problem:
            error = ("REFUSED " if problem.refused else "") + str(problem)
        row = dict(variant=name, again=options.again, clip=clip, shot=shot,
                   seconds=round(time.time() - started, 2), at=time.strftime("%H:%M:%S"),
                   sent_mb=round(len(body) / 1e6, 2), load=round(os.getloadavg()[0], 1),
                   at_once=options.at_once, error=error, answer=answer)
        with lock, store.open("a") as out:
            out.write(json.dumps(row) + "\n")

    # one variant after another within a shot, so that a slow minute hits all variants alike
    with ThreadPoolExecutor(options.at_once) as threads:
        list(threads.map(one, [(variant, job) for job in jobs for variant in options.variants]))
    rows = [json.loads(line) for line in store.open()]
    for variant in options.variants:
        name = variant + suffix
        mine = [row for row in rows if row["variant"] == name and row["again"] == options.again]
        seconds = sorted(row["seconds"] for row in mine if not row["error"])
        errors = [row["error"] for row in mine if row["error"]]
        print(name, "answers", len(seconds), "middle", seconds and seconds[len(seconds) // 2], "most",
              seconds and seconds[-1], "errors", len(errors), errors[:1], flush=True)
    print("calls so far", calls, "load", os.getloadavg()[0])


if __name__ == "__main__":
    main()
