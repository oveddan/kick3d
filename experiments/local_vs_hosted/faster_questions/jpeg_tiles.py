"""kick3d-sheets with its tiles sent as PNG (now), as JPEG 90 and as JPEG 80, on every shot of eight clips.

    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B .../jpeg_tiles.py SCRATCHPAD WORK

Asks the hosted Workflow three times a shot, eight at a time, and writes its seconds to
WORK/sheets.jsonl. The sheets go to WORK/tiles_qN/CLIP/ as inputs for the rough contact and the pick.
"""
import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_inputs  # noqa: E402

sys.path.insert(0, str(prepare_inputs.ROOT / "tools/keyhelper"))
import client  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"


def as_jpeg(text: str, quality: int) -> str:
    """A PNG as a JPEG; a JPEG stays what it is."""
    data = base64.b64decode(text)
    if data[:4] != b"\x89PNG":
        return text
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return base64.b64encode(jpeg.tobytes()).decode()


def ask(inputs: dict[str, Any]) -> tuple[float, int, dict[str, Any]]:
    """The hosted answer: (seconds, bytes sent, sheets)."""
    definition = prepare_inputs.DEFINITIONS["kick3d-sheets"]
    body = json.dumps(dict(specification=definition, inputs=inputs)).encode()
    started = time.time()
    status, _, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, 300)
    if status != 200:
        raise RuntimeError("HTTP %d %s" % (status, data[:300]))
    return time.time() - started, len(body), json.loads(data)["outputs"][0]


def main() -> None:
    """All clips."""
    scratchpad, work = Path(sys.argv[1]), Path(sys.argv[2])
    prepare_inputs.kit.paths()
    for clip in prepare_inputs.VIDEOS:
        video = prepare_inputs.ROOT / "video" / prepare_inputs.VIDEOS[clip]
        video = video / "source.mp4" if video.is_dir() else video
        events = [json.loads(line) for line in
                  (scratchpad / "early" / clip / "normal-1/events.jsonl").open()]
        cuts = next(event for event in events if event["step"] == "cuts")
        with ThreadPoolExecutor(6) as threads:
            taken = list(threads.map(lambda number: prepare_inputs.ask("sheet-frames", dict(
                path=str(video), n=number, shot=cuts["shots"][number])), range(len(cuts["shots"]))))
        for quality in (None, 90, 80):
            sent = [dict(row=each["row"], pictures=[as_jpeg(text, quality) for text in each["pictures"]]
                         if quality else each["pictures"]) for each in taken]
            started = time.time()
            with ThreadPoolExecutor(8) as threads:
                answers = list(threads.map(ask, sent))
            whole = time.time() - started
            with (work / "sheets.jsonl").open("a") as out:
                for number, (seconds, size, _) in enumerate(answers):
                    out.write(json.dumps(dict(clip=clip, shot=number, quality=quality, whole=whole,
                                              seconds=round(seconds, 2), sent_mb=size / 1e6,
                                              load=os.getloadavg()[0])) + "\n")
            print(clip, quality or "PNG", "%d shots, all in %.1f s" % (len(answers), whole), flush=True)
            if quality is None:
                continue
            folder = work / ("tiles_q%d" % quality) / clip
            folder.mkdir(parents=True, exist_ok=True)
            for number, (_, _, sheets) in enumerate(answers):
                recorded = json.loads((work / "inputs" / clip / ("rough_%d.json" % number)).read_text())
                recorded["inputs"]["sheet"] = [dict(type="base64", value=sheets["coarse"])]
                (folder / ("rough_%d.json" % number)).write_text(json.dumps(recorded))
            recorded = json.loads((work / "inputs" / clip / "pick.json").read_text())
            recorded["inputs"]["sheets"] = [dict(type="base64", value=sheets["sheet"])
                                            for _, _, sheets in answers]
            (folder / "pick.json").write_text(json.dumps(recorded))


if __name__ == "__main__":
    main()
