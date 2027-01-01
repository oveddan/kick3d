"""An AI looks at enlarged boots: is the dot on the tip? For toes that no person marked.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    $PYTHON judge.py ask <model> <model> ...    # names of models.json
    $PYTHON judge.py table

100 crops from the clips held out whole, divided equally: the same toes for every model, one dot a
crop, in random order, and nothing that says whose dot it is. The judge is Gemini in a Workflow that
is sent with the request and saved nowhere. It can be wrong; it is not a person's mark.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import places
from places import DATA, HERE, WORK
from score import FEET, found_by
from scored_pictures import CAMERAS, UNSEEN, Scored, load_pictures
import hosted  # noqa: E402  (pipeline/workflows_hosted)

CROPS = 100
SEED = 20270101
SIDE = 640                      # pixels of the enlarged crop
ROOM = 0.22                     # of his height, from the middle of the crop to its edge
REQUESTS_AT_ONCE = 4
ANSWERS = ("yes", "near", "no")
PROMPT = """This is an enlarged part of a football video frame with one small magenta ring on it.
The ring should mark the front tip of a football boot (where the big toe ends).
Look at the picture and decide where the exact center of the ring is.
Answer "yes" if it is on the tip of a boot, "near" if it is on the boot but not at its tip, or off the tip by less than half a boot's length, and "no" if it is farther away: on the heel, the leg, the ball, another thing or the grass.
Reply with strict JSON only: {"answer": "yes" | "near" | "no", "what_is_under_the_ring": "at most 8 words"}"""


def definition() -> dict[str, Any]:
    """One picture in, Gemini's words out."""
    return {"version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "boot"}],
            "steps": [{"type": "roboflow_core/google_gemini@v8", "name": "judge", "images": "$inputs.boot",
                       "task_type": "unconstrained", "prompt": PROMPT, "model_version": "gemini-4-argon",
                       "thinking_level": "low", "max_tokens": 3000, "api_key": "rf_key:account"}],
            "outputs": [{"type": "JsonField", "name": "said", "selector": "$steps.judge.output"}]}


def ask(names: list[str]) -> None:
    """Draw the crops, mix them, ask once for each."""
    models = places.read(HERE / "models.json")
    found = {name: {picture.name: found_by(name, models[name]["slots"], picture) for picture in held_out()} for name in names}
    toes = [(picture, toe) for picture in held_out() for toe in FEET["toes"] if all(toe in found[name][picture.name] for name in names)]
    chooser = random.Random(SEED)
    picked = chooser.sample(toes, CROPS // len(names))
    jobs = [(name, picture, toe) for picture, toe in picked for name in names]
    chooser.shuffle(jobs)
    places.write(WORK / "judge_workflow.json", definition())

    def one(job: tuple[str, Scored, str]) -> dict[str, Any]:
        name, picture, toe = job
        middle = np.mean([found[other][picture.name][toe][:2] for other in names], axis=0)
        crop = boot_crop(picture, found[name][picture.name][toe][:2], middle)
        outputs, _ = hosted.run(str(WORK / "judge_workflow"), {"boot": hosted.image(cv2.imencode(".png", crop)[1].tobytes())})
        said = outputs[0]["said"]
        match = re.search(r"\{.*\}", said or "", re.S)
        return dict(model=name, picture=picture.name, clip=picture.group.removeprefix(CAMERAS), toe=toe,
                    **(json.loads(match.group()) if match else dict(answer="unreadable")))
    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        rows = list(pool.map(one, jobs))
    places.write(WORK / "judged.json", rows)
    table()


def held_out() -> list[Scored]:
    """The pictures of the clips that no training had."""
    return [picture for picture in load_pictures() if picture.group.removeprefix(CAMERAS) in UNSEEN]


def boot_crop(picture: Scored, dot: NDArray[np.float64], middle: NDArray[np.float64]) -> NDArray[np.uint8]:
    """The same part of the picture for every model, unless this dot lies outside: then round the dot."""
    reach = ROOM * picture.height
    if np.abs(dot - middle).max() > 0.9 * reach:
        middle = dot
    zoom = SIDE / (2 * reach)
    move = np.array([[zoom, 0, -(middle[0] - reach) * zoom], [0, zoom, -(middle[1] - reach) * zoom]])
    crop = cv2.warpAffine(cv2.imread(str(DATA / picture.path)), move, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    at = tuple(((dot - middle + reach) * zoom).astype(int).tolist())
    cv2.circle(crop, at, 12, (255, 0, 255), 2, cv2.LINE_AA)
    return crop


def table() -> None:
    """Counts of each answer by model, over all held-out clips and by clip."""
    rows = places.read(WORK / "judged.json")
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        counts[row["model"], "all"][row["answer"]] += 1
        counts[row["model"], row["clip"]][row["answer"]] += 1
    lines = ["| Model | clip | " + " | ".join(ANSWERS) + " | of |", "|---|---|---|---|---|---|"]
    lines += [f"| {name} | {clip} | " + " | ".join(str(count[answer]) for answer in ANSWERS) + f" | {sum(count.values())} |"
              for (name, clip), count in sorted(counts.items(), key=lambda item: (item[0][1] != "all", item[0][1], item[0][0]))]
    (HERE / "judge_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["ask"] and len(sys.argv) > 2:
        ask(sys.argv[2:])
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        raise SystemExit(__doc__)
