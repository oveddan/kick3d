"""The Roboflow side of this round: one project, one new version, one training. Nothing is deleted there.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 python -B training/ball_detector/missed_balls/roboflow_round.py STEP
        upload | generate | verify | train | watch [minutes]

Python: the one with the `roboflow` SDK (training/exp_unlabelled). What was sent and answered is kept in run.json.
"""
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

import calls
from guard import reason_to_leave_out, rules_from
from places import CLIPS, CODE, HERE, ROUND, WORK, read, write

sys.path.insert(0, str(CODE / "training/exp_unlabelled"))
from shared import sdk  # noqa: E402

WORKSPACE, PROJECT = "3d-sports", "kick-pose-v9-ball"
MODEL_TYPE, EPOCHS, SIDE = "rfdetr-small", 40, 1024
CHECKPOINT = "3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1"
BEFORE = dict(train=2444, valid=252, test=2)  # version 2
ENDED = ("finished", "failed", "stopped", "cancelled", "canceled", "error")
RUN = HERE / "run.json"
# the same as for version 2 (../rf.py)
CHANGES_WHILE_TRAINING = [
    dict(name="flip", params=dict(horizontal=True, vertical=False, probability=0.5)),
    dict(name="brightness", params=dict(percent=20, brighten=True, darken=True, probability=0.4)),
    dict(name="saturation", params=dict(percent=35, probability=0.4)),
    dict(name="hue", params=dict(degrees=12, probability=0.3)),
    dict(name="motion-blur", params=dict(pixels=14, angle=45, hdr_frames=1, probability=0.2))]


def stop(reason: str) -> None:
    raise SystemExit("STOP: " + reason)


def state() -> dict[str, Any]:
    return read(RUN) if RUN.exists() else {}


def remember(**what: Any) -> None:
    write(RUN, dict(state(), **what))


def count_calls() -> None:
    """Every request the SDK makes from here on is counted with the rest of the round's."""
    plain = requests.Session.request

    def counted(session: requests.Session, method: str, url: str, **options: Any) -> requests.Response:
        calls.count("%s %s" % (method.upper(), re.sub(r"\?.*", "", url).split("/sdk/")[-1][:90]))
        return plain(session, method, url, **options)
    requests.Session.request = counted


def check_files() -> dict[str, list[str]]:
    """What build.py made, and only that; and every picture asked of the guard once more, by video and frame."""
    manifest, rules = read(HERE / "manifest.json"), rules_from()
    held = [(row["video"], row["frame"]) for row in read(HERE / "held_out.json")]
    for split, names in manifest["files"].items():
        folder = WORK / "data" / split
        if hashlib.sha256((folder / "_annotations.coco.json").read_bytes()).hexdigest() != manifest["sha256"][split]:
            stop("the labels of %s are not what build.py made" % split)
        if sorted(file.name for file in folder.glob("*.jpg")) != names:
            stop("the pictures of %s are not what build.py made" % split)
        for name in names:
            clip, frame = re.fullmatch(r"mb_(\w+)_(\d{5})__\w+\.jpg", name).groups()
            if reason := reason_to_leave_out(CLIPS[clip], int(frame), rules):
                stop("%s is held out: %s" % (name, reason))
            if any(video == CLIPS[clip] and abs(int(frame) - other) < 5 for video, other in held):
                stop(name + " is next to this round's test set")
    return manifest["files"]


def upload(rfapi: Any, key: str, workspace: Any) -> None:
    files = check_files()
    if "upload" in state():
        stop("this round was uploaded already")
    with tempfile.TemporaryDirectory(prefix="missed-balls-") as folder:
        for split in files:
            shutil.copytree(WORK / "data" / split, Path(folder) / split)
        answer = workspace.upload_dataset(
            folder, PROJECT, project_license="Private", project_type="object-detection", use_zip_upload=True,
            annotation_overwrite=False, batch_name=ROUND, tags=[ROUND])
    result = answer.get("result") or {}
    remember(upload=dict(status=answer.get("status"), sent={split: len(names) for split, names in files.items()},
                         **{name: value for name, value in result.items() if not isinstance(value, (list, dict))}))
    print(json.dumps(answer)[:900])
    many = sum(map(len, files.values()))
    if answer.get("status") != "completed" or result.get("uploaded") != many or result.get("annotated") != many:
        stop("not all of the %d pictures were taken with labels" % many)


def generate(rfapi: Any, key: str, workspace: Any) -> None:
    if "version" in state():
        stop("version %s was made already" % state()["version"])
    settings = {"preprocessing": {"auto-orient": True,
                                  "resize": {"width": SIDE, "height": SIDE, "format": "Stretch to"}},
                "augmentation": {}}
    version = str(workspace.project(PROJECT).generate_version(settings=settings))
    remember(version=version, settings=settings)
    for _ in range(40):
        time.sleep(20)
        about = rfapi.get_version(key, WORKSPACE, PROJECT, version, nocache=True)["version"]
        if not about.get("generating") and about.get("images"):
            break
    else:
        stop("version %s is not ready" % version)
    remember(about={name: about.get(name) for name in ("images", "splits", "preprocessing", "augmentation")})
    print(version, state()["about"])


def places_of(coco: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    """{picture: corners of its boxes, as shares of the picture}."""
    images = {image["id"]: image for image in coco["images"]}

    def name(image: dict[str, Any]) -> str:
        return (image.get("extra") or {}).get("name") or re.sub(r"_jpg\.rf\..*$", ".jpg", image["file_name"])
    found = {name(image): [] for image in images.values()}
    for one in coco["annotations"]:
        image = images[one["image_id"]]
        found[name(image)].append((one["bbox"][0] / image["width"], one["bbox"][1] / image["height"]))
    return found


def verify(rfapi: Any, key: str, workspace: Any) -> None:
    """The version as Roboflow gives it back: the counts, and every box of this round where it was sent."""
    files, version = check_files(), state()["version"]
    for _ in range(40):
        answer = rfapi.get_version_export(key, WORKSPACE, PROJECT, version, "coco")
        if "export" in answer:
            break
        time.sleep(20)
    else:
        stop("no export")
    archive = zipfile.ZipFile(io.BytesIO(requests.get(answer["export"]["link"], timeout=900).content))
    report: dict[str, Any] = defaultdict(int)
    counts = {}
    for split in BEFORE:
        got = places_of(json.loads(archive.read(split + "/_annotations.coco.json")))
        counts[split] = len(got)
        sent = places_of(read(WORK / "data" / split / "_annotations.coco.json")) if split in files else {}
        for name in sent:  # nine crops were sent twice under two names, and Roboflow kept one of each
            twins = [other for other in got if other not in sent and other.split("__")[0] == name.split("__")[0]]
            if name not in got and len(twins) == 1:
                got[name] = got.pop(twins[0])
                report["kept under its twin's name"] += 1
        report["others"] += len(set(got) - set(sent))
        for name, corners in sent.items():
            back = sorted(got.get(name, [(9, 9)] * 99))
            report["pictures"] += 1
            report["boxes"] += len(corners)
            report["with another count"] += len(back) != len(corners)
            report["moved"] += sum(max(abs(one[0] - other[0]), abs(one[1] - other[1])) > 0.003
                                   for one, other in zip(sorted(corners), back))
    remember(check=dict(report, splits=counts))
    print(counts, dict(report))
    wanted = {split: BEFORE[split] + len(files.get(split, [])) for split in BEFORE}
    if counts != wanted or report["moved"] or report["with another count"]:
        stop("the version is not old + new: wanted %s" % wanted)
    remember(verified=True)


def train(rfapi: Any, key: str, workspace: Any) -> None:
    """The round's only training. From COCO only when Roboflow refuses to go on from version 2's model."""
    now = state()
    if not now.get("verified"):
        stop("verify the version first")
    if "training" in now:
        stop("one training was allowed and it was started")
    recipe = rfapi.get_train_recipe(key, WORKSPACE, PROJECT, now["version"], model_type=MODEL_TYPE)["template"]
    recipe["hyperparameters"] = dict(recipe.get("hyperparameters") or {}, epochs=EPOCHS)
    recipe["online_augmentation"] = dict(recipe.get("online_augmentation") or {}, splits=["train"],
                                         steps=CHANGES_WHILE_TRAINING)
    for checkpoint in (CHECKPOINT, None):
        try:
            answer = rfapi.create_training_v2(key, WORKSPACE, PROJECT, now["version"], checkpoint=checkpoint,
                                              model_type=MODEL_TYPE, epochs=EPOCHS, train_recipe=recipe)
        except rfapi.RoboflowError as error:
            remember(**{"refused_" + ("checkpoint" if checkpoint else "coco"): str(error)[:1500]})
            print("refused, checkpoint", checkpoint, str(error)[:900])
            if getattr(error, "status_code", None) not in (400, 404, 422):
                stop("not a refusal of the checkpoint: nothing more is started")
            continue
        remember(training=dict(answer, started_from=checkpoint or "COCO", recipe=recipe))
        print(json.dumps(answer), "from", checkpoint or "COCO")
        return
    stop("no training was started")


def watch(rfapi: Any, key: str, workspace: Any, minutes: str = "60") -> None:
    """Asks every five minutes, until the training has ended or the time is up."""
    training, until = state()["training"], time.time() + 60 * float(minutes)
    address = "%s/%s/%s/%s/v2/trainings/get" % (rfapi.API_URL, WORKSPACE, PROJECT, state()["version"])
    while True:
        try:
            answer = requests.get(address, timeout=120, params=dict(
                api_key=key, trainingId=training["trainingId"], includeEpochs="true"))
            answer.raise_for_status()
            about = answer.json()
            write(WORK / "epochs.json", about)
            remember(training=dict(training, status=about["status"], models=about.get("models"),
                                   epochs_done=len(about.get("epochs") or [])))
            print(time.strftime("%H:%M:%S"), about["status"], len(about.get("epochs") or []), about.get("exception"),
                  flush=True)
            if about["status"] in ENDED:
                return
        except requests.RequestException as error:
            print(time.strftime("%H:%M:%S"), "trying again after", type(error).__name__, flush=True)
        if time.time() > until:
            print("time is up")
            return
        time.sleep(300)


def main() -> None:
    _, rfapi, key = sdk()
    count_calls()
    import roboflow
    workspace = roboflow.Roboflow(api_key=key).workspace()
    if workspace.url != WORKSPACE:
        stop("wrong workspace")
    steps = dict(upload=upload, generate=generate, verify=verify, train=train, watch=watch)
    steps[sys.argv[1]](rfapi, key, workspace, *sys.argv[2:])


if __name__ == "__main__":
    main()
