"""The Roboflow side of one attempt: a private project, its version, and its trainings.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799       # the key stays in the helper
    $SDK_PYTHON roboflow_round.py <a, b or b3> upload | generate | verify | train | watch [hours]

State is kept in work/state_<attempt>.json, and a step that was done is not done again. Nothing is
ever deleted or overwritten on Roboflow. Only the annotated pictures of build_sets.py are sent.
"""
import io
import json
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import requests

import places
from places import DATA, WORK
from slots import COCO_JOINTS

sys.path.insert(0, str(DATA / "training/exp_unlabelled"))
from shared import sdk  # noqa: E402

WORKSPACE = "3d-sports"
SETS = ("a", "b", "b3")          # b3: training 3, in b's slots, with the new pictures and labels
PROJECT = "kick-pose-v11-toes-{attempt}"
# Labels are shared by every project of a workspace with the same annotation group, so each has its own.
ANNOTATION_GROUP = "kicker-toes-{attempt}"
SPLITS = ("train", "valid", "test")
SIDE = 576                      # pixels; the size the model is given
SETTINGS = {
    "preprocessing": {"auto-orient": True, "resize": {"width": SIDE, "height": SIDE, "format": "Stretch to"}},
    "augmentation": {},
}
# Training c's request, unchanged. The preset gives no recipe: epochs and learning rates are the platform's.
TRAINING_REQUEST = {
    "modelType": "rfdetr-keypoint-two-stage",
    "stages": {"detector": {"modelType": "rfdetr-small"}, "keypointHead": {"modelType": "rfpose-medium"}},
}
MOST_TRAININGS = 2              # the first, and one repeat
ENDED = {"finished", "failed", "stopped", "cancelled", "canceled", "error"}
FARTHEST_MOVE = 1.5             # of SIDE pixels; rounding moves a label by less
NOT_TO_BE_SENT = ("yamal", "pulisic_front", "everton", "modric", "ronaldo_side_slow")

Labels = dict[str, list[tuple[float, float, int]]]      # {picture: 17 places as shares of it, with flags}


class Round:
    """One attempt, with what was already done for it."""

    def __init__(self, attempt: str) -> None:
        self.attempt = attempt
        self.project = PROJECT.format(attempt=attempt)
        self.data = WORK / "sets" / attempt
        self.path = WORK / f"state_{attempt}.json"
        self.state: dict[str, Any] = self.stored()
        roboflow, self.rfapi, self.key = sdk()
        self.workspace = roboflow.Roboflow(api_key=self.key).workspace()
        if self.workspace.url != WORKSPACE:
            stop("another workspace: " + self.workspace.url)

    def stored(self) -> dict[str, Any]:
        """The state as it is in the file."""
        return places.read(self.path) if self.path.is_file() else {}

    def remember(self, **facts: Any) -> None:
        """Add to the stored state, which another step, such as a running watch, may have changed since."""
        self.state = self.stored() | facts
        places.write(self.path, self.state)


def stop(why: str) -> NoReturn:
    """Nothing more is sent."""
    raise SystemExit("STOP: " + why)


def now() -> str:
    """Local time, for the record."""
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def upload(this: Round) -> None:
    """Create the private project and send the whole folder as one zip, which keeps the joint names."""
    if "uploaded" in this.state:
        stop("uploaded already")
    sent = {split: labels_of(places.read(this.data / split / "_annotations.coco.json")) for split in SPLITS}
    names = [name for pictures in sent.values() for name in pictures]
    if len(set(names)) != len(names) or any(name.startswith(NOT_TO_BE_SENT) for name in names):
        stop("a picture is there twice, or is held out")
    if "project" not in this.state:
        if any(this.project == one["id"].split("/")[-1] for one in this.workspace.project_list):
            stop(this.project + " exists already")
        made = this.workspace.create_project(this.project, "keypoint-detection", "Private",
                                             ANNOTATION_GROUP.format(attempt=this.attempt))
        if made.public or made.type != "keypoint-detection" or made.images:
            stop("not an empty private keypoint project")
        if made.id.split("/")[-1] != this.project:
            stop("Roboflow named it " + made.id)
        this.remember(project=this.project, created=now())
    with tempfile.TemporaryDirectory(prefix="kick-pose-") as folder:
        for split in SPLITS:
            shutil.copytree(this.data / split, Path(folder) / split)
        answer = this.workspace.upload_dataset(
            folder, this.project, project_license="Private", project_type="keypoint-detection",
            use_zip_upload=True, annotation_overwrite=False, batch_name=this.project, tags=[this.project])
    places.write(WORK / f"upload_{this.attempt}.json", answer)
    result = answer.get("result") or {}
    counts = {name: result.get(name) for name in ("uploaded", "annotated", "duplicates")}
    print(answer.get("status"), counts, str(result.get("annotationErrors"))[:300])
    if answer.get("status") != "completed" or counts != dict(uploaded=len(names), annotated=len(names), duplicates=0):
        stop(f"the upload did not take all {len(names)} pictures")
    this.remember(uploaded=len(names), uploaded_at=now())


def generate(this: Round) -> None:
    """Freeze the pictures as a version, without augmentation, as for training c."""
    if "version" not in this.state:
        this.remember(version=str(this.workspace.project(this.project).generate_version(settings=SETTINGS)))
    for _ in range(120):
        about = this.rfapi.get_version(this.key, WORKSPACE, this.project, this.state["version"], nocache=True)["version"]
        if not about.get("generating") and about.get("images"):
            break
        time.sleep(10)
    else:
        stop("the version is not ready")
    print({name: about.get(name) for name in ("images", "splits", "preprocessing", "augmentation")})
    wanted = {split: len(list((this.data / split).glob("*.jpg"))) for split in SPLITS}
    if {split: (about.get("splits") or {}).get(split, 0) for split in SPLITS} != wanted:
        stop(f"wanted {wanted}")
    this.remember(splits=wanted)


def labels_of(coco: dict[str, Any]) -> Labels:
    """The labels of one split, sent or given back; stops if the joints or their order differ."""
    joints_of = {category["id"]: category.get("keypoints") for category in coco["categories"]}
    images = {image["id"]: image for image in coco["images"]}
    found = {}
    for label in coco["annotations"]:
        if joints_of[label["category_id"]] != COCO_JOINTS:
            stop(f"other joint names, or another order: {joints_of[label['category_id']]}")
        image, numbers = images[label["image_id"]], label["keypoints"]
        name = (image.get("extra") or {}).get("name") or re.sub(r"_jpg\.rf\..*$", ".jpg", image["file_name"])
        found[name] = [(column / image["width"], row / image["height"], flag)
                       for column, row, flag in zip(numbers[::3], numbers[1::3], numbers[2::3])]
    return found


def verify(this: Round) -> None:
    """Read the version back and compare every label with what was sent."""
    for _ in range(60):
        answer = this.rfapi.get_version_export(this.key, WORKSPACE, this.project, this.state["version"], "coco")
        if "export" in answer:
            break
        time.sleep(10)
    else:
        stop("no export")
    archive = zipfile.ZipFile(io.BytesIO(requests.get(answer["export"]["link"], timeout=600).content))
    flags: Counter[str] = Counter()
    moved, missing = 0, []
    for split in SPLITS:
        sent = labels_of(places.read(this.data / split / "_annotations.coco.json"))
        back = labels_of(json.loads(archive.read(split + "/_annotations.coco.json")))
        missing += sorted(set(sent) ^ set(back))
        for name in set(sent) & set(back):
            for (column, row, flag), (column_back, row_back, flag_back) in zip(sent[name], back[name], strict=True):
                flags[f"{flag}->{flag_back}"] += 1
                if flag and flag_back:
                    moved += max(abs(column - column_back), abs(row - row_back)) * SIDE > FARTHEST_MOVE
    is_same = not missing and not moved and set(flags) <= {"0->0", "1->1", "2->2"}
    this.remember(verified=dict(ok=is_same, flags=dict(flags), moved=moved, missing=missing))
    print(this.state["verified"])
    if not is_same:
        stop("the labels did not come back as sent")


def address(this: Round) -> str:
    """Where the trainings of this version are."""
    return f"{this.rfapi.API_URL}/{WORKSPACE}/{this.project}/{this.state['version']}/v2/trainings"


def train(this: Round) -> None:
    """Start one training with c's request. Spends credits."""
    trainings = this.state.get("trainings", [])
    if not (this.state.get("verified") or {}).get("ok") or len(trainings) >= MOST_TRAININGS:
        stop("verify first, or enough were started")
    if this.state.get("asked"):
        stop("a training was asked for and no answer came; look in the project before asking again")
    this.remember(asked=now())
    answer = requests.post(address(this), params=dict(api_key=this.key), json=TRAINING_REQUEST, timeout=300)
    print(answer.status_code, answer.text[:600])
    this.remember(asked=None)
    if answer.status_code >= 300:
        stop("refused")
    this.remember(trainings=[*trainings, dict(id=answer.json()["trainingId"], started=now())])


def watch(this: Round, hours: str = "2") -> None:
    """Look every two minutes until all trainings ended; then keep the model's name."""
    until, said = time.time() + 3600 * float(hours), {}
    while time.time() < until:
        this.state = this.stored()      # another training may have been started
        for training in this.state["trainings"]:
            if training.get("status") in ENDED:
                continue
            answer = requests.get(address(this) + "/get", timeout=120, params=dict(
                api_key=this.key, trainingId=training["id"], includeEpochs="true"))
            if answer.status_code != 200:
                print(now(), "no answer:", answer.status_code, flush=True)
                continue
            about = answer.json()
            places.write(WORK / f"training_{training['id']}.json", about)
            line = about["status"], {stage: one.get("status") for stage, one in (about.get("stages") or {}).items()}
            if said.get(training["id"]) != line:
                print(now(), this.attempt, training["id"], *line, str(about.get("exception") or "")[:300], flush=True)
            said[training["id"]] = line
            if about["status"] in ENDED:
                models = about.get("models") or [{}]
                training |= dict(status=about["status"], ended=now(), model=models[0].get("modelId"))
                this.remember(trainings=this.state["trainings"])
        if all(training.get("status") in ENDED for training in this.state["trainings"]):
            print("all ended", self_report(this))
            return
        time.sleep(120)


def self_report(this: Round) -> list[dict[str, Any]]:
    """The trainings as stored."""
    return this.state["trainings"]


STEPS: dict[str, Callable[..., None]] = dict(upload=upload, generate=generate, verify=verify, train=train, watch=watch)

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in SETS or sys.argv[2] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[2]](Round(sys.argv[1]), *sys.argv[3:])
