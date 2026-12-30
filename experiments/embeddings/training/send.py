"""Send the added pictures to the hosting platform, make both dataset versions, and train.

From the project root, one step after the other (each is done once; the ids are kept in
platform_state.json):
    export KICK3D_KEYHELPER=http://127.0.0.1:8796
    PYTHON="training/exp_unlabelled/.venv/bin/python -B"
    $PYTHON experiments/embeddings/training/send.py check       # offline: what would be sent
    $PYTHON experiments/embeddings/training/send.py upload
    $PYTHON experiments/embeddings/training/send.py generate
    $PYTHON experiments/embeddings/training/send.py verify      # every label came back as it was sent
    $PYTHON experiments/embeddings/training/send.py train
    $PYTHON experiments/embeddings/training/send.py watch       # until both have ended

Everything goes into the existing private project of training c, under tags of its own. Nothing
there is changed or deleted. A version holds training c's pictures and those of its own batches,
by leaving out every other tag. Keys stay in the key helper.
"""
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# These are scripts in other folders, not an installed package.
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "training/pose_finetunes/v2"), str(ROOT / "training/exp_unlabelled")]
from shared import SPLITS, dump, load, sdk  # noqa: E402

WORKSPACE = "3d-sports"
PROJECT = "kick-pose-v10"
STATE_FILE = HERE / "platform_state.json"
UPLOAD = HERE / "out/upload"
JOINED = HERE / "out/joined"        # the labels each version must hold, to compare with
TRAINING_C = ROOT / "training/pose_finetunes/v10/work/c/data"

# Which batches of choose_sets.py make up each set, besides training c.
BATCHES_OF_SET = {"chosen": ["both", "chosen"], "random": ["both", "random"]}
BATCHES = ["both", "chosen", "random"]
# Tags of the project's other pictures: runs a and b, d, the turned and mirrored copies.
OTHER_TAGS = ["kick-pose-v10", "kick-pose-v10d", "kick-pose-v10r", "kick-pose-v10m",
              "kick-pose-v10rm",
              # the first try of this experiment, with another trust check; never trained on
              "kick-pose-v10-pose-embedding-both", "kick-pose-v10-pose-embedding-chosen",
              "kick-pose-v10-pose-embedding-random"]
LEFT_OUT = False                    # what the platform calls a tag that a version must not have

ENDED = ("finished", "failed", "stopped", "cancelled", "canceled", "error")
SECONDS_BETWEEN_LOOKS = 10          # while a version is made
SECONDS_BETWEEN_TRAINING_LOOKS = 180
MOST_LOOKS = 360

State = dict[str, Any]              # platform_state.json


def main() -> None:
    """Run the step named on the command line."""
    steps = dict(check=check, upload=upload, generate=generate, verify=verify, train=train,
                 watch=watch)
    steps[sys.argv[1]]()


# ---- what is common to the steps
def earlier_upload_code() -> ModuleType:
    """training/pose_finetunes/v2/rf.py: the settings and the label comparison of every earlier upload."""
    spec = importlib.util.spec_from_file_location("earlier_upload", ROOT / "training/pose_finetunes/v2/rf.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.NAMES = load(ROOT / "training/pose_finetunes/v10/manifest_c.json")["joints"]
    return module


@cache
def platform() -> tuple[ModuleType, ModuleType, str]:
    """The platform's library, its low-level calls, and a placeholder for the key; loaded once."""
    return sdk()


def tag_of(batch: str) -> str:
    """The tag, and the name, of one uploaded batch."""
    return f"{PROJECT}-pose-embedding-2-{batch}"


def stored_state() -> State:
    """What was done so far."""
    return load(STATE_FILE) if STATE_FILE.is_file() else {}


def remember(**facts: Any) -> None:
    """Add to platform_state.json."""
    dump(STATE_FILE, stored_state() | facts)


def labels_in(folder: Path) -> dict[str, Any]:
    """The label file of one split."""
    return load(folder / "_annotations.coco.json")


def request(method: str, path: str, body: dict[str, Any] | None = None,
            **parameters: str) -> dict[str, Any]:
    """One call about the project, through the key helper; stops with the refusal if refused."""
    _, rfapi, placeholder_key = platform()
    address = f"{rfapi.API_URL}/{WORKSPACE}/{PROJECT}{path}"
    answer = requests.request(method, address, params=dict(api_key=placeholder_key, **parameters),
                              json=body, timeout=300)
    if not answer.ok:
        raise SystemExit(f"STOP: {method} {path} refused: {answer.status_code} {answer.text[:300]}")
    return answer.json()


# ---- check
def check() -> None:
    """Print what would be sent, and stop if it is not what choose_sets.py describes."""
    summary = load(HERE / "sets.json")
    for batch in BATCHES:
        names = {image["file_name"] for image in labels_in(UPLOAD / batch / "train")["images"]}
        on_disk = {path.name for path in (UPLOAD / batch / "train").glob("*.jpg")}
        assert names == on_disk and len(names) == summary["batches"][batch], batch
        # choose_sets.py asserts this by frame and by content; the names are the last look
        assert not any(held in name for name in names for held in ("yamal", "pfof", "front"))
        print(f"{tag_of(batch)}: {len(names)} pictures")
    for name in BATCHES_OF_SET:
        print(f"{name}: a version must hold {expected_counts(name)}")


def expected_counts(set_name: str) -> dict[str, int]:
    """{split: pictures} of one version."""
    counts = {split: len(labels_in(TRAINING_C / split)["images"]) for split in SPLITS}
    for batch in BATCHES_OF_SET[set_name]:
        counts["train"] += len(labels_in(UPLOAD / batch / "train")["images"])
    return counts


# ---- upload
def upload() -> None:
    """Send the three batches, each once, under its own tag."""
    check()
    roboflow, _, placeholder_key = platform()
    workspace = roboflow.Roboflow(api_key=placeholder_key).workspace()
    project = workspace.project(PROJECT)
    assert workspace.url == WORKSPACE and not project.public
    for batch in BATCHES:
        if batch not in stored_state().get("uploaded", {}):
            upload_batch(workspace, batch)


def upload_batch(workspace: Any, batch: str) -> None:
    """Send one batch; stop unless every picture and label was taken."""
    wanted = len(labels_in(UPLOAD / batch / "train")["images"])
    answer = workspace.upload_dataset(
        str(UPLOAD / batch), PROJECT, project_license="Private",
        project_type="keypoint-detection", use_zip_upload=True, annotation_overwrite=False,
        batch_name=tag_of(batch), tags=[tag_of(batch)])
    result = answer.get("result") or {}
    counts = {key: result.get(key) for key in ("uploaded", "duplicates", "annotated")}
    print(batch, answer.get("status"), counts)
    if counts != dict(uploaded=wanted, duplicates=0, annotated=wanted):
        raise SystemExit(f"STOP: wanted {wanted}: {json.dumps(result)[:600]}")
    remember(uploaded=stored_state().get("uploaded", {}) | {batch: wanted})


# ---- generate
def generate() -> None:
    """Make a version for each set, with training c's preprocessing and no augmentation."""
    roboflow, _, placeholder_key = platform()
    project = roboflow.Roboflow(api_key=placeholder_key).workspace().project(PROJECT)
    for name in BATCHES_OF_SET:
        versions = stored_state().get("versions", {})
        if name not in versions:
            version = str(project.generate_version(settings=version_settings(name)))
            remember(versions=versions | {name: version})
        wait_for_version(name)


def version_settings(set_name: str) -> dict[str, Any]:
    """The settings of every earlier version, with the tags that this one leaves out."""
    settings = earlier_upload_code().SETTINGS
    other_batches = [tag_of(batch) for batch in BATCHES if batch not in BATCHES_OF_SET[set_name]]
    tags = {tag: LEFT_OUT for tag in OTHER_TAGS + other_batches}
    return settings | {"preprocessing": settings["preprocessing"] | {"filter-tags": tags}}


def wait_for_version(set_name: str) -> None:
    """Until the version is made; stop if it holds other counts than it must."""
    number = stored_state()["versions"][set_name]
    for _ in range(MOST_LOOKS):
        version = request("GET", f"/{number}")["version"]
        if version.get("images") and not version.get("generating"):
            break
        time.sleep(SECONDS_BETWEEN_LOOKS)
    print(set_name, "version", number, version["splits"], version["preprocessing"],
          version["augmentation"])
    if version["splits"] != expected_counts(set_name):
        raise SystemExit(f"STOP: wanted {expected_counts(set_name)}")


# ---- verify
def verify() -> None:
    """Export both versions and compare each label with the one that was sent."""
    roboflow, rfapi, placeholder_key = platform()
    workspace = roboflow.Roboflow(api_key=placeholder_key).workspace()
    comparing = earlier_upload_code()
    for name in BATCHES_OF_SET:
        write_joined_labels(name)
        comparing.DATA = JOINED / name
        comparing.STATE = HERE / f"out/verified_{name}.json"
        version = dict(project=PROJECT, version=stored_state()["versions"][name])
        comparing.verify(rfapi, placeholder_key, workspace, version)
        remember(verified=stored_state().get("verified", []) + [name])


def write_joined_labels(set_name: str) -> None:
    """The label files of training c with those of the set's batches, numbered as one."""
    for split in SPLITS:
        joined = labels_in(TRAINING_C / split)
        if split == "train":
            for batch in BATCHES_OF_SET[set_name]:
                append_labels(joined, labels_in(UPLOAD / batch / "train"))
        folder = JOINED / set_name / split
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "_annotations.coco.json").write_text(json.dumps(joined))


def append_labels(joined: dict[str, Any], added: dict[str, Any]) -> None:
    """Add pictures and labels to `joined`, with numbers that follow its own."""
    first_free = 1 + max(row["id"] for row in joined["images"] + joined["annotations"])
    joined["images"] += [image | {"id": first_free + image["id"]} for image in added["images"]]
    joined["annotations"] += [
        label | {"id": first_free + label["id"], "image_id": first_free + label["image_id"]}
        for label in added["annotations"]
    ]


# ---- train
def train() -> None:
    """Start one training for each set, with the very request that started training c."""
    body = load(ROOT / "training/pose_finetunes/v7/run.json")["request"]["body"]
    assert body == load(ROOT / "training/pose_finetunes/v10/work/c/start_c.json")["body"]
    for name in BATCHES_OF_SET:
        trainings = stored_state().get("trainings", {})
        if name in trainings:
            continue
        if name not in stored_state().get("verified", []):
            raise SystemExit(f"STOP: verify {name} first")
        version = stored_state()["versions"][name]
        answer = request("POST", f"/{version}/v2/trainings", body)
        print(name, answer)
        remember(trainings=trainings | {name: dict(
            version=version, id=answer["trainingId"],
            started=datetime.now(timezone.utc).isoformat(timespec="seconds"))})


def watch() -> None:
    """Look every few minutes until both have ended, and keep the ids of the trained models."""
    while True:
        statuses = [look_at_training(name) for name in stored_state()["trainings"]]
        if all(status in ENDED for status in statuses):
            return
        time.sleep(SECONDS_BETWEEN_TRAINING_LOOKS)


def look_at_training(set_name: str) -> str:
    """Store what the platform says of one training; its status."""
    training = stored_state()["trainings"][set_name]
    path = f"/{training['version']}/v2/trainings/get"
    record = request("GET", path, trainingId=training["id"], includeEpochs="true")
    dump(HERE / f"out/training_{set_name}.json", record)
    models = [model["modelId"] for model in record.get("models") or []]
    remember(models=stored_state().get("models", {}) | {set_name: models})
    stages = {stage: row.get("status") for stage, row in (record.get("stages") or {}).items()}
    print(time.strftime("%H:%M:%S"), set_name, record["status"], stages, models, flush=True)
    return record["status"]


if __name__ == "__main__":
    main()
