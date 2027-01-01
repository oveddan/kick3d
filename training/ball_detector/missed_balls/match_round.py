"""The training without spare balls, in a project of its own. Two commands, each safe to run again: what is done is skipped.

    export KICK3D_DATA=... KICK3D_KEYHELPER=http://127.0.0.1:8798
    python -B match_round.py start [--dry-run] [--from-coco] [--fresh-project]
        judges the older scoring labels, uploads the older pictures and this round's (build.py match) to a new private
        project, makes a version, checks it, starts the training. Ids go to run.json, under "match"
    python -B match_round.py finish [--dry-run] [--minutes 600]
        watches the training, then scores versions 2 and 3 and the new model (score_round.py)

Python: the one with the `roboflow` SDK (training/exp_unlabelled). A dry run makes no call and changes no file. Without the key
helper both commands stop at once. Nothing on Roboflow is deleted, and the older project is not touched.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

import calls
import judge
import roboflow_round as rounds
from guard import Rules, reason_to_leave_out, rules_from
from places import CLIPS, DATA, HERE, WORK, read, write

NAME = "kick-pose-v9-ball-match-2"
# Roboflow: projects of one annotation group share the labels of the pictures they have in common. The older ball projects are
# of the group "ball". In that group a picture they hold keeps their boxes, or overwriting changes the boxes in them too.
ANNOTATION_GROUP = "match-ball"
SET_ASIDE = "match_shared_labels"  # where run.json keeps the record of the first project, which is of the group "ball"
SPLITS = ("train", "valid", "test")
TARGET = rounds.Target(NAME, "match", dict.fromkeys(SPLITS, 0))
OLDER = DATA / "training/ball_detector"
APART = 5  # frames between a training picture and a held-out one
OLDER_NAMES = {"yfb": "bellingham", "rnvd": "debruyne", "pfof": "vinicius"}


class Part(NamedTuple):
    """Pictures in COCO form with the manifest that says what they must be."""

    folder: Path
    files: dict[str, list[str]]  # {split: picture names}
    sha256: dict[str, str]  # {split: of the labels}


class Source(NamedTuple):
    """Where a picture was cut from."""

    clip: str
    video: str
    frame: int


# ---- what is uploaded
def parts() -> dict[str, Part]:
    older, new = read(OLDER / "manifest.json")["folds"]["all"], read(HERE / "manifest_match.json")
    return {"older": Part(OLDER / "work/data/all", older["files"], older["sha256"]),
            "this round": Part(WORK / "data_match", new["files"], new["sha256"])}


def source_of(name: str, older_labels: dict[str, dict[str, Any]]) -> Source:
    """This round's pictures carry clip and frame in their name; the older ones are looked up."""
    if found := re.fullmatch(r"mb_(\w+)_(\d{5})__\w+\.jpg", name):
        return Source(found[1], CLIPS[found[1]], int(found[2]))
    label = older_labels[re.sub(r"(__\w+)?\.jpg$", "", name.removeprefix("copy_"))]
    return Source(OLDER_NAMES.get(label["clip"], label["clip"]), label["video"], label["frame"])


def refusals(sources: dict[str, Source], rules: Rules, held_out: list[tuple[str, int]]) -> dict[str, str]:
    """{picture: why it must not be uploaded}: the guard's rules, and this round's own test pictures."""
    found = {}
    for name, source in sources.items():
        video = source.video.split("video/")[-1]
        if reason := reason_to_leave_out(source.video, source.frame, rules):
            found[name] = reason
        elif any(video == other and abs(source.frame - frame) < APART for other, frame in held_out):
            found[name] = "next to this round's test set"
    return found


def check_part(title: str, part: Part) -> None:
    for split, names in part.files.items():
        folder = part.folder / split
        labels = folder / "_annotations.coco.json"
        if not labels.exists():
            rounds.stop("no pictures of %s, %s: run build.py match first" % (title, split))
        if hashlib.sha256(labels.read_bytes()).hexdigest() != part.sha256[split]:
            rounds.stop("the labels of %s, %s, are not what was built" % (title, split))
        if sorted(file.name for file in folder.glob("*.jpg")) != sorted(names):
            rounds.stop("the pictures of %s, %s, are not what was built" % (title, split))


def checked_sources() -> dict[str, dict[str, Source]]:
    """{part: {picture: where from}}, each picture asked of the guard. Stops at the first set with a refusal."""
    older_labels = {label["id"]: label for label in read(OLDER / "work/labels.json")}
    held_out = [(row["video"], row["frame"]) for row in read(HERE / "held_out.json")]
    rules, found, refused = rules_from(), {}, {}
    for title, part in parts().items():
        check_part(title, part)
        found[title] = {name: source_of(name, older_labels) for names in part.files.values() for name in names}
        refused |= refusals(found[title], rules, held_out)
    if refused:
        rounds.stop("the guard refuses %d pictures: %s. First: %s" % (
            len(refused), dict(Counter(refused.values())), sorted(refused)[:3]))
    return found


def merged(cocos: list[dict[str, Any]]) -> dict[str, Any]:
    """Several COCO files as one, numbered afresh."""
    result: dict[str, Any] = dict(images=[], annotations=[], categories=[dict(id=0, name="ball", supercategory="none")])
    for coco in cocos:
        ball_ids = {category["id"] for category in coco["categories"] if category["name"] == "ball"}
        new_ids = {}
        for image in coco["images"]:
            new_ids[image["id"]] = len(result["images"])
            result["images"].append(dict(image, id=new_ids[image["id"]]))
        for box in coco["annotations"]:
            if box["category_id"] not in ball_ids:
                raise ValueError("a box that is not of a ball: %s" % json.dumps(box))
            result["annotations"].append(dict(box, id=len(result["annotations"]), image_id=new_ids[box["image_id"]],
                                              category_id=0))
    names = [image["file_name"] for image in result["images"]]
    if len(set(names)) != len(names):
        raise ValueError("two pictures of one name")
    return result


def labels_by_split() -> dict[str, dict[str, Any]]:
    return {split: merged([read(part.folder / split / "_annotations.coco.json")
                           for part in parts().values() if split in part.files]) for split in SPLITS}


# ---- the steps
def target() -> rounds.Target:
    """The project by the id Roboflow gave it, once it is there."""
    return TARGET._replace(project=rounds.state(TARGET).get("project", NAME))


def shares_labels(record: dict[str, Any]) -> bool:
    """Whether the project on record is of another annotation group than this set's own."""
    return "project" in record and record.get("annotation_group") != ANNOTATION_GROUP


def leave_shared_project(fresh_project: bool) -> None:
    """Sets the record of a project that shares its labels aside, if asked to. Nothing changes on Roboflow."""
    record = rounds.state(TARGET)
    if not shares_labels(record):
        return
    if not fresh_project:
        rounds.stop("%s shares its labels with the older ball projects, so this set's boxes cannot be put there without "
                    "changing theirs. --fresh-project makes %s, with labels of its own" % (record["project"], NAME))
    if "training" in record or "training_asked" in record or SET_ASIDE in rounds.state():
        rounds.stop("the record of %s cannot be set aside: a training or an earlier record is there" % record["project"])
    everything = {name: value for name, value in rounds.state().items() if name != TARGET.section}
    write(rounds.RUN, dict(everything, **{SET_ASIDE: record}))


def upload_landed(record: dict[str, Any], many: int) -> bool:
    """Every picture taken, and every one with its labels: put on now, or there from an earlier try (a duplicate)."""
    taken, already_there = record.get("uploaded", 0) + record.get("duplicates", 0), record.get("duplicates", 0)
    return (record.get("status") == "completed" and taken == many and not record.get("failedChunks")
            and record.get("annotated", 0) + already_there >= many)


def judge_older_labels() -> None:
    """The judge on the older scoring pictures' balls, which it never saw. Pictures only go to the model, never to a project."""
    import cv2
    import score_round
    for case in score_round.cases_before({}):
        file = judge.OLDER_FRAMES / (case.name + ".png")
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(file), case.picture())
    judge.judge_all(older_rows(score_round.cases_before({})))


def older_rows(cases: list[Any]) -> list[dict[str, Any]]:
    return [dict(id=case.name, clip=case.row, group=judge.OLDER_SCORING, box=[round(float(value), 1) for value in box])
            for case in cases for box in case.matches]


def create_project(workspace: Any) -> None:
    if "project" in rounds.state(TARGET):
        return
    if any(NAME in (project.get("name"), project["id"].split("/")[-1]) for project in workspace.project_list):
        rounds.stop("%s exists already, and run.json does not know it. Nothing was sent to it" % NAME)
    if any(project.get("annotation") == ANNOTATION_GROUP for project in workspace.project_list):
        rounds.stop("another project has the annotation group %s already, and would share its labels" % ANNOTATION_GROUP)
    project = workspace.create_project(NAME, "object-detection", "Private", ANNOTATION_GROUP)
    rounds.remember(TARGET, project=project.id.split("/")[-1], annotation_group=ANNOTATION_GROUP)
    if project.public or project.type != "object-detection":
        rounds.remember(TARGET, not_private=True)
    print("created", project.id)


def upload(workspace: Any) -> None:
    checked_sources()
    now, many = rounds.state(TARGET), sum(len(names) for part in parts().values() for names in part.files.values())
    if now.get("not_private"):
        rounds.stop("the new project is not a private detection project. Nothing was sent to it")
    if upload_landed(now.get("upload", {}), many):
        return
    with tempfile.TemporaryDirectory(prefix="ball-match-") as folder:
        for split, labels in labels_by_split().items():
            (Path(folder) / split).mkdir()
            write(Path(folder) / split / "_annotations.coco.json", labels)
            for part in parts().values():
                for name in part.files.get(split, []):
                    shutil.copy(part.folder / split / name, Path(folder) / split)
        answer = workspace.upload_dataset(
            folder, target().project, project_license="Private", project_type="object-detection", use_zip_upload=True,
            annotation_overwrite=False, batch_name=NAME, tags=[NAME])
    result = answer.get("result") or {}
    record = dict({name: value for name, value in result.items() if not isinstance(value, (list, dict))},
                  status=answer.get("status"), sent=many)
    complete = upload_landed(record, many)
    rounds.remember(TARGET, upload=dict(record, complete=complete))
    print(json.dumps(answer)[:900])
    if not complete:
        rounds.stop("of %d pictures %d were taken, %d of them were there before, and %d got their labels. First label error: %s" % (
            many, record.get("uploaded", 0) + record.get("duplicates", 0), record.get("duplicates", 0),
            record.get("annotated", 0), json.dumps((result.get("annotationErrors") or ["none"])[0])[:300]))


def start(from_coco: bool, fresh_project: bool = False) -> None:
    checked_sources()  # before the first call
    leave_shared_project(fresh_project)
    judge_older_labels()
    calls.count_for_match()
    with rounds.counted_calls():
        rfapi, key, workspace = rounds.connect()
        create_project(workspace)
        upload(workspace)
        if "version" not in rounds.state(TARGET):
            rounds.wait_for_dataset(rfapi, key, target(), {
                split: len(labels["images"]) for split, labels in labels_by_split().items()})
            rounds.generate(rfapi, key, workspace, target())
        elif "about" not in rounds.state(TARGET):
            rounds.wait_for_version(rfapi, key, target())
        if not rounds.state(TARGET).get("verified"):
            rounds.verify(rfapi, key, workspace, target(),
                          {split: rounds.places_of(labels) for split, labels in labels_by_split().items()})
        if "training" in rounds.state(TARGET):
            print("the training was started already:", rounds.state(TARGET)["training"]["trainingId"])
        else:
            rounds.train(rfapi, key, workspace, target(), from_coco)


def finish(minutes: float) -> None:
    training = rounds.state(TARGET).get("training")
    if not training:
        rounds.stop("no training was started yet: run match_round.py start")
    if training.get("status") not in rounds.ENDED:
        calls.count_for_match()
        with rounds.counted_calls():
            rounds.watch(*rounds.connect(), str(minutes), target())
        training = rounds.state(TARGET)["training"]
    if training["status"] != "finished" or not training.get("models"):
        rounds.stop("the training is %s, so there is nothing to score. Run this command again to go on" % training["status"])
    subprocess.run([sys.executable, "-B", str(HERE / "score_round.py"), "old", "new", "match"], check=True)


# ---- the dry runs
def describe_start(from_coco: bool, fresh_project: bool = False) -> None:
    import score_round
    now = rounds.state(TARGET)
    stays = shares_labels(now) and not fresh_project
    if shares_labels(now):
        print("%s shares its labels with the older ball projects. %s\n" % (now["project"], (
            "start STOPS here, before any call; what follows needs --fresh-project" if stays else "Its record is set aside")))
        now = {}
    answered = judge.answers_so_far()
    rows = [dict(row, prompt=judge.PROMPT_NAME) for row in older_rows(score_round.cases_before({}))]
    waiting = Counter(row["clip"] for row in rows if judge.key_of(row) not in answered)
    print("DRY RUN: no call is made and nothing is written.\n")
    print("1. Judge the older scoring labels: %d calls" % sum(waiting.values()))
    for clip, many in waiting.items():
        print("   %-36s %4d" % (clip, many))
    sources = checked_sources()
    print("\n2. Upload to %s/%s, a new private project%s" % (
        rounds.WORKSPACE, NAME, ": exists, by this command" if "project" in now else ""))
    print("   %-20s %8s %12s" % ("pictures by clip", "older", "this round"))
    counts = {title: Counter(source.clip for source in by_name.values()) for title, by_name in sources.items()}
    for clip in sorted(set().union(*counts.values())):
        print("   %-20s %8d %12d" % (clip, counts["older"][clip], counts["this round"][clip]))
    print("   %-20s %8d %12d" % ("all", *(sum(count.values()) for count in counts.values())))
    for split, labels in labels_by_split().items():
        print("   %-5s %5d pictures, %5d boxes" % (split, len(labels["images"]), len(labels["annotations"])))
    print("   guard: %d pictures asked, 0 refused" % sum(map(len, sources.values())))
    print("\n3. Once the dataset holds all of them: one version, %d x %d, no added copies, then check every box in it" % (rounds.SIDE, rounds.SIDE))
    print("4. One training: %s, %d epochs, from %s%s" % (
        rounds.MODEL_TYPE, rounds.EPOCHS, rounds.CHECKPOINT,
        ", or from COCO if that is refused" if from_coco else ". If that is refused, stop"))
    many = sum(map(len, sources.values()))
    done = [step for step in ("project", "upload", "version", "verified", "training")
            if step in now and (step != "upload" or upload_landed(now["upload"], many))]
    print("\nDone already:", ", ".join(done) or "nothing")


def describe_finish() -> None:
    import score_round
    training, known = rounds.state(TARGET).get("training"), score_round.models()
    cases = score_round.all_cases()
    print("DRY RUN: no call is made and nothing is written.\n\n1. Watch the training:",
          "%s, %s" % (training["trainingId"], training["status"]) if training else "none was started yet")
    print("2. Score %d crops with each model, match balls apart from spare ones" % len(cases))
    for tag, title in (("old", "version 2"), ("new", "version 3"), ("match", "without spare balls")):
        waiting = sum(not score_round.is_stored(tag, known[tag], case) for case in cases) if tag in known else len(cases)
        print("   %-20s %-48s %4d calls" % (title, known.get(tag, "known when the training has ended"), waiting))


def need_helper() -> None:
    if not judge.client.available("roboflow"):
        rounds.stop("the key helper does not answer with the Roboflow key at $%s (%s). Nothing was sent. Start it, or add "
                    "--dry-run" % (judge.client.ENV, judge.client._base() or "not set"))


def main(words: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("start", "finish"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from-coco", action="store_true", help="start: allowed if version 2's model is refused as the start")
    parser.add_argument("--fresh-project", action="store_true",
                        help="start: leave a project that shares its labels with the older ones, and make %s" % NAME)
    parser.add_argument("--minutes", type=float, default=600, help="finish: how long to watch")
    given = parser.parse_args(words)
    if not given.dry_run:
        need_helper()
    if given.command == "start":
        (describe_start if given.dry_run else start)(given.from_coco, given.fresh_project)
    elif given.dry_run:
        describe_finish()
    else:
        finish(given.minutes)


if __name__ == "__main__":
    main()
