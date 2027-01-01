"""Version 2's model against this round's two, on the same crops: one row a clip.

    KICK3D_KEYHELPER=http://127.0.0.1:8798 python -B training/ball_detector/missed_balls/score_round.py [old] [new] [match]
        -> scores.json and the table. Without a name: every model there is; `match` is the one of match_round.py. Answers are kept, so nothing is asked twice.

Python: the one with the `roboflow` SDK (training/exp_unlabelled). Two sets of pictures:
  before    the truth ../score.py had already. Lamine Yamal's clip and Pulisic's front view were never trained on. Pulisic's
            other views and the pictures at contact of the other clips are close to, or in, the training pictures.
  held out  held_out.json, this round's own test pictures, never uploaded.

Before: a picture counts as found when the model's surest ball is within 30 pixels of the true one, or 0.4 of a ball for a
big one (../score.py's rule), as missed when nothing is above the cut-off, and as wrong when the surest is elsewhere.
Held out, `tables`: every ball that passed the check is a case with its own crop, since a picture often has a spare ball by the
boards beside the match ball. Found when any find is on it; wrong when it is not found and the surest is on no known ball.

`match_and_spare_apart` is the score that counts: the pipeline wants the match ball and takes the surest find for it. One case
for each match ball, by what the surest find is on; the crops that hold no match ball are counted beside it. split_score.py
counts and kinds.py says which ball is which. `tables` are the older numbers, where a spare ball counts as a ball.
"""
import base64
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import calls
from kinds import MATCH, SPARE, SPARES_UNBOXED, Kinds, kind_of, older_kinds, place, round_kinds
from places import CLIP_OF_VIDEO, CODE, DATA, FRAMES, HERE, WORK, read, write
from split_score import Box, Case, in_crop, pictures_with_both, split_table, split_verdict

sys.path[:0] = [str(CODE / "training/exp_unlabelled"), str(DATA / "training/ball_detector")]
import score  # noqa: E402  the older scoring, with its data beside it
from shared import sdk  # noqa: E402

RUN = HERE / "run.json"
SCORES = HERE / "scores.json"
CUTS = (0.5, 0.3)  # alone, and as the first step of the pipeline
OLDER_CLIPS = {"yamal": "yamal (never trained on)", "seriea": "seriea at contact", "rnvd": "debruyne at contact",
               "yfb": "bellingham at contact", "pfof": "vinicius at contact", "ronaldo": "ronaldo at contact"}

def models() -> dict[str, str]:
    """{old, new, match: the address of a hosted model}. A new one is known once its training has ended."""
    found = dict(old="3d-sports/kick-pose-v9-ball-2-rfdetr-small-t1")
    for tag, records in (("new", read(RUN)), ("match", read(RUN).get("match") or {})):
        for model in (records.get("training") or {}).get("models") or []:
            name = model if isinstance(model, str) else model.get("id") or model.get("modelId") or model.get("url")
            if name:
                found[tag] = name if name.startswith("3d-sports/") else "3d-sports/" + name
    return found


def cases_before(unboxed: dict[str, list[Box]], judged: Kinds | None = None) -> list[Case]:
    """`judged`: the judge's word on the older balls, for the table "as judged". Without it their older truth stands."""
    def kind(name: str, box: Box, older: str) -> str:
        return (judged or {}).get(place(name, box), older)
    cases = []
    for clip in ("yamal", "pulisic", "seriea", "rnvd", "yfb", "pfof", "ronaldo"):
        rows = [row for row in score.pictures(clip) if row["boxes"] and row["boxes"][0][0] is not None
                and (clip in score.FILES or row["contact"])]
        frames = score.grab(clip, rows) if clip in score.FILES else {}
        for row in rows:
            def picture(row: dict[str, Any] = row, frames: dict[int, np.ndarray] = frames) -> np.ndarray:
                if row["frame"] in frames:
                    return frames[row["frame"]]
                return cv2.imread(str(score.W / "frames" / (row["id"] + ".jpg")))
            title = "pulisic " + row["group"] + (" (never trained on)" if row["group"] == "front" else "") \
                if clip == "pulisic" else OLDER_CLIPS[clip]
            cases.append(Case("before", title, row["id"], "contact" if row["contact"] else "other", score.crop_of(row),
                              [box for box, older in row["boxes"] if older == "match"],
                              [box for box, older in row["boxes"] if older != "match" and box], picture,
                              matches=[box for box, older in row["boxes"] if kind(row["id"], box, older) == MATCH],
                              spares=[box for box, older in row["boxes"] if kind(row["id"], box, older) == SPARE] + unboxed.get(row["id"], [])))
    return cases


def cases_held_out(kinds: Kinds, unboxed: dict[str, list[Box]]) -> list[Case]:
    """A third of the picture's width, with the ball somewhere in the middle 60 %, as for Pulisic in ../score.py."""
    cases = []
    for row in read(HERE / "held_out.json"):
        def picture(name: str = row["id"]) -> np.ndarray:
            return cv2.imread(str(FRAMES / (name + ".png")))
        height, width = picture().shape[:2]
        side = width // 3
        for number, ball in enumerate(row["balls"] or [None], 1):
            name = row["id"] + ("" if number == 1 else "__ball%d" % number)
            chance = np.random.default_rng(zlib.crc32(name.encode()))
            box = ball or [width / 2, height / 2] * 2
            left, top = ((box[axis] + box[axis + 2]) / 2 + chance.uniform(-0.3, 0.3) * side - side / 2
                         for axis in (0, 1))
            crop = (int(np.clip(left, 0, width - side)), int(np.clip(top, 0, height - side)), side)
            balls = [(box, kind_of(kinds, row["id"], box)) for box in row["balls"]]
            cases.append(Case("held out", CLIP_OF_VIDEO[row["video"]], name, row["kind"], crop,
                              [box for box in row["balls"] if in_crop(box, crop)],
                              [box for box in row["ball_like"] if in_crop(box, crop)], picture, ball,
                              [box for box, kind in balls if kind == MATCH],
                              [box for box, kind in balls if kind == SPARE] + unboxed.get(row["id"], []),
                              kind_of(kinds, row["id"], ball) if ball else MATCH))
    return cases


@cache
def placeholder_key() -> str:
    """What the SDK takes for a key: the key helper holds the real one. Only asked for when a model has to be called."""
    return sdk()[2]


def hosted(what: str, model: str, body: bytes) -> dict[str, Any]:
    """One picture to a hosted model, by the SDK's address in the key helper, as in ../score.py. A refusal ends the run."""
    key = placeholder_key()
    import requests  # after the SDK, which sets the addresses
    for attempt in range(4):
        calls.count(what)
        try:
            answer = requests.post("%s/%s" % (os.environ["SERVERLESS_URL"], model), data=body, timeout=120,
                                   params=dict(api_key=key, confidence=5, overlap=50),
                                   headers={"Content-Type": "application/x-www-form-urlencoded"})
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if answer.status_code == 200:
            return answer.json()
        if 400 <= answer.status_code < 500:
            raise SystemExit("STOP: HTTP %d for %s: %s" % (answer.status_code, model, answer.text[:300]))
        time.sleep(5 * (attempt + 1))
    raise SystemExit("STOP: no answer from " + model)


def older_answer(case: Case) -> Path:
    return score.ANS / "all_crop" / (case.name + ".json")


def answer_file(model: str, case: Case) -> Path:
    return WORK / "answers" / model.split("/")[-1] / (case.name + ".json")


def is_stored(tag: str, model: str, case: Case) -> bool:
    return answer_file(model, case).exists() or tag == "old" and older_answer(case).exists()


def ask(tag: str, model: str, case: Case) -> list[dict[str, Any]]:
    """The balls the model finds, surest first. Version 2's older answers are used where there are any."""
    file, older = answer_file(model, case), older_answer(case)
    if tag == "old" and older.exists():
        return read(older)["balls"]
    if not file.exists():
        left, top, side = case.crop
        crop = case.picture()[top:top + side, left:left + side]
        body = base64.b64encode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        answer = hosted("score " + tag, model, body)
        balls = [dict(conf=round(one["confidence"], 3), box=[
            one["x"] - one["width"] / 2 + left, one["y"] - one["height"] / 2 + top,
            one["x"] + one["width"] / 2 + left, one["y"] + one["height"] / 2 + top]) for one in answer["predictions"]]
        write(file, sorted(balls, key=lambda ball: -ball["conf"]))
    return read(file)


def verdict(case: Case, balls: list[dict[str, Any]], cut: float) -> str:
    sure = [ball for ball in balls if ball["conf"] >= cut]
    if not case.truths:
        return "false alarm" if sure else "rightly silent"
    if not sure:
        return "missed"
    if case.target and any(score.hit(ball["box"], case.target) for ball in sure):
        return "found"
    if any(score.hit(sure[0]["box"], truth) for truth in case.truths):
        return "missed" if case.target else "found"
    return "wrong, ball-like" if any(score.hit(sure[0]["box"], other) for other in case.ball_like) else "wrong"


def print_split(title: str, rows: dict[str, dict[str, dict[str, int]]], tags: list[str]) -> None:
    print("\n%s: match ball found / missed / a spare taken instead / false find; crops with no match ball: spare or "
          "false find, of all" % title)
    for row, by_model in rows.items():
        cells = []
        for tag in tags:
            count = Counter(by_model[tag])
            fired = count["no match ball, took a spare"] + count["no match ball, false find"]
            cells.append("%s %3d / %2d / %2d / %2d; %2d of %2d" % (
                tag, count["found"], count["missed"], count["took a spare"], count["false find"], fired,
                fired + count["no match ball, silent"]))
        print("%-52s %s" % (row, "   ".join(cells)))


def table(verdicts: dict[str, dict[str, str]], cases: list[Case]) -> dict[str, dict[str, dict[str, int]]]:
    """{group / row: {model: {verdict: how many}}}, with a line for all and one for the pictures the old runs failed on."""
    counts: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for case in cases:
        rows = [case.row]
        if case.group == "held out":
            rows.append("ALL")
            rows += ["ALL that a stored run missed or got wrong"] if case.kind in ("missed", "wrong") else []
        for row in rows:
            for tag, given in verdicts.items():
                counts[case.group + " / " + row][tag][given[case.name]] += 1
    return counts


def all_cases() -> list[Case]:
    unboxed = read(SPARES_UNBOXED)
    return cases_before(unboxed) + cases_held_out(round_kinds(), unboxed)


def main() -> None:
    known = models()
    wanted = sys.argv[1:] or list(known)
    if missing := [tag for tag in wanted if tag not in known]:
        raise SystemExit("STOP: no model yet for %s. Its training has not ended" % missing)
    if "match" in wanted:
        calls.count_for_match()
    cases, unboxed, judged = all_cases(), read(SPARES_UNBOXED), older_kinds()
    # the same crops, by the judge's word alone: no corrections by eye, and the older pictures once it was asked about them
    as_judged = (cases_before(unboxed, judged) if judged else []) + cases_held_out(round_kinds(by_eye=False), unboxed)
    if judged:
        print("older balls the judge calls spare:", sum(kind == SPARE for kind in judged.values()), "of", len(judged))
    answers = {}
    for tag in wanted:
        ask(tag, known[tag], cases[-1])  # the first call loads the model
        with ThreadPoolExecutor(4) as pool:
            found = pool.map(lambda case, tag=tag: ask(tag, known[tag], case), cases)
            answers[tag] = dict(zip([case.name for case in cases], found))
    result = {}
    for cut in CUTS:
        result[str(cut)] = table({tag: {case.name: verdict(case, answers[tag][case.name], cut) for case in cases}
                                  for tag in wanted}, cases)
        print("\ncut-off %.1f: found / missed / wrong object (of these on something ball-like not checked)" % cut)
        for row, by_model in result[str(cut)].items():
            cells = []
            for tag in wanted:
                count = by_model[tag]
                like = count["wrong, ball-like"]
                cell = "%s %3d / %2d / %2d (%d)" % (tag, count["found"], count["missed"], count["wrong"] + like, like)
                silent = count["rightly silent"] + count["false alarm"]
                cells.append(cell + (" no ball: %d of %d silent" % (count["rightly silent"], silent) if silent else ""))
            print("%-52s %s" % (row, "   ".join(cells)))
    def split(cases: list[Case], cut: float) -> dict[str, dict[str, dict[str, int]]]:
        return split_table({tag: {case.name: split_verdict(case, answers[tag][case.name], cut) for case in cases}
                            for tag in wanted}, cases)
    for cut in CUTS:
        print_split("match and spare apart, cut-off %.1f" % cut, split(cases, cut), wanted)
    print_split("as judged, without the corrections by eye, cut-off %.1f" % CUTS[0], split(as_judged, CUTS[0]), wanted)
    both = {str(cut): {tag: pictures_with_both(cases, answers[tag], cut) for tag in wanted} for cut in CUTS}
    print("\npictures with a match ball and a spare one, what the surest find is on:")
    for cut, by_model in both.items():
        for tag, rows in by_model.items():
            print(cut, tag, rows["ALL"])
    write(SCORES, dict(models={tag: known[tag] for tag in wanted},
                       match_and_spare_apart={str(cut): split(cases, cut) for cut in CUTS},
                       match_and_spare_as_judged={str(cut): split(as_judged, cut) for cut in CUTS},
                       pictures_with_both_balls=both,
                       match_ball_not_found={tag: {case.name: given for case in cases if (given := split_verdict(
                           case, answers[tag][case.name], CUTS[0])) not in (None, "found", "no match ball, silent")}
                                             for tag in wanted},
                       tables=result,
                       misses={tag: sorted(case.name for case in cases if verdict(
                           case, answers[tag][case.name], CUTS[0]) not in ("found", "rightly silent"))
                               for tag in wanted}))


if __name__ == "__main__":
    main()
