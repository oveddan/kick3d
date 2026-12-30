"""Scores the stored answers of the model (C) like the other methods. Asks nothing.

    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/score_model.py
"""
import copy
import json

import numpy as np

import methods
from ask_model import RESULTS, choose, frames_of
from score_one_view import score, write
from sources import boxes_in_answers, live_stretches, long_stretches


def main() -> None:
    boxes = boxes_in_answers()
    views = {(each.clip, each.shot): each for each in choose(live_stretches(boxes)[0], long_stretches(boxes)[0])}
    rows, pictures = [], []
    for line in open(RESULTS / "model_answers.jsonl"):
        kept = json.loads(line)
        asked = copy.copy(views[kept["clip"], kept["shot"]])
        asked.sightings = frames_of(asked)
        if [each.frame for each in asked.sightings] != kept["frames"]:
            raise SystemExit("the frames chosen now are not those that were asked: %s %d" % (kept["clip"], kept["shot"]))
        places = np.array([place or [np.nan] * 3 for place in kept["places"]], float)
        known = np.isfinite(places).all(axis=1)
        times = np.array([each.seconds for each in asked.sightings])
        answer = methods.Answer(places if known.any() else None, methods.start_velocity(times[known], places[known]) if known.sum() > 2 else None,
                                None if known.any() else "no places given")
        more = dict(round=kept["round"], places_given=int(known.sum()))
        row, of_row = score(asked, "C model, " + kept["prompt"], answer, more)
        rows.append(row)
        pictures += [dict(picture, round=kept["round"]) for picture in of_row]
    write("model_stretches.jsonl", rows)
    write("model_pictures.jsonl", pictures)
    print(len(rows), "answers,", len(pictures), "places")


if __name__ == "__main__":
    main()
