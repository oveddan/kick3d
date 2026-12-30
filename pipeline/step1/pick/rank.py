"""Combine model answers and cheap measures into a ranked shortlist per video, and score it where the truth is known.

    pipeline/workflow/.venv/bin/python pipeline/step1/pick/rank.py [VIDEO_ID ...]
Reads out/<id>/labels_v2 (what each shot shows), consolidation/ (is it the main action) and refine/ (contact frame).
Writes out/<id>/shortlist.json and shortlist.jpg, and says whether the model did better or worse than the picture
measures alone. Built for recall: a shot is left out only on a confident "no" from the consolidation that the shot's own
description does not contradict; anything doubtful stays, ranked lower. Without model answers it ranks on the picture
measures alone (weak; says so in the file).
"""
import argparse
import json

from statistics import mean, median

from common import MAIN_KINDS, OUT, SHEETS, TESTSET, VIDEOS, inclusive_ranges, is_main, video_id_of, write_json
from label_shots import SHOT_PROMPT, mark

# truth given by hand before the test set existed: (start, end inclusive or None, contact frame)
KNOWN = {
    "pulisic-bicycle-kick": [(None, None, c) for c in (273, 2664, 3206, 3654, 3912)],
    "Nt8198a0acA": [(0, 506, 431), (947, 1227, 1176), (1228, 1513, 1458), (1514, 1933, 1732),
                    (2571, 2858, 2704), (2859, 3098, 2924), (3099, 3353, 3160)],
}
KIND_WEIGHT = {"live": 1.0, "replay_main_action": 1.0, "other_action": 0.3, "other": 0.25,
               "celebration": 0.1, "crowd_bench": 0.05, "graphic": 0.0}
KEEP = 0.3
# facts from the shot alone, used when there is no verdict on it
SHOT_WEIGHT = {"live_play": 1.0, "replay": 1.0, "other": 0.25, "celebration": 0.1, "crowd_bench": 0.05, "graphic": 0.0}
KICK_FLOOR = 0.35  # a rejected shot in which a kick is seen ranks no lower than this
SURE = 0.75
PICTURE_HIGH = 0.7


def measure_score(s):
    """0..1 from the picture alone: pitch in view, lines, not a flash of a shot."""
    return (0.55 * min(s["green"] / 0.5, 1.0) + 0.25 * min(s["line_length"] / 1.0, 1.0)
            + 0.20 * min(s["seconds"] / 3.0, 1.0))


def model_score(x):
    """x = {facts: the shot's own description, verdict: the consolidation's judgement or None}."""
    facts, verdict = x["facts"], x["verdict"]
    seen = facts["main_player_visible_fraction"]
    if not verdict:
        score = 0.45 * SHOT_WEIGHT[facts["kind"]] + 0.35 * facts["kick_visible"] + 0.20 * seen
        return facts["confidence"] * score + (1 - facts["confidence"]) * 0.5
    main = shows_main(verdict)
    score = 0.45 * KIND_WEIGHT[verdict["kind"]] + 0.35 * main + 0.20 * seen
    score = verdict["confidence"] * score + (1 - verdict["confidence"]) * 0.5  # unsure answers move to the middle
    return max(score, KICK_FLOOR) if facts["kick_visible"] and not main else score


def shows_main(verdict):
    return is_main(verdict["number"], verdict, verdict["main_shots"])


def confident_no(x, cheap):
    facts, verdict = x["facts"], x["verdict"]
    if not verdict or shows_main(verdict) or verdict["kind"] in MAIN_KINDS or verdict["confidence"] < SURE:
        return False
    # the one call that sees everything can be wrong: what was seen in the shot itself overrules it
    if facts["kick_visible"] or facts["contact_tile"] is not None:
        return False
    return not (cheap >= PICTURE_HIGH and facts["kind"] in ("live_play", "replay"))


def judge(shot, labels):
    """One row: score, keep, contact frame. labels = {model: {facts, verdict, refined}}."""
    cheap = measure_score(shot)
    row = {k: shot[k] for k in ("n", "start", "end", "seconds", "motion", "green", "line_count", "line_length")}
    row["measure_score"] = round(cheap, 3)
    row["models"] = labels
    if not labels:
        score, keep = cheap, not (shot["green"] < 0.12 or shot["seconds"] < 0.5) and cheap >= KEEP
        row.update(kind=None, shows_main_action=None, kick_visible=None, description=None, contact_frame=None, note=None)
    else:
        score = 0.85 * mean(model_score(x) for x in labels.values()) + 0.15 * cheap
        keep = not all(confident_no(x, cheap) for x in labels.values())  # any doubt from any model keeps the shot
        best = max(labels.values(), key=lambda x: (x["facts"]["contact_tile"] is not None,
                                                   x["verdict"]["confidence"] if x["verdict"] else 0))
        facts, verdict, tile = best["facts"], best["verdict"], best["facts"]["contact_tile"]
        frame = shot["tile_frames"][tile - 1] if tile else None
        if best.get("refined") and best["refined"].get("contact_frame") is not None:
            frame = best["refined"]["contact_frame"]
        rejected = verdict and not shows_main(verdict) and verdict["confidence"] >= SURE
        row.update(kind=verdict["kind"] if verdict else facts["kind"],
                   shows_main_action=shows_main(verdict) if verdict else None,
                   kick_visible=any(x["facts"]["kick_visible"] for x in labels.values()),
                   description=facts["description"], contact_frame=frame,
                   note="kept although rejected: the shot itself shows play or a kick" if rejected and keep else None)
    row.update(score=round(score, 3), in_shortlist=bool(keep))
    return row


def truth_for(video_id):
    """[(start|None, end|None, contact|None)] of the true main-action shots, and where it came from."""
    path = TESTSET / (video_id + ".json")
    if path.is_file():
        try:
            shots = inclusive_ranges(json.loads(path.read_text())["shots"])
            found = [(s["start"], s["end"], s.get("contact_frame")) for s in shots if s.get("kind") in MAIN_KINDS]
            return found, "step1/testset"  # may be empty: every candidate is then a false one
        except (ValueError, KeyError, TypeError) as error:
            print("cannot read %s (%s), using the built-in list" % (path, error))
    return KNOWN.get(video_id), "built-in known list"


def matches(row, item):
    """A detected shot shows a true shot if it holds its contact frame, or (no contact frame) mostly lies inside it."""
    start, end, contact = item
    if contact is not None:
        return row["start"] <= contact <= row["end"]
    overlap = min(row["end"], end) - max(row["start"], start) + 1
    return overlap > 0.5 * min(row["end"] - row["start"] + 1, end - start + 1)


def one_to_one(rows, truth):
    """{truth index: row index}, the largest matching in which a candidate answers for at most one true shot and back."""
    owner = {}  # row index -> truth index

    def assign(i, seen):
        for j, row in enumerate(rows):
            if j not in seen and matches(row, truth[i]):
                seen.add(j)
                if j not in owner or assign(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(truth)):
        assign(i, set())
    return {i: j for j, i in owner.items()}


def evaluate(rows, truth):
    kept = [r for r in rows if r["in_shortlist"]]
    pairs = one_to_one(kept, truth)
    hit = [truth[i] for i in pairs]
    # a candidate left over may still take a true shot that was not found, by lying mostly inside it (the strike itself was
    # missed, but it is not a candidate for something else). Anything further, fragments and repeats included, is false.
    used = set(pairs.values())
    for i, t in enumerate(truth):
        if i not in pairs and t[0] is not None:
            used.update([j for j, r in enumerate(kept) if j not in used and matches(r, (t[0], t[1], None))][:1])
    false = [r["n"] for j, r in enumerate(kept) if j not in used]
    errors = [{"shot": kept[j]["n"], "true": truth[i][2], "guess": kept[j]["contact_frame"],
               "error": kept[j]["contact_frame"] - truth[i][2]}
              for i, j in sorted(pairs.items()) if truth[i][2] is not None and kept[j]["contact_frame"] is not None]
    with_contact = [i for i, t in enumerate(truth) if t[2] is not None]
    return {"true_shots": len(truth), "found": len(hit), "recall": round(len(hit) / len(truth), 3) if truth else None,
            "missed_contacts": [t[2] if t[2] is not None else t[0] for i, t in enumerate(truth) if i not in pairs],
            "true_in_top_n": len(one_to_one(kept[:len(truth)], truth)),
            "shortlisted": len(kept), "false_candidates": len(false), "false_shots": false,
            "contact_errors": errors,
            "contact": {"found_with_true_contact": sum(i in pairs for i in with_contact), "with_guess": len(errors),
                        "found_without_guess": sum(i in pairs for i in with_contact) - len(errors),
                        "missed": sum(i not in pairs for i in with_contact)},
            "median_abs_contact_error_frames": float(median([abs(e["error"]) for e in errors])) if errors else None}


def compare(model, baseline):
    """better / worse / same: shots found first, then fewer false ones, then more true ones at the top."""
    key = lambda e: (e["found"], -e["false_candidates"], e["true_in_top_n"])
    return "better" if key(model) > key(baseline) else "worse" if key(model) < key(baseline) else "same"


def picture(video_id, rows, path, sheets_dir):
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("no cv2: %s not drawn" % path.name)
        return
    out = []
    for rank, r in enumerate(rows, 1):
        sheet = cv2.imread(str(sheets_dir / video_id / ("shot_%d.jpg" % r["n"])))
        thumb = np.zeros((90, 160, 3), np.uint8)
        if sheet is not None:  # third tile of the sheet (left column, second row)
            th, tw = sheet.shape[0] // 3, sheet.shape[1] // 2
            thumb = cv2.resize(sheet[th:2 * th, 0:tw], (160, 90), interpolation=cv2.INTER_AREA)
        row = np.full((117, 1100, 3), 255 if r["in_shortlist"] else 200, np.uint8)
        row[13:103, :160] = thumb
        what = r["kind"] or "no model label"
        lines = ["#%d  shot %d  frames %d-%d (%.1fs)" % (rank, r["n"], r["start"], r["end"], r["seconds"]),
                 "%s  main=%s  kick=%s  contact=%s" % (what, r["shows_main_action"], r["kick_visible"], r["contact_frame"]),
                 "score %.2f  %s   green %.2f  lines %.1f" % (
                     r["score"], "KEEP" if r["in_shortlist"] else "drop", r["green"], r["line_count"]),
                 (r["description"] or "")[:105]]
        for k, text in enumerate(lines):
            cv2.putText(row, text, (172, 24 + 27 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        row[-1] = 0
        out.append(row)
    cv2.imwrite(str(path), np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 85])


def answers(folder):
    """{model: {labels, verdict, refined}} of what is stored for one video."""
    out = {}
    for path in sorted((folder / "labels_v2").glob("*.json")):
        labels = json.loads(path.read_text())
        verdict, refined = folder / "consolidation" / path.name, folder / "refine" / path.name
        out[labels["model"]] = {"labels": labels["shots"],
                                "verdict": json.loads(verdict.read_text()) if verdict.is_file() else None,
                                "refined": json.loads(refined.read_text())["shots"] if refined.is_file() else {}}
    return out


def for_shot(shot, stored, sheets=None):
    """What one model said about one shot, or None. With the shot sheets given, an answer to an older picture or prompt
    (a relabel that failed) is not used."""
    key, n = "%d-%d" % (shot["start"], shot["end"]), str(shot["n"])
    facts = stored["labels"].get(key)
    if not facts:
        return None
    image = sheets / ("shot_%d.jpg" % shot["n"]) if sheets else None
    if image and image.is_file() and facts.get("input") != mark(SHOT_PROMPT, image):  # no sheet: nothing to compare with
        return None
    verdict, whole = None, stored["verdict"]
    if whole and whole["ranges"].get(n) == key and n in whole["shots"]:  # not a verdict on an older set of cuts
        verdict = dict(whole["shots"][n], number=shot["n"], main_shots=whole["main_shots"])
    refined = stored["refined"].get(key)
    if refined and refined.get("from") != facts["input"] + str(facts["contact_tile"]):
        refined = None
    return {"facts": facts, "verdict": verdict, "refined": refined}


def ranked(shots, stores, sheets=None):
    rows = [judge(s, {m: x for m, x in ((m, for_shot(s, st, sheets)) for m, st in stores.items()) if x}) for s in shots]
    rows.sort(key=lambda r: (not r["in_shortlist"], -r["score"], r["n"]))
    return rows


def rank(video_id, out_dir=OUT, sheets_dir=SHEETS):
    data = json.loads((out_dir / video_id / "shots.json").read_text())
    stores = answers(out_dir / video_id)
    sheets = sheets_dir / video_id
    rows = ranked(data["shots"], stores, sheets)
    labelled = sum(bool(r["models"]) for r in rows)
    judged = sum(any(x["verdict"] for x in r["models"].values()) for r in rows)
    result = {"video_id": video_id, "shot_source": data["source"],
              "based_on": "model answers and measures (%d of %d shots described, %d judged)" % (labelled, len(rows), judged)
              if labelled else "picture measures only, no model answers yet",
              "main_action": {m: {k: st["verdict"][k] for k in ("main_action", "main_shots", "clusters")}
                              for m, st in stores.items() if st["verdict"]},
              "shortlist": [r["n"] for r in rows if r["in_shortlist"]], "ranked": rows}
    truth, where = truth_for(video_id)
    if truth is not None:
        baseline = evaluate(ranked(data["shots"], {}), truth)
        result["evaluation"] = dict(evaluate(rows, truth), truth=where)
        result["picture_baseline"] = baseline
        if labelled:
            result["model_vs_picture_baseline"] = compare(result["evaluation"], baseline)
        if len(stores) > 1:
            result["evaluation_per_model"] = {m: evaluate(ranked(data["shots"], {m: st}, sheets), truth) for m, st in stores.items()}
    write_json(out_dir / video_id / "shortlist.json", result)
    picture(video_id, rows, out_dir / video_id / "shortlist.jpg", sheets_dir)
    print("%s [%s]: %d of %d shots shortlisted" % (video_id, result["based_on"], len(result["shortlist"]), len(rows)))
    if truth is not None:
        print("  shots from: %s" % data["source"])
        for name, e in (("result", result["evaluation"]), ("picture-only baseline", result["picture_baseline"])):
            print("  %s: recall %d/%d, %d false, %d true in top %d, median contact error %s frames (%s)" % (
                name, e["found"], e["true_shots"], e["false_candidates"], e["true_in_top_n"], e["true_shots"],
                e["median_abs_contact_error_frames"], where))
            c = e["contact"]
            print("    contact frames: %d true shots found, %d with a guess, %d without; %d missed"
                  % (c["found_with_true_contact"], c["with_guess"], c["found_without_guess"], c["missed"]))
        if labelled:
            print("  model is %s than the picture-only baseline" % result["model_vs_picture_baseline"].upper()
                  .replace("SAME", "no different (SAME)"))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", default=list(VIDEOS))
    for v in ap.parse_args().videos:
        rank(video_id_of(v))
