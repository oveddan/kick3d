"""Score the frozen run on 7fq5-PfVlCg against the hand labels.

    python3 experiments/fresh/7fq5/score.py        # from the project folder; writes experiments/fresh/7fq5/score.json

Standard library, plus the cut test set's tolerance and matching rule from pipeline/step1/bench/score.py.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "pipeline/step1" / "bench"))
from score import match, tolerance_frames  # noqa: E402

ON_TARGET = {False: 1, True: 2}  # frames; key is "slow motion"


def cuts(truth, preds):
    labels, tol = truth["transitions"], tolerance_frames(truth["fps"])
    m = match(labels, preds, tol)  # a prediction matches if it overlaps the label widened by tol; one each
    return {"labelled": len(labels), "predicted": len(preds), "found": len(m), "tolerance_frames": tol,
            "missed": [[t["first"], t["last"]] for i, t in enumerate(labels) if i not in m],
            "false_alarms": [[p["first"], p["last"]] for j, p in enumerate(preds) if j not in m.values()]}


def line_up(truth, shots):
    """Same number of shots, and each boundary that differs lies inside a labelled transition."""
    if len(truth["shots"]) != len(shots):
        sys.exit(f"shot counts differ: truth {len(truth['shots'])}, run {len(shots)}")
    inside = lambda a, b: any(t["first"] - 1 <= min(a, b) and max(a, b) <= t["last"] + 1 for t in truth["transitions"])
    diffs, bad = [], []
    for i, (t, s) in enumerate(zip(truth["shots"], shots)):
        for key in ("start", "end"):
            if t[key] != s[key]:
                d = {"shot": i, "edge": key, "truth": t[key], "run": s[key]}
                (diffs if inside(t[key], s[key]) else bad).append(d)
    return {"ok": not bad, "differences_inside_a_transition": diffs, "other_differences": bad}


def picker(truth, shots):
    pairs = [(i, t["shows_kick"], s["picked"]) for i, (t, s) in enumerate(zip(truth["shots"], shots))]
    return {"shots": len(pairs), "show_kick": sum(t for _, t, _ in pairs), "picked": sum(p for _, _, p in pairs),
            "picked_and_show_kick": sum(t and p for _, t, p in pairs),
            "picked_without_kick": [i for i, t, p in pairs if p and not t],
            "missed": [i for i, t, p in pairs if t and not p]}


def contacts(truth, shots):
    rows = []
    for s in shots:
        t = truth["shots"][s["shot"]]
        ref, limit = t["contact_frame"], ON_TARGET[t["slow_motion"]]
        err = lambda f: None if f is None or ref is None else f - ref
        ok = lambda f: err(f) is not None and abs(err(f)) <= limit
        runs = [{"run": r["run"], "frame": r["frame"], "error": err(r["frame"]), "on_target": ok(r["frame"])}
                for r in s["runs"]]
        rows.append({"shot": s["shot"], "truth_frame": ref, "slow_motion": t["slow_motion"], "limit": limit,
                     "angle": t.get("angle"), "kicker_height_px": t.get("kicker_height_px"), "runs": runs,
                     "chosen_frame": s["chosen_frame"], "chosen_error": err(s["chosen_frame"]),
                     "chosen_on_target": ok(s["chosen_frame"])})
    every = [r for row in rows for r in row["runs"]]
    return {"shots": len(rows), "runs": len(every),
            "runs_with_frame": sum(r["frame"] is not None for r in every),
            "runs_on_target": sum(r["on_target"] for r in every),
            "shots_with_a_frame": sum(any(r["frame"] is not None for r in row["runs"]) for row in rows),
            "shots_with_chosen_frame": sum(row["chosen_frame"] is not None for row in rows),
            "chosen_on_target": sum(row["chosen_on_target"] for row in rows),
            "shots_with_no_frame": [{k: row[k] for k in ("shot", "angle", "kicker_height_px")} for row in rows
                                    if all(r["frame"] is None for r in row["runs"])],
            "per_shot": rows}


def camera(rows, contact):
    chosen = {r["shot"] for r in contact["per_shot"] if r["chosen_frame"] is not None}
    truth = {r["shot"]: r for r in contact["per_shot"]}
    accepted = []
    for c in rows:
        if c["accepted"]:
            t = truth[c["shot"]]
            accepted.append({"shot": c["shot"], "frame": c["frame"], "method": c["method"], "score": c["score"],
                             "frames_from_truth_contact": c["frame"] - t["truth_frame"],
                             "is_a_frame_some_run_gave": c["frame"] in [r["frame"] for r in t["runs"]]})
    return {"frames_tried": len(rows), "shots_tried": sorted({c["shot"] for c in rows}), "accepted": len(accepted),
            "accepted_shots": sorted({a["shot"] for a in accepted}), "accepted_frames": accepted,
            "any_accepted_in_a_shot_with_chosen_contact": any(a["shot"] in chosen for a in accepted),
            "checked_for_correctness": False,
            "note": "No hand-solved camera exists for this clip, so accepted cameras were not checked for correctness."}


def main():
    run = json.loads((HERE / "run" / "result.json").read_text())
    truth = json.loads((HERE / "truth" / "7fq5-PfVlCg.json").read_text())
    shots = run["step2"]["shots"]
    contact = contacts(truth, run["step3"]["shots"])
    out = {"video": run["video"], "project_commit": run["project_commit"],
           "cuts": {d: cuts(truth, run["step1"][d]) for d in ("ours", "transnetv2")},
           "shot_boundaries": line_up(truth, shots),
           "picker": picker(truth, shots), "contact": contact, "camera": camera(run["step4"], contact),
           "cost_usd": round(run["cost"]["step2_usd"] + run["cost"]["step3_usd"], 4)}
    text = json.dumps(out, indent=1) + "\n"
    (HERE / "score.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
