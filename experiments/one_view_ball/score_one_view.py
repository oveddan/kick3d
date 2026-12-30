"""Scores A (physics) and B (size) against the several-view answer. Reads stored results only, asks nothing.

    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/score_one_view.py

Writes results/runs.jsonl (every stored run), results/stretches.jsonl (a method on a stretch) and results/pictures.jsonl
(a method on a picture). `tables.py` makes the tables.
"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import methods
from sources import CLIPS, Stretch, blocks_track, boxes_in_answers, live_stretches, long_stretches, rolling

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DRAG = blocks_track.DRAG
FEWEST_FOR_SCALE = 30       # boxes of a clip, to count for the boxes' usual size


def box_scales(stretches: list[Stretch]) -> tuple[dict, dict]:
    """{clip: {short, longer}}: how many times as wide as the ball the stored boxes are, the middle of the OTHER clips'
    middles; and the clip's own, for the record."""
    ratios = defaultdict(lambda: defaultdict(list))
    known = set()
    for stretch in stretches:
        for each in stretch.sightings:
            key = (stretch.clip, each.frame, tuple(each.pixel))
            if each.box is None or each.reference is None or each.reference_views < 3 or key in known:
                continue
            known.add(key)
            ratios["longer" if each.only_longer else "short"][stretch.clip].append(each.box[0] / methods.width_at(each, each.reference))
    own = {kind: {clip: float(np.median(values)) for clip, values in of_clip.items() if len(values) >= FEWEST_FOR_SCALE}
           for kind, of_clip in ratios.items()}
    return {clip: {kind: float(np.median([value for other, value in own[kind].items() if other != clip])) for kind in own} for clip in CLIPS}, own


def angle(one: np.ndarray, other: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(one @ other / np.linalg.norm(one) / np.linalg.norm(other), -1, 1))))


def reference_velocity(stretch: Stretch) -> np.ndarray | None:
    if stretch.kind == "live":
        return np.array(stretch.launch["velocity"], float)
    known = [each for each in stretch.sightings if each.reference is not None]
    return methods.start_velocity(np.array([each.seconds for each in known]), np.array([each.reference for each in known])) if len(known) > 2 else None


def errors(sighting, place: np.ndarray) -> dict:
    """Centimetres from the several-view answer: in all, along the view, across it, and in height (up is plus)."""
    off = place - sighting.reference
    ray = sighting.reference - sighting.camera.position
    distance = float(np.linalg.norm(ray))
    along = float(off @ ray / distance)
    return dict(off_cm=round(100 * float(np.linalg.norm(off)), 1), along_cm=round(100 * along, 1),
                across_cm=round(100 * float(np.sqrt(max(off @ off - along ** 2, 0))), 1), height_cm=round(100 * float(off[2]), 1),
                range_m=round(distance, 1))


def score(stretch: Stretch, method: str, answer: methods.Answer, more: dict | None = None) -> tuple[dict, list[dict]]:
    wanted = reference_velocity(stretch)
    row = dict(clip=stretch.clip, source=stretch.source, kind=stretch.kind, shot=stretch.shot, start=round(stretch.start, 2), end=round(stretch.end, 2),
               seconds=round(stretch.sightings[-1].seconds - stretch.sightings[0].seconds, 3), pictures=len(stretch.sightings), views=stretch.views,
               rolling=rolling(stretch), method=method, answered=answer.why_not is None, why_not=answer.why_not, says_rolling=answer.on_grass,
               unsure_along_m=None if answer.unsure_along is None else float("%.3g" % answer.unsure_along),
               miss_px=None if answer.miss_px is None else round(answer.miss_px, 2), **(more or {}))
    if wanted is not None:
        row["reference_ms"] = round(float(np.linalg.norm(wanted)), 1)
        if answer.velocity is not None and np.isfinite(answer.velocity).all():
            row.update(speed_ms=float("%.4g" % np.linalg.norm(answer.velocity)), direction_off_deg=round(angle(answer.velocity, wanted), 1))
    pictures = []
    if answer.places is not None:
        for sighting, place in zip(stretch.sightings, answer.places):
            if sighting.reference is not None and np.isfinite(place).all():
                pictures.append(dict(clip=stretch.clip, source=stretch.source, kind=stretch.kind, shot=stretch.shot, start=row["start"], method=method,
                                     answered=row["answered"], rolling=row["rolling"], views=sighting.reference_views, frame=sighting.frame,
                                     t=round(sighting.seconds, 4), reference=np.round(sighting.reference, 3).tolist(),
                                     place=[float("%.6g" % number) for number in place], **errors(sighting, place)))
    return row, pictures


def every_method(job: tuple[Stretch, dict]) -> list[tuple[dict, list[dict]]]:
    stretch, scales = job
    seen = stretch.sightings
    has_box = any(each.box is not None for each in seen)
    answers = {"A physics, no drag": methods.by_physics(seen), "A physics, drag": methods.by_physics(seen, DRAG),
               "yardstick: on the grass": methods.by_grass(seen)}
    if stretch.foot is not None and np.isfinite(stretch.foot).all():
        answers["A physics, drag, from the foot"] = methods.by_physics(seen, DRAG, foot=stretch.foot)
    if has_box:
        answers["B size"] = methods.by_size(seen, scales)
        answers["A and B together"] = methods.by_physics(seen, DRAG, scales)
        if "A physics, drag, from the foot" in answers:
            answers["A and B, from the foot"] = methods.by_physics(seen, DRAG, scales, stretch.foot)
    else:
        answers["B size"] = methods.Answer(None, why_not="no box stored")
    widths = [each.box[0] for each in seen if each.box]
    return [score(stretch, name, answer, dict(box_px=round(float(np.median(widths)), 1) if widths else None, boxes=len(widths))) for name, answer in answers.items()]


def found_touches(stretches: list[Stretch], tracks: list[dict]) -> list[dict]:
    """How many of the touches and bounces of the several-view track one view finds by itself, and how many it invents."""
    rows, by_view = [], defaultdict(list)
    for stretch in stretches:
        by_view[stretch.clip, stretch.source, stretch.shot] += stretch.sightings
    cuts = {track["run"]: track["touches"] for track in tracks}
    for (clip, source, shot), seen in by_view.items():
        seen = sorted(seen, key=lambda each: each.seconds)
        found = methods.kinks(seen)
        times = np.array([each.seconds for each in seen])
        testable = [cut for cut in cuts[source] if min(((times < cut) & (times > cut - 0.16)).sum(), ((times > cut) & (times < cut + 0.16)).sum()) >= 4]
        rows.append(dict(clip=clip, source=source, shot=shot, touches=len(testable), found=sum(any(abs(cut - at) <= 0.08 for at in found) for cut in testable),
                         invented=sum(all(abs(cut - at) > 0.08 for cut in cuts[source]) for at in found)))
    return rows


def write(name: str, rows: list[dict]) -> None:
    (RESULTS / name).write_text("".join(json.dumps(row, ensure_ascii=False, default=float) + "\n" for row in rows))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    boxes = boxes_in_answers()
    live, live_runs = live_stretches(boxes)
    long, tracks = long_stretches(boxes)
    scales, own = box_scales(live + long)
    print("boxes are times the ball's width:", own)
    write("runs.jsonl", [dict(kind="live", **row) for row in live_runs] + [dict(kind="long", **row) for row in tracks])
    write("box_scales.jsonl", [dict(clip=clip, used=scales[clip], own={kind: own[kind].get(clip) for kind in own}) for clip in CLIPS])
    write("touches_one_view.jsonl", found_touches(long, tracks))
    with ProcessPoolExecutor(6) as pool:
        scored = [each for of_stretch in pool.map(every_method, [(stretch, scales[stretch.clip]) for stretch in live + long]) for each in of_stretch]
    write("stretches.jsonl", [row for row, _ in scored])
    write("pictures.jsonl", [picture for _, pictures in scored for picture in pictures])
    print(len(live), "live and", len(long), "long stretches,", len(scored), "answers")


if __name__ == "__main__":
    main()
