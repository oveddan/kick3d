"""Is it the solver or the ball? The physics fit on made-up flights (plain gravity, the real cameras and times, one pixel of
noise) beside the same fit on the real flight, and how the real ball accelerated according to the several-view track.

    pipeline/workflow/.venv/bin/python -B experiments/one_view_ball/control.py        # writes results/control.jsonl
"""
import copy
import json
from pathlib import Path

import numpy as np

from methods import GRAVITY, by_physics, flight_places
from sources import long_stretches, rolling

LEAST_SECONDS = 0.35


def middle_distance(places, true) -> float:
    return round(100 * float(np.median(np.linalg.norm(places - true, axis=1))), 1)


def main() -> None:
    noise, rows = np.random.default_rng(1), []
    for stretch in long_stretches({})[0]:
        seen = stretch.sightings
        since = np.array([each.seconds for each in seen]) - seen[0].seconds
        if rolling(stretch) or since[-1] < LEAST_SECONDS or stretch.views < 3:
            continue
        reference = np.array([each.reference for each in seen])
        acceleration = 2 * np.polyfit(since, reference, 2)[0]
        straight = np.polyfit(since, reference - GRAVITY * since[:, None] ** 2 / 2, 1)
        made_up = flight_places(np.r_[straight[1], straight[0]], since, 0)
        copies = []
        for sighting, place in zip(seen, made_up):
            other = copy.copy(sighting)
            other.pixel = sighting.camera.project(place[None])[0] + noise.normal(0, 1, 2)
            copies.append(other)
        on_made_up, on_real = by_physics(copies, grass=False), by_physics(seen, grass=False)
        if on_made_up.places is None or on_real.places is None:
            continue
        middle = seen[len(seen) // 2]
        ray = middle.camera.rays(middle.pixel[None])[0]
        rows.append(dict(clip=stretch.clip, source=stretch.source, shot=stretch.shot, start=round(stretch.start, 2), seconds=round(float(since[-1]), 2),
                         made_up_off_cm=middle_distance(on_made_up.places, made_up), real_off_cm=middle_distance(on_real.places, reference),
                         real_along_cm=round(100 * float(np.median((on_real.places - reference) @ ray)), 1), real_miss_px=round(on_real.miss_px, 2),
                         real_says_unsure_cm=round(100 * on_real.unsure_along, 1), acceleration=np.round(acceleration, 1).tolist()))
    (Path(__file__).resolve().parent / "results/control.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for low, high in ((0.35, 0.6), (0.6, 0.9), (0.9, 9)):
        some = [row for row in rows if low <= row["seconds"] < high]
        print("%.2f to %.2f s: %d views, made up %.0f cm, real %.0f cm" % (low, high, len(some), np.median([row["made_up_off_cm"] for row in some]), np.median([row["real_off_cm"] for row in some])))
    for clip in dict.fromkeys(row["clip"] for row in rows):
        flights = {(row["source"], row["start"], row["seconds"]): row["acceleration"][2] for row in rows if row["clip"] == clip}
        print(clip, "vertical acceleration of its flights", sorted(set(flights.values())))


if __name__ == "__main__":
    main()
