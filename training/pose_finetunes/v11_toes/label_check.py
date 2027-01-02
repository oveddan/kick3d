"""Are the cameras' toes nearer the boot than the teacher's? Against a person's marks, Pulisic only.

    $PYTHON label_check.py      # after consensus.py; prints, changes nothing

For reporting: no limit in consensus.py was set or changed after looking at this.
"""
import numpy as np

import places
from places import DATA, WORK
from score import cell, summary


def main() -> None:
    """Toes and ankles that a person marked, where the cameras had a word."""
    followed = places.read(WORK / "followed/pulisic.json")["shots"]
    agreed = places.read(WORK / "consensus.json")["pulisic"]
    heights = places.read(DATA / "handmarks/score/predictions.json")["pictures"]
    rows: dict[str, list[tuple[float, float]]] = {"toe": [], "ankle": []}
    refused = {"toe": 0, "ankle": 0}
    for row in places.read(DATA / "handmarks/frames.json")["frames"]:
        looks = {str(row["frame"]): shot for shot, frames in followed.items() if str(row["frame"]) in frames}
        shot = looks.get(str(row["frame"]))
        places_agreed = agreed.get(shot, {}).get(str(row["frame"]), {})
        marks = places.read(DATA / "handmarks/marks" / f"{row['id']}.json")["blind"]["marks"]
        for joint, word in places_agreed.items():
            mark, part = marks.get(joint), joint.split("_")[1]
            if not mark or mark["status"] != "placed":
                continue
            if word is None:
                refused[part] += 1
                continue
            look, side = followed[shot][str(row["frame"])], int(joint.startswith("right"))
            own = look["toes"][side] if part == "toe" else look["xy"][15 + side]
            place, height = np.array([mark["x"], mark["y"]]), heights[row["id"]]["H_px"]
            rows[part].append((float(np.linalg.norm(np.array(own) - place) / height * 100),
                               float(np.linalg.norm(np.array(word[:2]) - 0.5 - place) / height * 100)))
    for part, pairs in rows.items():
        own, cameras_word = np.array(pairs).T if pairs else ([], [])
        print(part, "teacher", cell(summary(own)), "| cameras", cell(summary(cameras_word)), "| cameras disagree:", refused[part])


if __name__ == "__main__":
    main()
