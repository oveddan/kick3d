"""The goalkeeper in a running whole move, in two steps, each a program of its own (goalkeeper_side.py).

    step.py goalkeeper_steps choose    who he is: goalkeeper.py's `choose`, which asks kick3d-who-goalkeeper and the plain rule
    step.py goalkeeper_steps follow    his joints in every view, his body and the verdict on it

KICK3D_WHOLE_MOVE is his own folder. Both write FOLDER/keeper.json; `verdict` there stays null after `choose` if
he can be followed. A refusal is no error: it is a verdict with its reason.
"""
import sys

import clip
import bodies
import goalkeeper
from file_io import read_json, write_json
from goalkeeper_side import FILE_NAME, NOT_FOUND
from views import load_cameras

NOT_ASKED = "Roboflow refused the call: out of credits or too many calls at once"  # goalkeeper.py keeps no more
FILE = clip.FOLDER / FILE_NAME
TOLD_PER_SECOND = 10  # bodies a second in the event, as in bodies.py


def choose() -> None:
    """Who he is."""
    result: dict = dict(verdict=None, why=[])
    try:
        seconds, man = goalkeeper.choose(load_cameras(), None, result)
        if result.get("gemini_not_asked"):
            raise goalkeeper.NotAsked(NOT_ASKED)
        result.update(man=man, views_chosen=sorted(map(int, man["views"])), at=seconds)
    except goalkeeper.Refused as error:
        why = NOT_ASKED if result.get("gemini_not_asked") else str(error)
        result.update(verdict="refused", why=[NOT_FOUND + why])
    except goalkeeper.NotAsked as error:
        result.update(verdict="refused", why=[NOT_FOUND + str(error)])
    write_json(FILE, result, indent=1)


def follow() -> None:
    """His joints, his body, and how good it is."""
    result, cameras = read_json(FILE), load_cameras()
    goalkeeper.follow(cameras, result["at"], result["man"])
    _, made, verdict = goalkeeper.body_and_verdict(result["at"], result)
    result.update(verdict=verdict["verdict"], why=verdict["why"], body=made, drawn=drawn(made),
                  views=sorted({int(shot) for row in made.get("rows", []) for shot in row["views"]}))
    write_json(FILE, result)


def drawn(made: dict) -> dict:
    """His body as the event has it, like `whole_bodies`."""
    times = made["times"]
    if not times:
        return {}
    apart = (times[-1] - times[0]) / max(1, len(times) - 1)
    every = max(1, round(1 / TOLD_PER_SECOND / apart)) if apart else 1
    return {"from": times[0], "to": times[-1], "bodies": len(times), "times": times[::every],
            "joints": made["joints"][::every], **bodies.told_of_solver(made, every)}


def main() -> None:
    """The step that is named."""
    dict(choose=choose, follow=follow)[sys.argv[1]]()


if __name__ == "__main__":
    main()
