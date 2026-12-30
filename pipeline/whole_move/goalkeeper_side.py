"""The goalkeeper beside the whole move: run.py makes him unless KICK3D_GOALKEEPER=0 or --no-goalkeeper.

He starts once the views have cameras and clocks, at the same time as the scorer's 3D and the ball, and works in
a folder of his own, FOLDER/keeper, with copies of what he needs: so nothing he does reaches the ball, the
passer, the scorer or their verdicts. He may be refused or fail: then the scene is written without him and the
last `whole_keeper` event says why. If he is late the scene does not wait for him either: it is published without
him, and once more, under another name, when he is done (`add_late`).
"""
import json
import os
import shutil
import time
from concurrent.futures import Future, wait
from pathlib import Path
from typing import Any

from tell import HOSTED_WORKFLOW, LAPTOP, tell

SWITCH = "KICK3D_GOALKEEPER"  # "0": he is not made; anything else, or unset: he is
WORKFLOW = "kick3d-who-goalkeeper"
COPIED = ("state.json", "clocks.json", "long_cams.pkl", "pts.json", "live_events.jsonl")
GRACE = 10.0  # seconds the finished rest waits for him
LONGEST_LATE = 120.0  # seconds more that he may take once the scene is published without him
LONGEST_ENDING = 5.0  # seconds for his programs to stop
EVENT = "whole_keeper"
LATE = "--late-goalkeeper"  # to scene.py: add him to the scene that is already written
FILE_NAME = "keeper.json"  # what is known of him, written by goalkeeper_steps.py and scene.py
IN_SCENE = "in_scene"
NOT_FOUND = "goalkeeper not found: "  # how the reason begins if nobody could be chosen


def is_wanted() -> bool:
    """Whether nobody switched him off."""
    return os.environ.get(SWITCH) != "0"


class GoalkeeperSide:
    """His part of one run. `move` is run.py's WholeMove."""

    def __init__(self, move: Any) -> None:
        self.move, self.folder = move, folder_of(move.folder)
        self.said: dict = dict(verdict="refused", why=["the whole move ended before he was started"])
        self.future: Future | None = None
        self.waited, self.is_late = 0.0, False

    def start(self) -> None:
        """Gives him his copies, and goes on beside the rest."""
        for name in COPIED:
            shutil.copyfile(self.move.folder / name, self.folder / name)
        state = json.loads((self.folder / "state.json").read_text())
        state["run"] = str(self.folder / "live_events.jsonl")  # the other is written again meanwhile
        (self.folder / "state.json").write_text(json.dumps(state, indent=1))
        self.said = dict(verdict="refused", why=["the whole move ended before he was done"])
        self.future = self.move.pool.submit(self.make)

    def make(self) -> None:
        """Who he is, then his body. Never raises: what went wrong is his verdict."""
        try:
            if not self.move.poses.result():
                raise RuntimeError("our own pose service did not start, and the live page's is not for him")
            took = self.move.step("goalkeeper_steps", "choose", folder=self.folder)
            said = self.read()
            if said["verdict"] is None:
                tell(EVENT, HOSTED_WORKFLOW, "A vision model says which numbered person is the goalkeeper.",
                     workflow=[WORKFLOW], state="chosen", choice=said["choice"], why=[said["choice_why"]],
                     views=said["views_chosen"], place=said["hips"], time=said["at"],
                     start=took["began"], seconds=took["seconds"])
                took = self.move.step("goalkeeper_steps", "follow", folder=self.folder)
                said = self.read()
                if said["verdict"] != "refused":
                    tell(EVENT, LAPTOP, "The goalkeeper is followed in every view and put in 3D.",
                         state="body", verdict=said["verdict"], why=said["why"], views=said["views"],
                         start=took["began"], seconds=took["seconds"], **said["drawn"])
            self.said = said
        except Exception as error:  # noqa: BLE001  he must not stop the whole move
            self.said = dict(verdict="refused", why=["goalkeeper not made: %s" % error])

    def read(self) -> dict:
        """What his programs wrote; a refusal by Roboflow in plain words."""
        said = json.loads((self.folder / FILE_NAME).read_text())
        def plain(why: str) -> str:
            before, mark, reason = why.rpartition(NOT_FOUND)
            return before + mark + self.move.plain_reason(reason)
        return dict(said, why=[plain(why) for why in said.get("why", [])])

    def is_ready(self) -> bool:
        """Waits GRACE seconds at most. Whether there is a body to put in the scene; if not yet, is_late."""
        began = time.time()
        wait([self.future], GRACE)
        self.waited = round(time.time() - began, 1)
        self.is_late = not self.future.done()
        return not self.is_late and self.said["verdict"] != "refused"

    def stop(self) -> None:
        """Ends his programs."""
        until = time.time() + LONGEST_ENDING
        while not self.future.done() and time.time() < until:
            self.move.end_in(self.folder)  # again and again: his next program may just have started
            wait([self.future], 0.1)

    def add_late(self) -> bool:
        """Waits for him after the scene was published without him, and has it written again with him. Whether
        it was. If nothing comes of him, what was said stays."""
        wait([self.future], LONGEST_LATE)
        if not self.future.done():
            self.stop()
            return False
        if self.said["verdict"] == "refused":
            return False
        self.is_late = False
        self.move.step("scene", LATE)
        return bool(self.read().get(IN_SCENE))

    def tell_end(self, is_refused: bool = False) -> dict:
        """The last word on him, once the scene is written or refused; for the whole move's end as well."""
        if self.is_late:
            self.waited = GRACE
            late = dict(verdict="refused", why=["the whole move is not shown" if is_refused else
                                                "he is not done yet: the scene is shown without him first"],
                        views=[], waited=self.waited, **{IN_SCENE: False, "from": None, "to": None})
            tell(EVENT, LAPTOP, "The scene is without the goalkeeper so far.", state="left_out", **late)
            return late
        kept = self.read() if self.said["verdict"] != "refused" else {}
        shown = bool(kept.get(IN_SCENE))
        why = kept.get("left_out_why") or self.said["why"]
        said = {"verdict": self.said["verdict"] if shown else "refused", "why": why, IN_SCENE: shown,
                "views": kept.get("views", []), "from": kept.get("drawn", {}).get("from"),
                "to": kept.get("drawn", {}).get("to"), "waited": self.waited}
        tell(EVENT, LAPTOP, "The goalkeeper is in the scene." if shown else
             "The scene is without the goalkeeper.", state="shown" if shown else "left_out", **said)
        return said


def folder_of(move_folder: Path) -> Path:
    """His folder in a run's."""
    return move_folder / "keeper"
