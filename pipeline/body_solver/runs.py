"""The stored live runs the solver is measured on, and the live motion step run again on them.

    list_runs() -> [Run]        every finished run found, whatever its verdict
    chain_again(views, fps)     the hosted motion step's own code, on this laptop: no call is made
"""
from __future__ import annotations

import json
import types
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(__file__).resolve().parent / "work"          # not in git
EARLY = SCRATCH / "early"
REHEARSAL = SCRATCH / "rehearsal"
PAGE_RUNS = ROOT.parent / "app/explorer/runs"
CASES, POINTS = SCRATCH / "cases", SCRATCH / "points"       # written by prepare_cases, measurements
RESULTS = Path(__file__).resolve().parent / "results"
MOTION_STEP = ROOT / "workflows_run/hosted/kick3d-motion-further.json"

VIDEO = {"pulisic": "video/pulisic-bicycle-kick.mp4",
         "ronaldo": "video/Nt8198a0acA/source.f616.mp4",
         "yamal": "video/7fq5-PfVlCg/source.f299.mp4",
         "seriea": "video/4ow3pfN9g88/source.mp4",
         "bellingham": "video/yfbTTmvIGG0/source.mp4",
         "vinicius": "video/PfofPAS4M2I/source.mp4",
         "debruyne": "video/RNVDMLhgVbk/source.f137.mp4",
         "modric": "video/nQh0yHggxbQ/source.mp4"}
# hand-steered whole scenes, by clip; the others have none
SCENE = {clip: ROOT / ("live/out/scenes/k3d-%s-all.json" % name) for clip, name in
         dict(seriea="seriea-pass", yamal="yamal", pulisic="pulisic", modric="modric",
              bellingham="bellingham", ronaldo="ronaldo").items()}
# the page keeps its runs by date; which film each is of
PAGE_CLIPS = {"20261229-085012-88ed18": "bellingham", "20261229-092943-9ac572": "seriea",
              "20261229-093631-aec8ca": "bellingham", "20261229-100733-f384f3": "seriea"}


@dataclass
class Run:
    """One finished live run."""

    clip: str
    name: str
    folder: Path

    def result(self) -> dict[str, Any]:
        """motion, body, ball and what the motion step was given."""
        return json.loads((self.folder / "motion.json").read_text())


def list_runs() -> list[Run]:
    """Every stored run, clip by clip."""
    found = [Run(folder.name, "run4", folder)
             for folder in sorted((ROOT / "workflows_run/out/run4").iterdir())]
    for clip_folder in sorted(EARLY.iterdir()):
        clip = "modric" if clip_folder.name == "nq" else clip_folder.name
        if clip in VIDEO:
            found += [Run(clip, folder.name, folder) for folder in sorted(clip_folder.iterdir())]
    found += [Run("seriea", "rehearsal-" + folder.name, folder)
              for folder in sorted((REHEARSAL / "seriea").iterdir())]
    found += [Run(clip, "page-" + name[9:15], PAGE_RUNS / name / "out")
              for name, clip in PAGE_CLIPS.items()]
    return sorted((run for run in found if (run.folder / "motion.json").is_file()),
                  key=lambda run: run.clip)


@lru_cache(1)
def motion_step() -> types.ModuleType:
    """The code of the hosted motion block, out of its definition."""
    definition = json.loads(MOTION_STEP.read_text())
    code = next(text for text in texts_in(definition) if "def run_motion(" in text)
    module = types.ModuleType("motion_step")
    exec(compile(code, "motion_step.py", "exec"), module.__dict__)  # noqa: S102  (our own code)
    return module


def texts_in(value: Any):
    """Every text in a JSON tree."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from texts_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts_in(item)


def chain_again(views: list[dict[str, Any]], frames_a_second: float) -> dict[str, Any]:
    """What the hosted motion step answers to these views: motion, body, ball_looks."""
    return motion_step().run_motion(None, views, frames_a_second, "window", None)
