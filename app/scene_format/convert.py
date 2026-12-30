"""Writes files in the `kick3d-scene` format (README.md) from stored runs and offline scenes.

    pipeline/workflow/.venv/bin/python -B app/scene_format/convert.py --all
    pipeline/workflow/.venv/bin/python -B app/scene_format/convert.py k3d-pulisic

The files are never edited by hand: change fields.py or a converter, and run --all again. The
table of files is in sources.py. A file with a fault is not written.
"""
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

import live_run
import offline_scene
from check import fits_in_view, problems_with
from fields import (
    AXES, FORMAT_NAME, FORMAT_VERSION, JOINT_NAMES, TIME_ZERO, UNITS, Made, Scene, View)
from sources import Source, chosen_sources

READER_BY_KIND = {"live run": live_run, "built offline": offline_scene}


def main() -> None:
    """Writes the files that were asked for."""
    for source in chosen_sources(sys.argv[1:]):
        write_scene(source.file, convert(source))
        print("written", source.file.name, source.file.stat().st_size, "bytes")


def convert(source: Source) -> Scene:
    """One source as a scene in the format."""
    reader = READER_BY_KIND[source.kind]
    parts = reader.read_parts(source)
    changed = date.fromtimestamp(reader.scene_file(source).stat().st_mtime)
    return Scene(
        format=FORMAT_NAME,
        version=FORMAT_VERSION,
        name=source.name,
        title=source.title,
        made=Made(
            how=source.kind, date=changed.isoformat(), source=source.source,
            by_hand=source.by_hand),
        units=UNITS,
        axes=AXES,
        time_zero=TIME_ZERO,
        video=parts["video"],
        joint_names=JOINT_NAMES,
        players=parts["players"],
        ball=parts["ball"],
        events=parts["events"],
        views=with_fit(parts, reader.read_sightings(source)["joints"]),
        # The first shot of the kick is the live broadcast, with its sound; replays come later.
        sound_shot=parts["views"][0]["shot"],
        quality=parts["quality"],
    )


def with_fit(parts: dict[str, Any], seen_joints: dict[str, Any]) -> list[View]:
    """The views, each with how well every player fits what was found in its pictures."""
    size = np.array([parts["video"]["width"], parts["video"]["height"]])
    return [
        dict(view, fit_px=fits_in_view(view, parts["players"], seen_joints, size))
        for view in parts["views"]
    ]


def write_scene(file: Path, scene: Scene) -> None:
    """Writes a scene without faults; the page never sees half a file, as it is moved in place."""
    problems = problems_with(scene)
    if problems:
        raise SystemExit(f"{file.stem} not written: " + "; ".join(problems))
    unfinished = file.with_suffix(".unfinished")
    unfinished.write_text(json.dumps(scene, ensure_ascii=False, allow_nan=False))
    os.replace(unfinished, file)


if __name__ == "__main__":
    main()
