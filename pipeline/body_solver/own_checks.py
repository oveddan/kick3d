"""The checks of the live motion step, made on the fitted body.

    verdict, why, checks = check_fitted_body(solved, views, motion, views_in_numbers, at_contact)

The functions and limits are those of pipeline/live/sequence.py, which the motion step runs too: nothing is
measured in another way here. Three things are not about the body and are taken over from the motion:
how many views there are at each instant, the length of the window, and whether another speed of a
view would fit as well.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from evidence import FIRST_BODY_JOINT, JOINT_COUNT, Numbers, ViewEvidence
from solver import Solved

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
import sequence  # noqa: E402
import sides  # noqa: E402

SPEEDS_CHECK = "speed of each view is clear"
VIEWS_CHECK = "views at each instant"
JOINTS_CHECK = "joints found"


def check_fitted_body(solved: Solved, views: list[ViewEvidence], motion: dict[str, Any],
                      views_in_numbers: list[dict[str, Any]], at_contact: Numbers,
                      ) -> tuple[str, list[str], dict[str, Any]]:
    """The verdict, the reasons against the body, and every check.

    at_contact: the one 3D body at contact, (17, 3) metres, nan where a joint is missing.
    """
    joints, times = solved.points[:, :JOINT_COUNT], solved.times
    tracks, timings = tracks_as_fitted(solved, views, motion, views_in_numbers)
    percents = misses_in_percent(joints, times, tracks, timings, motion["fps"])
    limbs = sequence.limbs_over_time(joints)
    limb_changes = sequence.changes_of_limbs(limbs)
    height = sequence.standing_height(joints, limbs)
    shake = sequence.shake_in_cm(joints)
    ankle = sequence.NAMES.index(motion["kicking_foot"])
    peak = sequence.peak_speed(sequence.speed_of_point(joints[:, ankle], motion["fps"]), times)
    measured = np.where(solved.measured[:, :JOINT_COUNT, None], joints, np.nan)
    checks = {**sequence.check_window(times, motion["n_views"], percents, measured),
              **sequence.check_limbs(limbs, limb_changes),
              **sequence.check_shake(shake),
              **sequence.check_names(says_of_names(joints, times, tracks, timings, motion["fps"])),
              **sequence.check_speeds([], peak),
              **sequence.check_against_contact(joints, times, at_contact),
              **sequence.check_build(joints, height)}
    checks[SPEEDS_CHECK] = motion["checks"][SPEEDS_CHECK]
    failed = [name for name, check in checks.items() if check["ok"] is False]
    doubts = doubts_of_sides(joints, measured, times, tracks, timings, motion)
    hopeless = sequence.reasons_to_refuse(times, percents, limb_changes, height, shake)
    if peak < sides.STILL:
        hopeless.append("the kicking foot hardly moves near contact: %.1f m/s at most" % peak)
    verdict = "refused" if hopeless else "rough" if failed or doubts else "good"
    why = [*hopeless, *(sequence.reason_against(name, checks[name]) for name in failed), *doubts]
    return verdict, why, checks


def tracks_as_fitted(solved: Solved, views: list[ViewEvidence], motion: dict[str, Any],
                     views_in_numbers: list[dict[str, Any]]) -> tuple[list[Any], list[Any]]:
    """The views as live/sequence.py takes them, with the clock and the left and right of the fit."""
    clock_by_shot = {given["shot"]: given["clock"] for given in views_in_numbers}
    row_by_shot = {row["shot"]: row for row in motion["views"]}
    tracks, timings = [], []
    for view in views:
        offsets, cameras = view.offsets.tolist(), view.cameras
        track = sequence.Track(dict(
            shot=view.shot, score=view.score,
            joints={offset: (view.pixels[picture, :JOINT_COUNT],
                             view.confidence[picture, :JOINT_COUNT])
                    for picture, offset in enumerate(offsets)},
            cameras={offset: dict(position=cameras.position[picture],
                                  rotation=cameras.rotation[picture],
                                  focal=cameras.focal[picture], k1=cameras.bend[picture])
                     for picture, offset in enumerate(offsets)},
            clock={offset: clock_by_shot[view.shot][str(offset)] for offset in offsets}))
        if len(track.k) < 2:        # nothing lies between two pictures of a single one
            continue
        for group, exchanged in solved.exchanged[view.shot].items():
            track.swap(group, np.isin(track.k, exchanged))
        speed, shift = row_by_shot[view.shot]["speed"], row_by_shot[view.shot]["shift"]
        tracks.append(track)
        timings.append((speed, shift - solved.lateness[view.shot] / speed))
    return tracks, timings


def misses_in_percent(joints: Numbers, times: Numbers, tracks: list[Any], timings: list[Any],
                      frames_a_second: float) -> dict[int, float]:
    """{shot: the middle miss of the view, in % of his height}."""
    middle = np.nanmedian(joints[:, FIRST_BODY_JOINT:], axis=(0, 1))
    seen = sequence.views_at_instants(tracks, timings, times, frames_a_second, middle,
                                      [1.0] * len(tracks))
    misses = sequence.misses_of_views(joints, seen, len(tracks))
    return {track.shot: sequence.miss_in_percent(of_view)
            for track, of_view in zip(tracks, misses) if of_view}


def says_of_names(joints: Numbers, times: Numbers, tracks: list[Any], timings: list[Any],
                  frames_a_second: float) -> dict[str, float]:
    """What speaks for left being left, as `name` in live/sequence.py. The fit has chosen: here
    nothing is exchanged any more."""
    names = {group: sequence.own_names_say(tracks, timings, times, frames_a_second, joints, group)
             for group in sequence.GROUPS}
    cues = sequence.cues_of_bodies(joints)
    return {"names, arms": names["arms"], "names, legs": names["legs"], "face": cues["face"],
            "knees": cues["knees"], "shoulders with hips": cues["twist"]}


def doubts_of_sides(joints: Numbers, measured: Numbers, times: Numbers, tracks: list[Any],
                    timings: list[Any], motion: dict[str, Any]) -> list[str]:
    """The two doubts about left and right that the motion step adds to its reasons.

    measured: the joints with nan where the body put one that was not seen.
    """
    stretches = {group: sides.stretches(tracks, timings, times, motion["fps"], joints, pairs, group)
                 for group, pairs in sequence.GROUPS.items()}
    stretches = {group: found for group, found in stretches.items() if found}
    turns = ((motion.get("sides") or {}).get("legs") or {}).get("turns") or []
    lost = sides.holes(times, measured, sequence.GROUPS["legs"], turns)
    doubts = []
    if stretches:
        doubts.append("left and right may be exchanged for a stretch: %s" % stretches)
    if lost:
        doubts.append("knees or ankles were not seen where a view changes left and right, the legs "
                      "may change places there: %s" % lost)
    return doubts
