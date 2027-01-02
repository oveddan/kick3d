"""Mined frames -> the pictures of this round, and which of them are the held-out test. No network.

    python -B training/ball_detector/missed_balls/choose.py     -> work/chosen.json, work/frames/*.png

The held-out frames are whole spans of time. No other picture, of this round or of version 2, is within APART frames
of one. Nothing here knows what the labels will be.
"""
import collections
import random
from typing import Any

import cv2

from guard import is_near, reason_to_leave_out, rules_from
from places import CLIPS, DATA, FRAMES, NEW_CLIPS, WORK, picture_name, read, video_name, write

APART = 5  # frames between a held-out picture and any other
SPAN_FRAMES, SPAN_GAP = 45, 25  # a span is at most this long, and ends where the next picture is further than this
HELD_OUT_SHARE = 0.2
SPACING = {"missed": 3, "wrong": 3, "silent": 8, "seen": 12}  # frames between two pictures of a kind
MOST = {"missed": 32, "wrong": 18, "silent": 10}  # pictures of a kind for a clip
MOST_SEEN = {True: 26, False: 6}  # ordinary finds, for new clips and for clips of version 2
ELSEWHERE = 6  # pictures of a clip from anywhere in its video, most of them without a ball
# Kicks of clips whose stored runs have no look for the ball: (first frame, last frame), from the runs' cuts and contacts
KICKS = {
    "milan_como": [(1080, 1200), (2900, 3060), (3500, 3620), (4000, 4130)],
    "milan_frosinone": [(760, 900), (3780, 3950), (3000, 3400)],
    "ipswich_chelsea_2": [(180, 330), (1640, 1790), (2290, 2380)],
    "brazil": [(300, 430), (1600, 1740), (1880, 2030), (2430, 2540), (2560, 2680), (2760, 2890), (3000, 3130)],
}
KICK_SPACING = 12


def thinned(records: list[dict], spacing: int, most: int) -> list[dict]:
    """Frames at least `spacing` apart, spread evenly if there are too many."""
    kept: list[dict] = []
    for record in sorted(records, key=lambda record: record["frame"]):
        if not kept or record["frame"] - kept[-1]["frame"] >= spacing:
            kept.append(record)
    if len(kept) > most:
        kept = [kept[round(index * (len(kept) - 1) / (most - 1))] for index in range(most)]
    return kept


def spans_of(frames: list[int]) -> list[list[int]]:
    spans: list[list[int]] = []
    for frame in sorted(frames):
        if spans and frame - spans[-1][-1] <= SPAN_GAP and frame - spans[-1][0] <= SPAN_FRAMES:
            spans[-1].append(frame)
        else:
            spans.append([frame])
    return spans


def held_out_frames(records: list[dict], used_before: set[int], order: random.Random) -> set[int]:
    """About a fifth of a clip's pictures, as whole spans away from version 2's pictures."""
    free = [span for span in spans_of([record["frame"] for record in records])
            if not any(is_near(frame, used_before, APART) for frame in span)]
    order.shuffle(free)
    held: set[int] = set()
    for span in free:
        if len(held) >= HELD_OUT_SHARE * len(records):
            break
        if len(held) + len(span) <= 1.6 * HELD_OUT_SHARE * len(records):
            held |= set(span)
    return held


def main() -> None:
    mined, rules = read(WORK / "mined.json"), rules_from()
    before = collections.defaultdict(set)
    for picture in read(DATA / "training/ball_detector/work/labels.json"):
        before[video_name(picture["video"])].add(picture["frame"])
    chosen, dropped = [], collections.Counter()
    for clip, video in CLIPS.items():
        order = random.Random(clip)
        new = [record for record in mined if record["clip"] == clip and record["frame"] not in before[video]]
        dropped[clip, "already in version 2"] = sum(record["clip"] == clip for record in mined) - len(new)
        picked: list[dict[str, Any]] = []
        for kind in ("missed", "wrong", "silent", "seen"):
            most = MOST_SEEN[clip in NEW_CLIPS] if kind == "seen" else MOST[kind]
            taken = {record["frame"] for record in picked}
            picked += thinned([record for record in new if record["kind"] == kind
                               and not is_near(record["frame"], taken, 2)], SPACING[kind], most)
        capture = cv2.VideoCapture(str(DATA / "video" / video))
        length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        extra = [(frame, "kick") for first, last in KICKS.get(clip, []) for frame in range(first, last, KICK_SPACING)]
        extra += [(order.randrange(length), "elsewhere") for _ in range(ELSEWHERE)]
        for frame, kind in extra:
            if frame in before[video] or is_near(frame, [record["frame"] for record in picked], 2):
                continue
            reason = reason_to_leave_out(video, frame, rules)
            if reason:
                dropped[clip, "guard: " + reason] += 1
                continue
            picked.append(dict(video=video, clip=clip, frame=frame, kind=kind, id=picture_name(clip, frame),
                               best=[], sam3=[], path=[]))
        held = held_out_frames(picked, before[video], order)
        for record in picked:
            record["held_out"] = record["frame"] in held
            if not record["held_out"] and is_near(record["frame"], held, APART):
                dropped[clip, "too near a held-out picture"] += 1
                continue
            chosen.append(record)
        save_frames(capture, [record for record in chosen if record["clip"] == clip])
    write(WORK / "chosen.json", chosen)
    counts = collections.Counter((record["clip"], record["kind"], record["held_out"]) for record in chosen)
    for clip in CLIPS:
        kinds = ("missed", "wrong", "silent", "seen", "kick", "elsewhere")
        print("%-18s" % clip, {kind: "%d+%d" % (counts[clip, kind, False], counts[clip, kind, True]) for kind in kinds},
              {reason: count for (name, reason), count in dropped.items() if name == clip and count})
    print("training", sum(not record["held_out"] for record in chosen), "held out", sum(record["held_out"] for record in chosen))


def save_frames(capture: cv2.VideoCapture, records: list[dict]) -> None:
    """Reads the video from the start: jumping to a frame is not exact in every file."""
    FRAMES.mkdir(parents=True, exist_ok=True)
    wanted = {record["frame"]: record for record in records if not (FRAMES / (record["id"] + ".png")).exists()}
    for frame in range(max(wanted, default=-1) + 1):
        capture.grab()
        if frame in wanted:
            good, picture = capture.retrieve()
            assert good, wanted[frame]["id"]
            cv2.imwrite(str(FRAMES / (wanted[frame]["id"] + ".png")), picture)


if __name__ == "__main__":
    main()
