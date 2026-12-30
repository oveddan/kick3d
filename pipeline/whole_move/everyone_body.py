"""Everybody near the play, step 3: one man's 3D body, by the step of the scorer and the passer. EVERYONE.md.

    step.py everyone_body MAN

KICK3D_WHOLE_MOVE is his own folder. bodies.py begins from one instant, for the passer the pass. A man who touches
nothing has none, so it is the instant at which the most views have him, the one nearest the shot among those. The
motion step goes out from there and ends where too little of him is seen for a while; what is left before and after
is made as another piece, from an instant of its own.

Every piece is judged by itself, by the rules of the goalkeeper: not drawn from the instant at which his limbs no
longer hold (`limbs_give_way`), and verdicts.py's verdict for a man. Those want his body all round his touch; here that
is the middle of the piece, so a piece shorter than 0.4 s is refused. Refused pieces are not drawn. Writes body.json.
"""
import sys
from collections.abc import Iterator

import clip
import bodies
import goalkeeper
import verdicts
from shared import OUT, np
from clip import CLIP
from file_io import read_json, read_pickle, write_json, write_pickle
from verdict_rules import worst_of
from views import SHOTS, load_cameras, nearest_frame, seconds_from_shot

BEGINNINGS = 4  # instants tried for a piece
APART = 0.3  # seconds between two of them
STEP = 0.04
SHORTEST = 2 * verdicts.ROUND_TOUCH + STEP  # seconds of a piece worth making
MOST_PIECES = 6
SIDE_BY_SIDE = ("times", "joints", "rows")


def between(poses: dict, start: float, end: float) -> dict:
    """His poses within a time."""
    return {shot: {frame: record for frame, record in in_shot.items()
                   if start <= seconds_from_shot(shot, frame) <= end} for shot, in_shot in poses.items()}


def beginnings(poses: dict) -> Iterator[float]:
    """The instants to begin from, best first."""
    def views_at(seconds: float) -> int:
        return min(sum(nearest_frame(shot, each) in poses[shot] for shot in SHOTS)
                   for each in (seconds - verdicts.ROUND_TOUCH, seconds, seconds + verdicts.ROUND_TOUCH))

    seen = {round(float(seconds), 3): views_at(seconds) for seconds in np.arange(CLIP.earliest, CLIP.latest, STEP)}
    left = sorted((seconds for seconds, count in seen.items() if count >= 2),
                  key=lambda seconds: (-seen[seconds], abs(seconds)))
    for _ in range(BEGINNINGS):
        if not left:
            return
        yield left[0]
        left = [seconds for seconds in left if abs(seconds - left[0]) >= APART]


def make_piece(name: str, poses: dict, state: dict) -> dict | None:
    """The motion round the best instant, or None."""
    write_pickle(OUT / ("long_joints2_%s.pkl" % name), poses)
    for begun in beginnings(poses):
        write_json(clip.STATE_FILE, dict(state, pass_time=begun))
        made = bodies.make(name)
        if made["times"]:
            return dict(made, begun=begun)
    return None


def judge(name: str, whole: dict) -> dict:
    """What of a piece is drawn, and its verdict."""
    made, limbs = whole, goalkeeper.limbs_give_way(whole)
    if limbs["cut_at"] is not None:
        made = goalkeeper.cut_after(whole, limbs["instants_kept"])
        verdicts.say(name, "rough", "limbs not holding from %.2f to %.2f s: not drawn there" % (
            limbs["cut_at"], whole["times"][-1]))
    middle = (made["times"][0] + made["times"][-1]) / 2 if made["times"] else 0.0
    verdicts.judge_man(name, made, middle)
    counts = [len(row["views"]) for row in made["rows"]]
    if counts and np.median(counts) < goalkeeper.VIEWS_FOR_GOOD:
        verdicts.say(name, "rough", "mostly only two views see him from %.2f to %.2f s, so nothing checks them" % (
            made["times"][0], made["times"][-1]))
    said = verdicts.read()[name]
    return dict(whole=whole, made=made, limbs=limbs, begun=whole["begun"],
                verdict=said["verdict"], why=[why.replace("the touch at", "the middle at") for why in said["why"]])


def make_pieces(man: str, poses: dict) -> list[dict]:
    """All pieces, in order of time."""
    state, left, pieces = read_json(clip.STATE_FILE), [(CLIP.earliest, CLIP.latest)], []
    while left and len(pieces) < MOST_PIECES:
        start, end = left.pop(0)
        name = "%s_%d" % (man, len(pieces) + 1)
        whole = make_piece(name, between(poses, start, end), state) if end - start >= SHORTEST else None
        if whole is None:
            continue
        pieces.append(dict(judge(name, whole), name=name))
        left += [(start, whole["times"][0] - STEP), (whole["times"][-1] + STEP, end)]
    write_json(clip.STATE_FILE, state)
    return sorted(pieces, key=lambda piece: piece["whole"]["times"][0])


def joined(motions: list[dict]) -> dict:
    """Pieces as one motion."""
    return {name: [each for motion in motions for each in motion[name]] for name in SIDE_BY_SIDE}


def all_in_all(pieces: list[dict]) -> dict:
    """What is drawn of him, and the verdict on it."""
    drawn = [piece for piece in pieces if piece["verdict"] != "refused"]
    gone = ["not drawn from %.2f to %.2f s: %s" % (
        piece["whole"]["times"][0], piece["whole"]["times"][-1], piece["why"][0])
        for piece in pieces if piece["verdict"] == "refused"]
    if not drawn:
        return dict(made=dict(times=[], joints=[], rows=[]), verdict="refused",
                    why=gone or ["no motion of %.1f s could be made from two views" % (2 * verdicts.ROUND_TOUCH)])
    made, given = joined([piece["made"] for piece in drawn]), [piece["verdict"] for piece in drawn]
    why = [each for piece in drawn for each in piece["why"]] + gone
    if (hole := verdicts.longest_hole(made["times"])) > verdicts.LONGEST_BODY_HOLE:
        given.append("rough")
        why.append("a hole of %.2f s in his motion" % hole)
    return dict(made=dict(made, verdict=worst_of(given), why=why), verdict=worst_of(given), why=why)


def main() -> None:
    """Makes it, cuts it, judges it."""
    man = sys.argv[1]
    verdicts.FILE.unlink(missing_ok=True)
    pieces = make_pieces(man, read_pickle(clip.FOLDER / ("long_joints2_%s.pkl" % man)))
    kept: dict = {shot: {} for shot in SHOTS}
    for piece in pieces:
        for shot, poses in read_pickle(OUT / ("kept_%s.pkl" % piece["name"])).items():
            kept[shot].update(poses)
    write_pickle(OUT / ("kept_%s.pkl" % man), kept)
    whole = joined([piece["whole"] for piece in pieces])
    result = dict(all_in_all(pieces), man=man, whole=whole, pieces=[dict(
        {key: piece[key] for key in ("name", "begun", "limbs", "verdict", "why")},
        first=piece["whole"]["times"][0], last=piece["whole"]["times"][-1],
        dropped=piece["whole"]["dropped"], poses=piece["whole"]["poses"]) for piece in pieces])
    write_json(clip.FOLDER / "body.json", result)
    print(man, result["verdict"], result["why"])
    for piece in result["pieces"]:
        print("  ", piece)
    if whole["times"]:
        middle = pieces[0]["begun"]
        goalkeeper.draw_check(load_cameras(), kept, whole, middle)


if __name__ == "__main__":
    main()
