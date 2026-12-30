"""Step 4: the views' clocks from the scorer's joints, and whether the views agree at all.

The fit is pipeline/passer/window_clocks.py's, in three steps:

1. Near the shot, where every view starts from the man the live run knows. If the lines of sight to
   his joints still pass each other by more than MOST_MISS_CM in some view, that view's camera,
   contact or speed is wrong: the view without which the others agree best is left out, and so on.
   With fewer than FEWEST_VIEWS left the whole move is refused.
2. Outwards from the shot: where a view's lines leave those of the others, it has gone over to
   another man, and its track is cut there. With two views nobody can say which: both are cut.
3. The clocks once more, from what is left, again only near the shot: further away he moves slowly, and a
   camera that is off by some centimetres then moves the clock by a picture or more.

Writes clocks.json, the cut tracks into long_joints.pkl, and the views left out into state.json.
"""
import clip
import window_clocks
from shared import OUT, np
from clip import CLIP
from file_io import read_json, read_pickle, write_json, write_pickle
from tell import LAPTOP, tell
from verdicts import refuse_all, say
from views import SHOTS, speed_of

MOST_MISS_CM = 4.0  # the middle miss of a view; 0.8 to 1.8 where all is well
MOST_TOLD_CM = 200.0  # a larger miss says nothing but that they do not agree
FEWEST_VIEWS = 2
NEAR_SHOT = 0.45  # seconds each way
INSTANT = 0.04  # seconds from one instant of step 2 to the next
ANOTHER_MAN = 0.12  # metres: lines to his joints that miss by more are to two men
IN_A_ROW = 3  # instants


def fit(views: window_clocks.Views, shots: tuple[int, ...],
        seconds_each_way: float) -> tuple[dict, dict]:
    """The clocks of these views, and each one's middle miss in centimetres."""
    window_clocks.SHOTS = shots
    reach = round(seconds_each_way * CLIP.frames_per_second)
    window_clocks.FIRST_CLOCK, window_clocks.LAST_CLOCK = -reach, reach + 1
    speed = {shot: speed_of(shot) for shot in shots}
    try:
        late, _ = views.fit(speed)
    except SystemExit:  # no instant at which two of them see him
        return {shot: 0.0 for shot in shots}, {shot: np.inf for shot in shots}
    misses = views.misses(late, speed)
    middle = {}
    for place, shot in enumerate(shots):
        seen = misses[:, place][~np.isnan(misses[:, place])]
        middle[shot] = 100 * float(np.median(seen)) if len(seen) else np.inf
    return late, middle


def disagreement(views: window_clocks.Views, seen: dict) -> float:
    """How far the worst view's lines pass from the others', the middle of the joints; metres."""
    if len(seen) < 2:
        return 0.0
    window_clocks.SHOTS = tuple(seen)
    return float(np.median(views.misses_of_instant(seen).max(0)))


def on_another_man(views: window_clocks.Views, seen: dict) -> list[int]:
    """The views that do not look at the same man as the others; all of them if nobody can say."""
    if disagreement(views, seen) <= ANOTHER_MAN:
        return []
    if len(seen) > 2:
        without = {shot: disagreement(views, {each: seen[each] for each in seen if each != shot})
                   for shot in seen}
        odd = min(without, key=without.get)
        if without[odd] <= ANOTHER_MAN:
            return [odd]
    return list(seen)


def cut_tracks(views: window_clocks.Views, shots: tuple[int, ...], late: dict) -> dict:
    """Step 2. Cuts `views.poses`; returns {shot: [seconds of the cut, ...]}."""
    cuts: dict[int, list[float]] = {}
    for direction in (-1, 1):
        followed, in_a_row = set(shots), dict.fromkeys(shots, 0)
        end = CLIP.earliest if direction < 0 else CLIP.latest
        for step in range(1, int(abs(end) / INSTANT) + 1):
            seconds = direction * step * INSTANT
            seen = {}
            for shot in sorted(followed):
                moment = CLIP.kick_frame[shot] + (
                    seconds * CLIP.frames_per_second - late[shot]) / speed_of(shot)
                lines = window_clocks.directions_at(
                    views.cameras[shot], views.poses[shot], moment)
                if lines is not None:
                    seen[shot] = lines
            others_man = on_another_man(views, seen)
            for shot in seen:
                in_a_row[shot] = in_a_row[shot] + 1 if shot in others_man else 0
                if in_a_row[shot] < IN_A_ROW:
                    continue
                since = seconds - direction * (IN_A_ROW - 1) * INSTANT
                frame = CLIP.kick_frame[shot] + (
                    since * CLIP.frames_per_second - late[shot]) / speed_of(shot)
                views.poses[shot] = {
                    each: pose for each, pose in views.poses[shot].items()
                    if (each - frame) * direction < 0}
                cuts.setdefault(shot, []).append(round(since, 2))
                followed.discard(shot)
    return cuts


def why_no_agreement(miss_cm: float) -> str:
    """The reason, for a page. An endless miss means that there was nothing to compare."""
    if np.isinf(miss_cm):
        return "no two views have the scorer at the same moment near the shot"
    if miss_cm > MOST_TOLD_CM:
        return "no two views agree on where the scorer is"
    return ("the views do not agree on where the scorer is (lines of sight miss by %.0f cm, "
            "at most %.0f allowed), whichever are left out" % (miss_cm, MOST_MISS_CM))


def main() -> None:
    """Leaves views out until the others agree, then cuts the tracks."""
    if len(SHOTS) < FEWEST_VIEWS:
        refuse_all("fewer than two views of the shot are usable")
    views, shots, dropped = window_clocks.Views(), tuple(SHOTS), {}
    late, middle = fit(views, shots, NEAR_SHOT)
    print("all views: late", rounded(late), "miss, cm", rounded(middle), flush=True)
    first_middle = dict(middle)
    while max(middle.values()) > MOST_MISS_CM and len(shots) > FEWEST_VIEWS:
        tried = {shot: fit(views, tuple(each for each in shots if each != shot), NEAR_SHOT)
                 for shot in shots}
        worst = min(tried, key=lambda shot: max(tried[shot][1].values()))
        dropped[worst] = "its camera, clock or man does not agree with the other views"
        shots = tuple(each for each in shots if each != worst)
        late, middle = tried[worst]
        print("without shot", worst, "late", rounded(late), "miss, cm", rounded(middle), flush=True)
    if max(middle.values()) > MOST_MISS_CM:
        refuse_all(why_no_agreement(max(middle.values())))
    cuts = cut_tracks(views, shots, late)
    print("tracks cut at", cuts)
    late, middle = fit(views, shots, NEAR_SHOT)
    print("in the end: late", rounded(late), "miss, cm", rounded(middle), flush=True)
    joints = read_pickle(OUT / "long_joints.pkl")
    joints["scorer"] = {shot: views.poses[shot] for shot in shots}
    write_pickle(OUT / "long_joints.pkl", joints)
    state = read_json(clip.STATE_FILE)
    state["shots"] = list(shots)
    state["left_out"].update({str(shot): why for shot, why in dropped.items()})
    write_json(clip.STATE_FILE, state, indent=1)
    write_json(OUT / "clocks.json", dict(
        late=late, how="the scorer's joints", middle_miss_cm=rounded(middle),
        all_views_miss_cm={shot: None if np.isinf(miss) else round(miss, 1)
                           for shot, miss in first_middle.items()},
        dropped=dropped, tracks_cut_at=cuts), indent=1)
    if len(shots) == FEWEST_VIEWS:
        for part in ("ball", "scorer"):
            say(part, "rough", "only two views agree, so nothing checks them")
    tell("whole_clocks", LAPTOP, "The views are lined up in time by the scorer's joints.",
         late={shot: frames / CLIP.frames_per_second for shot, frames in late.items()},
         miss_cm=middle, used=shots, left_out=state["left_out"])
    print("used", shots, "of", CLIP.shots)


def rounded(values: dict) -> dict:
    """For the terminal."""
    return {shot: round(value, 2) for shot, value in values.items()}
