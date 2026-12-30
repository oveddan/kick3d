"""pipeline/live/out/scenes/seriea-pass-all.json: the long scene as it stands, plus the men of others.py.

The long scene is only read. A man of the other team than the scorer is a "defender", anybody else a
"teammate". One team wears white, `scorer_wears_white` in clip.py says which. They are numbered by
how near they came to the ball or the scorer. In Serie A all of them wear white.
"""
from collections import Counter

from shared import OUT, np
from clip import CLIP
from file_io import read_json, write_json
from long import count_missing_joints, joint_misses_cm
from long_follow import is_other_team
from long_scene import (
    MadePlayer, check_player, describe_views, find_gaps, middle_and_worst,
    player_from_stretches, seconds_covered)
from scene_types import JsonDict, Scene, ScenePlayer

# The passer, the scorer and the keeper; without a long pass there is no passer.
PLAYERS_IN_LONG_SCENE = len(CLIP.followed_players) + 1
# By whether some were linked by hand (`tracks_by_eye` in clip.py).
HOW_LINKED = {
    False: "nobody picked by hand",
    True: "with mixed tracks put together by eye, by shirt number",
}


def main() -> None:
    """Adds the men to the long scene and writes the new scene."""
    scene = read_json(CLIP.base_scene)
    assert len(scene["players"]) == PLAYERS_IN_LONG_SCENE
    motions = read_json(OUT / "others.json")
    spots = read_json(OUT / "others_who.json")["men"]
    facts = {}
    seen_again = None
    men_of_side = Counter()
    for man, motion in motions.items():
        role = CLIP.roles_by_eye.get(man)
        if role is None:
            side = "defender" if is_other_team(shirt_brightness(spots[man])) else "teammate"
            men_of_side[side] += 1
            role = "%s %d" % (side, men_of_side[side])
        seen_stretches = [stretch for stretch in motion["stretches"] if stretch["times"]]
        made = player_from_stretches(role, seen_stretches)
        if not made.player["times"]:
            print(role, "no body at all")
            continue
        check_player(made.player)
        own_facts = describe_man(made, motion, spots[man])
        print(role, own_facts)
        if role == "keeper":
            join_player(find_player(scene, role), made.player)
            seen_again = dict(man=man, **own_facts)
        else:
            facts[role] = own_facts
            scene["players"].append(made.player)
    scene["quality"]["others"] = dict(
        what="others_follow.py and others.py: found by the detector near the ball and the scorer, "
             "matched across views by where they stand, %s; same cameras, "
             "clocks and motion step as the others" % HOW_LINKED[bool(CLIP.tracks_by_eye)],
        men=facts,
    )
    if seen_again:
        scene["quality"]["others"]["keeper_seen_again"] = seen_again
    write_json(CLIP.all_scene, scene)


def find_player(scene: Scene, role: str) -> ScenePlayer:
    """The player already in the scene with this role."""
    return next(player for player in scene["players"] if player["role"] == role)


def join_player(player: ScenePlayer, seen_again: ScenePlayer) -> None:
    """Adds an earlier or later sighting of the same man; it must not overlap what he has."""
    is_earlier = seen_again["times"][0] < player["times"][0]
    first, second = (seen_again, player) if is_earlier else (player, seen_again)
    for key in ("times", "joints", "track"):
        player[key] = first[key] + second[key]
    check_player(player)


def describe_man(made: MadePlayer, motion: JsonDict, spots: list[JsonDict]) -> JsonDict:
    """How much of a man there is and how well it was seen, for the scene's `quality`.

    motion: his entry in out/others.json; spots: where others_follow.py met him.
    """
    times = made.player["times"]
    return dict(
        first=times[0],
        last=times[-1],
        instants=len(times),
        seconds=seconds_covered(times),
        gaps=find_gaps(times),
        **describe_views(made.rows),
        joints_miss_cm=middle_and_worst(joint_misses_cm(made.rows)),
        joints_missing=count_missing_joints(made.player["joints"]),
        verdicts=[stretch["verdict"] for stretch in motion["stretches"] if stretch["times"]],
        nearest_to_ball_or_scorer_m=round(min(spot["near"] for spot in spots), 1),
        shirt_darkest_channel=round(shirt_brightness(spots)),
        pictures_with_an_overlap=motion["overlap_pictures"],
        left_out_as_another_man=count_by_shot(motion["another_man"]),
        left_out_too_far_from_his_own_body=count_by_shot(motion["over_wrong"]),
    )


def shirt_brightness(spots: list[JsonDict]) -> float:
    """The middle of the darkest colour channel of his shirt over all sightings, 0 to 255."""
    return float(np.median([min(view["bgr"]) for spot in spots for view in spot["views"].values()]))


def count_by_shot(by_shot: dict[str, list]) -> dict[str, int]:
    """{shot: how many entries it has}."""
    return {shot: len(entries) for shot, entries in by_shot.items()}


if __name__ == "__main__":
    main()
