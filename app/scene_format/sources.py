"""The table of all files in the format: one row each. To add a scene, add a row."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT = Path(__file__).resolve().parents[2]
SCENES = PROJECT / "pipeline/live/out/scenes"  # the page's server answers /scenes/NAME.json from here


@dataclass(frozen=True)
class Source:
    """What one file is made from."""

    name: str
    title: str
    kind: Literal["live run", "built offline"]
    source: str  # the run's name in app/explorer/stored_runs.py, or the scene's file in SCENES
    video: str = ""  # only for a live run, which does not name its video
    passer_clip: str = ""  # only for an offline scene: the name of its clip in pipeline/passer/clip.py
    # Only for an offline scene that was corrected later: the folder under pipeline/passer/ with the scene
    # and the cameras to use instead (pipeline/passer/refit_scene.py). The scene in SCENES is then not read.
    corrected: str = ""
    # Only for an offline scene: the file under pipeline/passer/ with its players' toes, which add_toes.py
    # makes. Without it, or if the scene was built again since, there are no toes.
    toes: str = ""
    by_hand: list[str] = field(default_factory=list)
    # Only for an offline scene: {role: number}, read by eye from pictures. The same numbers are in
    # app/explorer/live.js, ABOUT.
    shirt_numbers: dict[str, int] = field(default_factory=dict)
    # Only for an offline scene: {role: name}, only names that the project's owner has confirmed.
    player_names: dict[str, str] = field(default_factory=dict)

    @property
    def file(self) -> Path:
        """Where the converted file goes."""
        return SCENES / (self.name + ".json")


# The runs are the ones the demo page opens first for each clip (app/explorer/show/clips.js).
SOURCES = [
    Source(
        "k3d-seriea-pass-all", "Serie A, Pavlovic's pass to Pulisic", "built offline",
        "seriea-pass-all",
        passer_clip="seriea",
        corrected="out_seriea_shot6_sides",
        toes="out_toes/seriea_sides/toes.json",
        by_hand=[
            "The picture of the pass was picked by eye in each view, and the views were lined up "
            "in time with it.",
            "Which player is the passer and which the scorer was checked by eye.",
            "Where the players' motion is cut into parts, and the limits for a wrong pose, were "
            "chosen by hand on this clip.",
        ],
        shirt_numbers={"defender 1": 5, "defender 2": 25, "defender 3": 4},
        player_names={"passer": "Pavlovic", "scorer": "Pulisic"}),
    Source(
        "k3d-yamal-all", "Lamine Yamal, all players", "built offline", "yamal-all",
        passer_clip="yamal",
        toes="out_toes/yamal/toes.json",
        by_hand=[
            "Who is who was checked by eye on cut-outs, and the shirt numbers were read by eye.",
            "One limit for following a player was widened by hand, after shirt number 13 showed "
            "that two tracks were one man.",
            "Where the players' motion is cut into parts was chosen by hand on this clip.",
        ],
        shirt_numbers={
            "scorer": 19, "teammate 1": 7, "teammate 2": 10, "defender 1": 17, "defender 2": 14,
            "defender 3": 8, "defender 4": 13, "defender 5": 22, "defender 6": 4,
        },
        player_names={"scorer": "Lamine Yamal"}),
    Source(
        "k3d-pulisic-all", "Pulisic, all players", "built offline", "pulisic-all",
        passer_clip="pulisic",
        corrected="out_pulisic_fitted",
        toes="out_toes/pulisic/toes.json",
        by_hand=[
            "Where the crosser is in each view was marked by eye, again after each time another "
            "player hides him.",
            "Who is who was checked by eye on cut-outs, and the shirt numbers were read by eye.",
            "Two limits for linking the players near the play were set by hand, after shirt "
            "numbers 5 and 9 showed that tracks were split or mixed.",
            "Where the players' motion is cut into parts, about when the ball bounces, and two "
            "limits for following the cameras were chosen by hand on this clip.",
            "Where a view shows too little to say where its camera looks, it has no camera; the "
            "limit for that was chosen by hand.",
            "Left and right of the legs were exchanged by eye in four short stretches: the scorer "
            "after his fall, and defenders 2, 3 and 5.",
        ],
        player_names={"scorer": "Pulisic"},
        shirt_numbers={
            "passer": 8, "scorer": 10, "keeper": 1, "teammate 1": 9, "teammate 2": 17,
            "defender 1": 2, "defender 2": 5, "defender 3": 8, "defender 4": 9, "defender 5": 17,
            "defender 6": 11, "defender 7": 22,
        }),
    Source(
        "k3d-modric-all", "New clip (nQh0yHggxbQ), all players", "built offline", "modric-all",
        passer_clip="modric",
        toes="out_toes/modric/toes.json",
        by_hand=[
            "Which shots show the goal was checked by eye, and one cut the live run missed was put "
            "in by hand.",
            "The cameras of the closest view start from pitch marks clicked by eye in nine "
            "pictures; all views were then fitted together.",
            "The picture of the shot in each view, and where the player who takes the free kick is "
            "in three pictures, were marked by eye.",
            "Who is who was checked by eye on cut-outs, and the shirt numbers were read by eye. "
            "That joined the keeper before and after his dive, and teammate 1 before and after "
            "the shot.",
            "How far the keeper's shirt may look different from one picture to the next was chosen "
            "by hand, and his first track was ended by hand where it went over to a defender.",
            "Where the ball's path and the players' motion are cut into parts, and how far the "
            "ball may lie from its own path, were chosen by hand on this clip.",
        ],
        shirt_numbers={
            "passer": 14, "scorer": 11, "keeper": 40, "teammate 1": 9, "teammate 2": 20,
            "defender 1": 8, "defender 2": 9, "defender 3": 27, "defender 4": 30,
            "defender 5": 14,
        }),
    Source(
        "k3d-bellingham-all", "Bellingham, all players", "built offline", "bellingham-all",
        passer_clip="bellingham",
        corrected="out_bellingham_fitted",
        toes="out_toes/bellingham/toes.json",
        by_hand=[
            "In which shots the goal is shown at full speed was checked by eye, and the picture of "
            "the kick was set by eye in every view; the live run had it six pictures late in one.",
            "The camera of the view from behind the goal starts from points on the goal and the "
            "paint, marked by eye in six pictures; all views were then fitted together.",
            "Where the player who heads the ball and the scorer are in each view was marked by "
            "eye, again after each time another player hides them, and those stretches were left "
            "out by hand.",
            "Who is who was checked by eye on cut-outs, and the shirt numbers were read by eye. "
            "In the crowd that joined pieces of four mixed tracks, defenders 16, 21, 11 and 22, "
            "and one view's pictures of teammate 3 were left out where they show his opponent.",
            "Shot 7 is used until 0.45 s: then it swings so fast that the players are smeared.",
            "Where the ball's path and the players' motion are cut into parts was chosen by hand "
            "on this clip.",
            "Left and right of defender 3's legs were exchanged by eye in one stretch of 0.2 s.",
        ],
        player_names={"scorer": "Bellingham"},
        shirt_numbers={
            "passer": 6, "scorer": 10, "keeper": 1, "teammate 1": 4, "teammate 2": 9,
            "teammate 3": 17, "teammate 4": 5, "teammate 5": 7, "teammate 6": 2,
            "defender 1": 21, "defender 2": 3, "defender 3": 16, "defender 4": 7,
            "defender 5": 6, "defender 6": 14, "defender 7": 2, "defender 8": 11,
            "defender 9": 22,
        }),
    Source(
        "k3d-ronaldo-all", "Ronaldo, all players", "built offline", "ronaldo-all",
        passer_clip="ronaldo",
        corrected="out_ronaldo_fitted",
        toes="out_toes/ronaldo/toes.json",
        by_hand=[
            "Which shots show the goal, how fast each one runs, and the picture of the kick in each "
            "view were set by eye. Shot 9 is used from 0.1 s before the kick: before that its camera "
            "swings too fast.",
            "All views were fitted together. How far the fit may move a camera from one picture to "
            "the next was chosen by hand on this clip.",
            "Where the player who crosses the ball and the scorer are was marked by eye in each view, "
            "again after each time another player hides them.",
            "Who is who was checked by eye on cut-outs, and the shirt numbers were read by eye. "
            "That joined pieces of the tracks of teammate 1, defender 6, the referee, and the keeper "
            "before and after his save.",
            "The poses of the scorer and of teammate 1 were left out in two short stretches each, "
            "where a defender in front of them was taken for them, and the referee's in three views "
            "where they are blurred.",
            "Where the ball's path and the players' motion are cut into parts was chosen by hand "
            "on this clip.",
        ],
        player_names={"scorer": "Ronaldo"},
        shirt_numbers={
            "passer": 2, "scorer": 7, "keeper": 1, "teammate 1": 17, "defender 1": 12,
            "defender 2": 3, "defender 3": 15, "defender 4": 22, "defender 5": 30, "defender 6": 2,
        }),
    Source(
        "k3d-pulisic", "Pulisic, bicycle kick", "live run", "run4-pulisic",
        "video/pulisic-bicycle-kick.mp4"),
    Source(
        "k3d-ronaldo", "Ronaldo, bicycle kick", "live run", "run3-ronaldo",
        "video/Nt8198a0acA/source.f616.mp4"),
    Source(
        "k3d-yamal", "Lamine Yamal", "live run", "yamal-ours",
        "video/7fq5-PfVlCg/source.f299.mp4"),
    Source(
        "k3d-seriea", "Serie A shot", "live run", "run7-seriea",
        "video/4ow3pfN9g88/source.mp4"),
    Source(
        "k3d-bellingham", "Bellingham, bicycle kick", "live run", "run4-bellingham",
        "video/yfbTTmvIGG0/source.mp4"),
    Source(
        "k3d-vinicius", "Vinícius", "live run", "run7-vinicius",
        "video/PfofPAS4M2I/source.mp4"),
    Source(
        "k3d-debruyne", "De Bruyne", "live run", "run7-debruyne",
        "video/RNVDMLhgVbk/source.f137.mp4"),
    Source(
        "k3d-nqh0yhggxbq", "New clip (nQh0yHggxbQ)", "live run", "nQh0yHggxbQ",
        "video/nQh0yHggxbQ/source.mp4"),
]
SOURCE_BY_NAME = {source.name: source for source in SOURCES}


def chosen_sources(names: list[str]) -> list[Source]:
    """The rows asked for on the command line: `--all`, or names."""
    if names == ["--all"]:
        return SOURCES
    unknown = [name for name in names if name not in SOURCE_BY_NAME]
    if unknown or not names:
        raise SystemExit("give --all or some of: " + ", ".join(SOURCE_BY_NAME))
    return [SOURCE_BY_NAME[name] for name in names]
