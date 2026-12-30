"""Which clip the scripts in this folder work on, and everything that is set for one clip only.

Serie A is the default. Another clip is chosen with an environment variable, which also reaches the
worker processes:

    KICK3D_CLIP=yamal pipeline/workflow/.venv/bin/python -B pipeline/passer/long_cameras.py
"""
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENES = ROOT / "live/out/scenes"


# {frame: ([(a corner, metres; its pixel)], [(name of a painted line, pixels along it)])}.
MarkedPictures = dict[int, tuple[list[tuple[tuple, tuple]], list[tuple[str, list[tuple]]]]]


@dataclass(frozen=True)
class Clip:
    """The settings of one clip. Frames count from 0 in the video; seconds are from the shot on
    goal unless said otherwise; a "shot" of the video is a stretch from one camera."""

    video: Path
    run: Path  # the stored run of the live chain that everything starts from
    out: Path  # where the scripts write
    frames_per_second: float
    shots: tuple[int, ...]  # the shots used, one for each camera place
    kick_frame: dict[int, int]  # {shot: the picture of the shot on goal}
    shot_range: dict[int, tuple[int, int]]  # {shot: (first, last frame) that may be used}
    # ---- The clock all views share. Its zero is one moment known in every view.
    clock_zero_frame: dict[int, int]  # {shot: the picture of that moment}
    clock_zero_time: float  # seconds from the shot on goal
    # ---- Players.
    followed_players: tuple[str, ...]  # those followed one by one (long_follow.py)
    # {player: (start, end, the instant his motion is counted from)}, seconds: his whole stretch
    whole_stretches: dict[str, tuple[float, float, float]]
    # {player: the parts of it that are also made by themselves, (start, end)}
    parts: dict[str, list[tuple[float, float]]]
    # ---- The ball (goal_look.py, goal_ball.py): metres, seconds from the shot on goal.
    # {shot: the exact frame at which the foot meets the ball}; None: worked out from the clocks.
    contact_frame: dict[int, float] | None
    launch_place: tuple[float, float, float]  # as it leaves the foot, from the stored run
    launch_velocity: tuple[float, float, float]
    every_frame_until: float  # after the shot: every picture up to here, then every second one
    last_ball_time: float
    free_flight: tuple[float, float]  # nothing touches it between these
    # Where its path is cut: a speed is never worked out across one of these.
    ball_cuts: list[float]
    most_ball_calls: int  # paid calls allowed in one run
    # ---- The ball in the goal (window_net.py), only for clips without a long pass.
    last_net_time: float  # seconds: the ball is followed up to here
    net_views: tuple[int, ...]  # the shots that see into the goal
    not_the_ball: tuple[float, float, float] | None  # metres: something else white near the goal
    # ---- The goalkeeper (keeper.py), seconds.
    keeper_stretch: tuple[float, float]  # everything that two views see of him
    keeper_parts: list[tuple[float, float]]
    # Parts that start after the first number are made with these views only.
    keeper_late_views: tuple[float, tuple[int, ...]]
    # ---- The other players near the play (others_who.py, others_joints.py), seconds.
    first_instant: float  # the instants at which people are looked for
    last_instant: float
    earliest: float  # the ends of what the views cover
    latest: float
    longest_unseen: float  # between two instants at which a man is met (others_linking.py)
    most_people_calls: int  # paid calls allowed in one run
    base_scene: Path  # the scene with the players and the ball that the others are added to
    all_scene: Path  # the scene with everybody
    # ---- Only for some clips.
    # Whether a white shirt and another one are never linked as one man (others_linking.py).
    link_by_shirt: bool = False
    # {player: [(shot, start, end)]}, seconds: when one view alone has him (long_scene.py)
    one_view_stretches: dict[str, list[tuple[int, float, float]]] = field(default_factory=dict)
    # Seconds: window_ball.py searches back to here, window_early.py on from there to `earliest`;
    # None: window_ball.py does it all.
    first_search_to: float | None = None
    # {shot: (first, last frame)} that window_cameras.py fits the place and lens to; empty:
    # `shot_range`. long_cameras.py carries the cameras on from there.
    fitted_range: dict[int, tuple[int, int]] = field(default_factory=dict)
    # {shot: frames that are a copy of the one before}: where the video was slowed for an instant.
    # Such a frame takes no time on the shared clock (views.py).
    repeated_frames: dict[int, tuple[int, ...]] = field(default_factory=dict)
    # {shot: its share of real speed}, for a slow-motion shot: 0.5 is half as fast. Shots that are not
    # named here are at real speed.
    shot_speed: dict[int, float] = field(default_factory=dict)
    # {player: {shot: [(frame, box round him there), ...]}}, by eye: where he is followed from
    # (long_follow.py), more than once if somebody hides him in between. Not needed for the scorer,
    # whom the stored run knows at the shot.
    start_boxes: dict[str, dict[int, list[tuple[int, tuple[int, int, int, int]]]]] = field(
        default_factory=dict)
    # {player: {shot: ((first, last frame), ...)}}, by eye: where somebody else hides him, and the
    # poses found are that man's (long_follow.py).
    hidden_in_view: dict[str, dict[int, tuple[tuple[int, int], ...]]] = field(
        default_factory=dict)
    # {player: [(start, end, middle), ...]}: stretches on the far side of a moment in which only one
    # view sees him, at which the motion of the whole stretch ends (long.py).
    more_stretches: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    # Whether the passer's motion starts from the body body.py made at the pass; if not, long.py
    # makes one from his poses.
    passer_body_stored: bool = False
    # Whether the scorer's pose is also looked for with the picture on its side: for a man in the
    # air.
    scorer_on_his_side: bool = False
    # Whether the followed players wear white and the other team dark, not the other way round.
    scorer_wears_white: bool = False
    # Seconds: the ball bounces on the grass between the shot and the goal, so its way there is not
    # one flight. free_flight then starts after it.
    bounce_time: float | None = None
    # What the ball meets between the shot and the end, in this order (window_net.py finds them).
    ball_events: tuple[str, ...] = ("post", "net")
    # What the scene says of its ball and its views after the counts, by eye; window_scene.py fills in
    # the numbers in braces (`numbers_for_note`).
    note_on_ball: str = ""
    # What a turn or zoom by a thousandth weighs in fit_views.py, like the square of an error in
    # pixels. Very light; more where a close view shows no paint and only one man.
    camera_hold: float = 1e-4
    fit_step: float = 0.12  # seconds between the instants fit_views.py solves
    # Whether fit_views.py leaves out a view's cameras where its pictures show too little to hold
    # them (`held_frames`): the crowd, or little paint and nobody another view sees.
    leaves_out_loose_cameras: bool = False
    # {shot: (first, last frame)}: the part of a view that a corrected scene uses, where a fast pan
    # smears the rest. The fit itself has all of it, as the ball still tells the clock there
    # (refit_scene.py).
    clear_range: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Whether others.py leaves out poses in the other team's shirt, for a clip in which one team
    # wears white and the other a strong colour: a man followed onto an opponent in several views at
    # once fits his own, wrong body well.
    leaves_out_other_shirts: bool = False
    # Whether others.py makes a man's motion on both sides of a break in it.
    goes_on_after_break: bool = False
    # {a later track of others_follow.py: the track it goes on with}, seen by eye.
    same_men: dict[str, str] = field(default_factory=dict)
    # Who a man of others_follow.py is, where his shirt's brightness cannot say: {man: role}. "keeper"
    # is the scene's keeper, seen again after his own track ends.
    roles_by_eye: dict[str, str] = field(default_factory=dict)
    # Whether the ball counts in fit_views.py like a player. It is then no check on the cameras.
    ball_in_fit: bool = False
    # Pixels: an instant at which the fit moves one picture this much more or less than those round
    # it is left out (fit_views.py). None: all are kept.
    largest_jump_in_fit: float | None = None
    # A view with fewer sightings of the ball in the free flight than this keeps its clock.
    fewest_for_clock: int = 0
    # {man: ((track, first, last seconds), ...)}: a man put together, by his shirt number, from
    # pieces of the tracks others_follow.py finds; "u" tracks are those that do not count. For a
    # crowd, in which the nearest man may be another. No pieces: nobody to follow.
    tracks_by_eye: dict[str, tuple[tuple[str, float, float], ...]] = field(default_factory=dict)
    # ((nearest, furthest metres into the pitch), (the same along the goal line)): where everybody is
    # looked for (others_who.py), for a crowd or a ball that comes from far away. None: round the
    # ball and the scorer.
    people_area: tuple[tuple[float, float], tuple[float, float]] | None = None
    # {shot: its first and last picture}, where the stored run missed a cut (show_views.py).
    cuts_by_hand: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Whether the keeper is far off his line at the shot, on the way to the scorer (window_keeper.py).
    keeper_came_out: bool = False
    # Whether the colour of his shirt is taken from every view's own picture, for views whose colours
    # differ. Only if nobody else is near him at the shot (keeper_follow.py).
    keeper_colour_in_each_view: bool = False
    keeper_shirt_limit: float = 90  # SHIRT_COLOUR_LIMIT of keeper_follow.py
    # What the last touches before the shot are called, in order of time (window_scene.py). Those before
    # them stay without a name.
    touch_names: tuple[str, ...] = ("cross",)
    # What the keeper does with the ball, for the note on him in the scene.
    note_on_keeper: str = "he does not touch the ball"
    # Whether the ball bounces behind the goal line before the net has it (window_net.py).
    bounces_in_goal: bool = False
    # Whether the ball finders are asked for the ball in the net too, and not only what moves there.
    ask_finders_in_net: bool = False
    ball_stray: float = 0.3  # STRAY of window_net.py, metres
    # Whether such a point is then left out of window_ball.py's flight too.
    strays_leave_flight: bool = False
    # Bodies made for each picture of a full speed view (long.py). More than one for a video with few
    # pictures a second: a swinging foot is then too far from one picture to the next, and is taken
    # for a mistake. The views in slow motion have pictures in between.
    bodies_per_picture: int = 1
    # Metres in front of the goal line up to which the ball comes back out of the net.
    rolls_out_of_goal: float = 0.0
    # Seconds of the ball's path compared on each side of an event after the shot (touches.py uses
    # the same number). Shorter where two events, such as bounce and net, follow each other closely.
    net_event_window: float = 0.12
    ball_colour: str = "white"  # or "yellow" (motion_finder.py)
    # Following a camera (long_cameras.py): the most frames without painted lines to hold on to, and
    # the most pixels that putting it back on the lines may move the picture.
    longest_without_lines: int = 48
    most_moved_onto_lines: float = 15
    # How the motion step settles left against right (pipeline/live/sequence.py, `make`): "view", in each view
    # by itself; "window", from all views over the whole stretch, and then once more against the way
    # he is turned (long.py, limb_sides.py), so that his legs do not trade places; "both", the motion
    # of "view", with only the legs' left and right from "window".
    left_right_rule: str = "view"
    # {folder of the motion: {role: stretches in seconds from the shot}}: where long_scene.py
    # exchanges a man's legs, seen by eye to be the wrong way round in two views. The rules above
    # do not find all of them.
    legs_exchanged_by_hand: dict[str, dict[str, tuple[tuple[float, float], ...]]] = field(
        default_factory=dict)
    # {folder under pipeline/passer/ with a corrected copy of the clip's files (refit_scene.py): its
    # `left_right_rule`}
    corrected_folders: dict[str, str] = field(default_factory=dict)
    # {shot: (shot of the stored run, its picture)}: the stored camera that stands for this shot's
    # own, and the picture of this shot that it belongs to (shared.py). For a shot without one, and
    # for one whose stored kick is at the wrong moment.
    camera_from: dict[int, tuple[int, int]] = field(default_factory=dict)
    # {shot: (about where the camera stands, marks by eye)}: for a shot whose camera the stored run
    # refused (hand_camera.py). Its place and lens stay what the marks give.
    marked_pictures: dict[int, tuple[tuple[float, float, float], MarkedPictures]] = field(
        default_factory=dict)
    # Whether local contrast is raised before the background is followed (long_cameras.py): for a
    # view that shows little but grass.
    raise_contrast: bool = False
    # How often window_cameras.py carries a camera through its shot: the second time from the place
    # and lens fitted the first time, if it was lost before an end.
    times_carried: int = 1


SERIE_A = Clip(
    video=ROOT.parent / "video/4ow3pfN9g88/source.mp4",
    run=ROOT / "live/out/all-clips/seriea-trap/events.jsonl",
    out=ROOT / "passer/out",
    frames_per_second=50.0,
    shots=(0, 8, 6, 9),
    kick_frame={0: 282, 8: 3604, 6: 2794, 9: 4311},
    shot_range={0: (0, 535), 8: (3274, 4037), 6: (2521, 3030), 9: (4038, 4423)},
    # The pass, by eye (cameras.py, PASS). Its time is the middle of what the four views give.
    clock_zero_frame={0: 113, 2: 1329, 3: 1623, 6: 2625, 8: 3434, 9: 4141},
    clock_zero_time=-3.3694,
    followed_players=("passer", "scorer"),
    passer_body_stored=True,
    corrected_folders={"out_seriea_shot6": "view", "out_seriea_shot6_sides": "both"},
    whole_stretches={"passer": (-5.60, -1.90, -3.3694), "scorer": (-5.60, 2.70, 0.0)},
    # Cut by hand.
    parts={
        "passer": [(-5.60, -4.87), (-4.87, -3.07), (-3.07, -1.90)],
        "scorer": [
            (-5.60, -3.37), (-3.37, -1.60), (-1.60, -0.70), (-0.70, 0.24), (0.24, 1.40),
            (1.40, 2.60),
        ],
    },
    # The contact frame of the stored run, plus the start of the longer recording of the same view
    # (shot 8 is shot 2's recording 2105 frames later, shot 6 is shot 3's 1002 later: cameras.PASS),
    # plus the stored run's clock shift, which is the part of a frame after the point.
    contact_frame={0: 282 + 0.0, 8: 1498 + 2105 - 0.5, 6: 1792 + 1002 - 0.75, 9: 4311 - 0.25},
    launch_place=(12.2, 6.905, 0.069),
    launch_velocity=(-15.19, -9.04, 3.83),
    every_frame_until=1.5,
    last_ball_time=2.3,
    free_flight=(0.28, 1.14),
    # The trap, off the thigh, the shot, the keeper, the grass, the net (see goal_ball.py).
    ball_cuts=[-0.61, -0.30, -0.01, 0.23, 1.17, 1.54, 2.31],
    most_ball_calls=560,
    last_net_time=2.3,
    net_views=(0, 8, 6, 9),
    not_the_ball=None,
    keeper_stretch=(-1.95, 4.75),
    keeper_parts=[(-1.45, -1.0), (-1.0, -0.2), (-0.2, 0.34), (0.34, 1.0), (1.0, 2.3), (2.3, 4.75)],
    keeper_late_views=(2, (0, 8, 6)),  # shot 9 has ended by then
    first_instant=-1.5,
    last_instant=2.3,
    earliest=-5.4,
    latest=4.7,
    longest_unseen=0.65,  # up to two instants missed
    most_people_calls=150,
    one_view_stretches={
        "passer": [(8, -6.60, -5.63), (9, -1.94, 2.24)],
        "scorer": [(0, 2.66, 2.93), (0, 4.12, 4.40)],
    },
    base_scene=SCENES / "seriea-pass-long.json",
    all_scene=SCENES / "seriea-pass-all.json",
)

YAMAL = Clip(
    video=ROOT.parent / "video/7fq5-PfVlCg/source.f299.mp4",
    run=ROOT / "live/out/finder-check-yamal/events.jsonl",
    out=ROOT / "passer/out_yamal",
    frames_per_second=60000 / 1001,
    # All five are at full speed. The slow close-ups (3, 5, 7, 10, 11) have no camera.
    shots=(1, 4, 6, 8, 9),
    kick_frame={1: 733, 4: 2323, 6: 3066, 8: 3737, 9: 4000},
    # From the first picture after the cut to the last before the next; shot 1 from 9 s before the
    # shot on goal.
    shot_range={1: (194, 886), 4: (2133, 2458), 6: (2861, 3190), 8: (3597, 3879), 9: (3881, 4197)},
    # From 2 s before the shot on goal, where all five views have a picture.
    fitted_range={1: (613, 886), 4: (2203, 2458), 6: (2946, 3190), 8: (3617, 3879), 9: (3881, 4197)},
    # The shot on goal itself, as the stored run found it.
    clock_zero_frame={1: 733, 4: 2323, 6: 3066, 8: 3737, 9: 4000},
    clock_zero_time=0.0,
    followed_players=("scorer",),
    # To the end of shot 6, the first replay to end.
    # Shot 6 begins at -3.42, shot 4 at -3.17, shot 8 at -2.34, shot 9 at -1.99.
    whole_stretches={"scorer": (-3.42, 2.05, 0.0)},
    parts={"scorer": [(-3.42, -2.50), (-2.50, -1.60), (-1.60, -0.50), (-0.50, 0.25), (0.25, 1.15), (1.15, 2.05)]},
    contact_frame=None,
    launch_place=(24.357, 7.201, 0.097),
    launch_velocity=(-20.53, -12.61, 8.22),
    every_frame_until=1.3,
    last_ball_time=1.5,
    free_flight=(0.10, 0.80),
    # The scorer's touches while dribbling are not cut out: the ball is slow there. Then the shot, the
    # post and the net (window_net.py finds the times).
    ball_cuts=[-3.43, -0.01, 1.16, 1.46, 2.40],
    most_ball_calls=800,
    last_net_time=2.34,  # after this only shot 9 is left
    net_views=(4, 6, 8, 9),  # in shot 1 only noise was found there
    not_the_ball=(-1.22, -5.42, 0.02),  # equipment on the grass beside the goal, met by four views
    keeper_stretch=(-3.42, 2.05),
    # He stands and steps, then dives from about 0.7 s and lands.
    keeper_parts=[(-3.42, -2.50), (-2.50, -1.60), (-1.60, -0.60), (-0.60, 0.40), (0.40, 1.20), (1.20, 2.05)],
    keeper_late_views=(2.05, (1, 4, 6, 8, 9)),  # all views last to the end
    first_instant=-3.3,
    last_instant=2.0,
    first_search_to=-1.6,
    # From when he walks into the live angle to when the first replay begins.
    one_view_stretches={"scorer": [(1, -6.62, -3.43)]},
    earliest=-3.42,
    latest=2.05,
    # Up to three instants missed: with two, one defender came out as two men. The shirt number, 13,
    # showed by eye that they are one.
    longest_unseen=0.85,
    most_people_calls=300,
    base_scene=ROOT / "passer/out_yamal/base_scene.json",
    all_scene=SCENES / "yamal-all.json",
    note_on_ball=(
        "\"Post\" and \"net\" were found from the ball's path alone, as sudden changes of its "
        "velocity: at {post[t]:.2f} s it was going towards the post at {post[sideways_before]:.1f} "
        "m/s sideways and then away from it at {post[sideways_after]:.1f} m/s, "
        "{post[cm_from_post]:.0f} cm from the post's middle; the pictures show the same, off the "
        "inside of the post and in. At {net[t]:.2f} s the net slows it, and it touches the grass "
        "within a picture or two of that. The ball is still in the goal, falling, at "
        "{last_ball_time:.2f} s, when all views but one have ended. The views begin at different "
        "times: {views_begin} s. Before the second one there are no bodies, only the scorer's feet "
        "put on the grass through the one view (`one_view_ground`). The ball starts at "
        "{first_ball_time:.2f} s: before that only one view shows it."),
    # By each view alone, the legs of the defender with number 13 traded places at 1.7 s, where shot 8
    # loses him, those of number 4 at 0.9 s and the keeper's arms and legs in his dive.
    left_right_rule="window",
)

# Pulisic's bicycle kick with the cross before it. The US number 8 dribbles to the goal line on the
# far side and crosses, 1.95 s before the shot.
PULISIC = Clip(
    video=ROOT.parent / "video/pulisic-bicycle-kick.mp4",
    run=ROOT / "workflows_run/out/run4/pulisic/events.jsonl",
    out=ROOT / "passer/out_pulisic",
    frames_per_second=60.0,
    # Shots 10 and 11 were refused a camera by the stored run, the others show no kick.
    shots=(0, 7, 8, 9),
    kick_frame={0: 274, 7: 2665, 8: 3208, 9: 3656},
    # Shot 0 begins 4.6 s before the shot on goal, shot 9 fades in until about 4.7 s before it. The
    # other two go back further. Shot 9 is in slow motion after its last frame here.
    shot_range={0: (0, 400), 7: (2285, 2790), 8: (2826, 3345), 9: (3376, 3727)},
    clock_zero_frame={0: 274, 7: 2665, 8: 3208, 9: 3656},
    clock_zero_time=0.0,
    followed_players=("passer", "scorer"),
    whole_stretches={"passer": (-6.30, -2.24, -3.17), "scorer": (-3.72, 1.90, 0.0)},
    more_stretches={"passer": [(-2.23, -0.66, -1.45), (-0.65, 1.90, 0.65)]},
    parts={
        "passer": [(-6.30, -4.50), (-4.50, -3.20), (-3.20, -1.95), (-1.95, -0.60), (-0.60, 1.90)],
        "scorer": [(-3.70, -3.00), (-3.00, -1.50), (-1.50, -0.50), (-0.50, 0.25), (0.25, 1.90)],
    },
    contact_frame=None,
    launch_place=(7.291, -6.747, 1.748),
    launch_velocity=(-10.61, 15.49, -5.16),
    every_frame_until=1.2,
    last_ball_time=1.2,
    free_flight=(0.30, 0.88),  # from the bounce to the far post
    # The cross, the shot, the bounce, the far post, the net.
    ball_cuts=[-6.31, -1.95, -0.005, 0.27, 0.94, 1.21, 1.95],
    most_ball_calls=900,
    last_net_time=1.46,  # after it the net hides the ball in all views but one
    net_views=(0, 7, 8),
    not_the_ball=None,
    keeper_stretch=(-4.55, 1.90),
    keeper_parts=[(-4.50, -3.00), (-3.00, -1.50), (-1.50, 0.00), (0.00, 1.90)],
    keeper_late_views=(1.90, (0, 7, 8)),
    first_instant=-5.8,
    last_instant=1.8,
    earliest=-6.30,
    latest=1.90,
    longest_unseen=1.05,  # with 0.65 the man with number 5 was two men, one on top of the other
    link_by_shirt=True,  # without it the white 9 took the place of the dark 9 for a second
    most_people_calls=500,
    base_scene=ROOT / "passer/out_pulisic/base_scene.json",
    all_scene=SCENES / "pulisic-all.json",
    # Where nobody stands in front of him; in shot 8 also at the cross, where only his legs are
    # hidden, and in shots 0 and 8 after it.
    start_boxes={"passer": {
        0: [(84, (1322, 365, 1402, 478)), (177, (1080, 328, 1145, 442))],
        7: [(2475, (1455, 540, 1592, 732))],
        8: [(2928, (1411, 318, 1478, 407)), (3060, (1048, 246, 1100, 337)),
            (3084, (960, 246, 1008, 325)), (3099, (915, 236, 970, 330)),
            (3111, (882, 225, 925, 325))],
        9: [(3385, (1255, 400, 1615, 800))],
    }},
    scorer_on_his_side=True,
    corrected_folders={"out_pulisic_fitted": "view"},
    legs_exchanged_by_hand={"out_pulisic_fitted": {
        "scorer": ((0.84, 1.11),),  # sits on the grass, the left knee up
        "defender 2": ((-0.78, -0.37),),  # runs sideways
        "defender 3": ((-1.14, -0.99),),
        "defender 5": ((-1.98, -1.87),),  # the foot on the ground stays the same one after it
    }},
    fit_step=0.06,  # shot 7 swings after the ball so fast that the pictures blur
    leaves_out_loose_cameras=True,
    bounce_time=0.27,
    ball_events=("bounce", "post", "net"),
    note_on_ball=(
        "The two at the shot itself are among the fitted ones. The cross, the bounce "
        "({bounce[t]:.2f} s), the post ({post[t]:.2f} s) and the net ({net[t]:.2f} s) were found "
        "from the ball's path alone, as sudden changes of its velocity. The ball is still in the "
        "goal, in the net, at {last_ball_time:.2f} s, after which only one view sees it."),
    ball_colour="yellow",
    # Found by comparing each picture with the one before: nothing at all moves in these.
    repeated_frames={0: (112,), 7: (2614,), 9: (3615,)},
    # Shot 9 looks up at the ball for 1.1 s and sees only the crowd. Shot 7 swings round so fast,
    # blurred, that it is up to 50 pixels off after eight frames; three or four lines then agree to
    # within a pixel on where it looks.
    longest_without_lines=100,
    most_moved_onto_lines=60,
)

# A free kick just over the halfway line, played long over the defence to number 11, who takes it
# down and shoots past the keeper. The pass comes 3.65 s before the shot on goal.
MODRIC = Clip(
    video=ROOT.parent / "video/nQh0yHggxbQ/source.mp4",
    run=ROOT / "live/out/nQh0yHggxbQ/events.jsonl",
    out=ROOT / "passer/out_modric",
    frames_per_second=50.0,
    # All of the video shows this one goal. Shot 5 is the end of shot 11's recording (3823 frames
    # earlier). Shot 11 has a cut at 5945 that the stored run missed: what follows is shot 13 here,
    # close to the ball, whose camera the run refused. Shots 6 and 8 are slowed down, shot 7
    # sees hardly a painted line, and the camera of shot 9 travels along the roof of the stand;
    # every step here takes a camera to stand still.
    shots=(0, 11, 10, 13),
    # By eye.
    kick_frame={0: 386, 11: 5800, 10: 5114, 13: 6488},
    shot_range={0: (0, 544), 11: (5440, 5944), 10: (4750, 5280), 13: (6130, 6640)},
    camera_from={11: (5, 5800)},
    # Middles of the paint, of the posts and of the ring round the penalty spot.
    marked_pictures={13: ((52.0, -81.0, 19.0), {
        6370: ([((16.44, 20.10, 0), (1000, 14))],
               [("box_front", [(0, 516), (500, 268), (800, 115)]),
                ("arc", [(600, 305), (668, 375), (620, 455), (480, 525), (250, 580), (0, 621)])]),
        6387: ([((16.44, -7.28, 0), (118, 521)), ((16.44, 7.28, 0), (898, 133))],
               [("box_front", [(0, 577), (500, 330), (1160, 0)]),
                ("arc", [(600, 466), (800, 428), (940, 372), (1010, 333), (1050, 290),
                         (1066, 250), (1045, 205), (1000, 172), (950, 148)])]),
        6415: ([((16.44, 7.28, 0), (1322, 310))],
               [("box_front", [(0, 972), (380, 783), (760, 580), (1910, 12)]),
                ("arc", [(1420, 350), (1560, 435), (1640, 510), (1670, 575), (1640, 665),
                         (1520, 765), (1300, 862), (1000, 950), (600, 1033), (330, 1078)])]),
        6455: ([((11, 0, 0), (195, 667))],
               [("box_front", [(1410, 1070), (1660, 942), (1910, 828)])]),
        6470: ([((5.44, 9.10, 0), (420, 110)), ((11, 0, 0), (667, 752))],
               [("six_left", [(0, 68)]), ("six_front", [(0, 254)])]),
        6484: ([((5.44, 9.10, 0), (683, 193)), ((11, 0, 0), (903, 788))],
               [("six_left", [(0, 125)]), ("six_front", [(120, 404)])]),
        6500: ([((5.44, 9.10, 0), (1516, 508)), ((11, 0, 0), (1689, 959))],
               [("goal_line", [(60, 582), (1390, 110)]), ("six_front", [(20, 1062)])]),
        6530: ([((0.06, -3.72, 0), (454, 986)), ((0.06, -3.72, 2.5), (445, 488)),
                ((0.06, 3.72, 0), (1240, 731)), ((0.06, 3.72, 2.5), (1235, 264)),
                ((0.06, 9.10, 0), (1759, 568))],
               [("six_front", [(1460, 1080), (1700, 995), (1920, 918)])]),
        6620: ([((0.06, 20.10, 0), (783, 278)), ((5.44, 9.10, 0), (741, 618))],
               [("goal_line", [(0, 532), (1520, 27)]), ("six_front", [(0, 887)])]),
    })},
    clock_zero_frame={0: 386, 11: 5800, 10: 5114, 13: 6488},
    clock_zero_time=0.0,
    followed_players=("passer", "scorer"),
    whole_stretches={"passer": (-6.90, -2.00, -3.65), "scorer": (-2.50, 3.00, 0.0)},
    # He starts his run beside the picture of shot 0 and of shot 10.
    one_view_stretches={"scorer": [(11, -6.90, -2.50)]},
    parts={
        "passer": [(-6.90, -4.60), (-4.60, -3.00), (-3.00, -2.00)],
        "scorer": [(-2.50, -1.60), (-1.60, -0.40), (-0.40, 0.40), (0.40, 3.00)],
    },
    # At the pass. Shot 13 has no camera until 1.1 s after it, when he is out of the picture.
    start_boxes={"passer": {
        0: [(203, (1080, 385, 1143, 482))],
        11: [(5617, (1172, 300, 1232, 385))],
        10: [(4931, (975, 400, 1045, 508))],
        13: [],
    }},
    contact_frame=None,
    launch_place=(11.44, 2.169, 0.218),
    launch_velocity=(-23.85, 5.71, 2.04),
    every_frame_until=0.7,
    last_ball_time=0.7,
    free_flight=(0.04, 0.44),
    # The pass, the first touch, two bounces, the shot, the bounce behind the line, the net.
    ball_cuts=[-7.10, -3.65, -1.42, -1.22, -0.57, -0.01, 0.555, 0.645, 3.00],
    most_ball_calls=900,
    last_net_time=2.8,
    net_views=(0, 11, 10, 13),
    not_the_ball=None,
    # Later he gets up behind the defender with number 27, and the follower takes that man for him.
    keeper_stretch=(-2.00, 0.70),
    keeper_parts=[(-2.00, -1.00), (-1.00, 0.00), (0.00, 0.70)],
    keeper_late_views=(3.00, (0, 11, 10, 13)),
    first_instant=-6.8,
    last_instant=2.9,
    earliest=-6.90,
    latest=3.00,
    longest_unseen=0.85,
    link_by_shirt=True,
    goes_on_after_break=True,
    most_people_calls=700,
    base_scene=ROOT / "passer/out_modric/base_scene.json",
    all_scene=SCENES / "modric-all.json",
    camera_hold=0.05,
    fit_step=0.04,  # shot 13 swings from the scorer to the goal in 0.2 s
    ball_in_fit=True,
    cuts_by_hand={11: (5312, 5944), 13: (5945, 7155)},
    keeper_came_out=True,
    keeper_colour_in_each_view=True,
    # Small in shots 0 and 11, in light blue and pink; the man nearest him wears dark red.
    keeper_shirt_limit=120,
    # Both have the 9; for a second only one view showed him.
    same_men={"p12": "p3"},
    # p5 is the keeper getting up after his dive; p14 wears the referee's yellow.
    roles_by_eye={"p5": "keeper", "p14": "referee"},
    touch_names=("pass", "first touch"),
    ball_events=("bounce", "net"),
    bounces_in_goal=True,
    ask_finders_in_net=True,
    # What moves near the ball as it passes the keeper pulls it 15 to 20 cm off its path.
    ball_stray=0.15,
    strays_leave_flight=True,
    rolls_out_of_goal=1.2,
    net_event_window=0.08,
    note_on_ball=(
        "\"Bounce\" and \"net\" were found from the ball's path alone, as sudden changes of its "
        "velocity: the ball bounces behind the goal line at {bounce[t]:.2f} s and is stopped by the "
        "back of the net at {net[t]:.2f} s. The net throws it up and back out: it falls on the "
        "goal line and ends just in front of it, at {last_ball_time:.2f} s. The views begin at "
        "different times: {views_begin} s; shot 13 is a close view whose cameras were fitted to "
        "points marked by hand. From {first_ball_time:.2f} s to about 2.5 s before the shot only "
        "one view shows the scorer, so there is no body of him then, only his feet put on the "
        "grass through that view (`one_view_ground`)."),
    left_right_rule="window",
    # The cameras swing from the halfway line to the goal while the ball is in the air.
    longest_without_lines=100,
    most_moved_onto_lines=60,
    raise_contrast=True,
    times_carried=3,
)

BELLINGHAM = Clip(
    video=ROOT.parent / "video/yfbTTmvIGG0/source.mp4",
    run=ROOT / "workflows_run/out/run4/bellingham/events.jsonl",
    out=ROOT / "passer/out_bellingham",
    frames_per_second=60000 / 1001,
    # The other shots of the goal are slowed down (8, 9, 11), stop before the kick (5) or are too
    # close and fast for a camera (6).
    shots=(1, 2, 3, 4, 7, 10),
    # The stored run has shot 3 six frames later. The ball turns round at 1203.
    kick_frame={1: 646, 2: 944, 3: 1203, 4: 1384, 7: 2300, 10: 3384},
    camera_from={3: (3, 1209)},
    # Shot 2 begins 2.9 s before the shot on goal, as the throw-in leaves the hands. Shot 10 shows
    # the man who throws, and then the crowd until 1.5 s before the shot.
    shot_range={1: (466, 752), 2: (770, 1047), 3: (1048, 1310), 4: (1311, 1490),
                7: (2228, 2382), 10: (3290, 3500)},
    # Middles of the paint and of the posts. On the lines alone shot 10 slid along the goal line, and
    # missed the posts by 30 pixels.
    marked_pictures={10: ((46.0, 62.0, 13.0), {
        3295: ([((0.06, 3.72, 0), (498, 783)), ((0.06, 3.72, 2.5), (497, 328)),
                ((0.06, 9.10, 0), (1110, 922))], []),
        3320: ([((0.06, -3.72, 0), (221, 535)), ((0.06, -3.72, 2.5), (218, 38)),
                ((0.06, 3.72, 0), (1116, 740)), ((0.06, 3.72, 2.5), (1117, 215)),
                ((5.44, 9.10, 0), (870, 1034))], []),
        3350: ([((0.06, -3.72, 0), (684, 511)), ((0.06, 3.72, 0), (1722, 757)),
                ((0.06, 3.72, 2.5), (1726, 136))], []),
        3384: ([((0.06, -3.72, 0), (1857, 600)), ((0.06, -3.72, 2.5), (1865, 70)),
                ((0.06, -9.10, 0), (1222, 455)), ((5.44, -9.10, 0), (272, 535))], []),
        3420: ([((0.06, -3.72, 0), (924, 636)), ((0.06, -3.72, 2.5), (929, 95)),
                ((0.06, 3.72, 0), (1918, 876))], []),
        3460: ([((0.06, 3.72, 0), (1167, 920)), ((0.06, 3.72, 2.5), (1170, 172))],
               [("goal_line", [(0, 650), (118, 678)])]),
    })},
    clock_zero_frame={1: 646, 2: 944, 3: 1203, 4: 1384, 7: 2300, 10: 3384},
    clock_zero_time=0.0,
    followed_players=("passer", "scorer"),
    # As the passer comes down from the header, Slovakia 16 hides him in every view.
    whole_stretches={"passer": (-2.95, -0.88, -1.10), "scorer": (-2.95, 1.70, 0.0)},
    more_stretches={"passer": [(-0.76, 1.70, 0.30)]},
    parts={
        "passer": [(-2.95, -1.60), (-1.60, -0.88), (-0.76, 0.50), (0.50, 1.70)],
        "scorer": [(-2.95, -1.50), (-1.50, -0.50), (-0.50, 0.25), (0.25, 1.70)],
    },
    contact_frame=None,
    launch_place=(9.25, 0.161, 1.795),
    launch_velocity=(-16.45, 5.32, -1.63),
    every_frame_until=1.0,
    last_ball_time=1.0,
    free_flight=(0.48, 0.86),  # from the bounce to the net
    # The header, the shot, the bounce, the net.
    ball_cuts=[-2.95, -1.05, -0.005, 0.455, 0.90, 1.70],
    bounce_time=0.455,
    ball_events=("bounce", "net"),
    touch_names=("header",),
    most_ball_calls=900,
    note_on_ball=(
        "The throw-in, the header, the volley and the bounce are all on the ball's measured path. "
        "The bounce ({bounce[t]:.2f} s) and the net ({net[t]:.2f} s) were found from that path "
        "alone, as sudden changes of its velocity. The ball leaves the thrower's hands before the "
        "first instant, {first_ball_time:.2f} s. It is still in the goal, in the net, at "
        "{last_ball_time:.2f} s, after which the views do not agree on where it lies. The views "
        "begin at different times: {views_begin} s."),
    last_net_time=1.12,  # after it the views do not agree on where it lies in the net
    net_views=(1, 2, 4, 10),
    not_the_ball=None,
    keeper_stretch=(-2.95, 1.70),
    keeper_parts=[(-2.95, -1.50), (-1.50, 0.00), (0.00, 1.70)],
    keeper_late_views=(1.70, (1, 2, 3, 4, 10)),
    first_instant=-2.8,
    last_instant=1.6,
    earliest=-2.95,
    latest=1.70,
    longest_unseen=1.05,
    link_by_shirt=True,
    most_people_calls=700,
    base_scene=ROOT / "passer/out_bellingham/base_scene.json",
    all_scene=SCENES / "bellingham-all.json",
    # Again after each moment in which somebody stood before him, or beside him in the same shirt.
    start_boxes={
        "passer": {  # the man who heads the ball on
            1: [(473, (859, 481, 901, 607)), (514, (909, 490, 965, 610)),
                (550, (974, 493, 1027, 624)), (587, (990, 458, 1058, 600)),
                (610, (1016, 480, 1064, 623)), (628, (1036, 482, 1095, 617)),
                (652, (1086, 452, 1137, 601)), (677, (1202, 461, 1244, 594))],
            2: [(885, (1046, 420, 1112, 572))],
            3: [(1050, (814, 484, 838, 548)), (1107, (1171, 481, 1202, 557)),
                (1161, (1245, 456, 1283, 564)), (1203, (1263, 469, 1307, 586)),
                (1227, (1280, 472, 1322, 594)), (1251, (1289, 469, 1332, 593))],
            4: [(1325, (1018, 350, 1068, 448)), (1360, (1033, 360, 1074, 481)),
                (1415, (1114, 345, 1160, 462))],
            7: [(2282, (851, 530, 939, 810)), (2300, (792, 544, 876, 787))],
            10: [(3326, (630, 545, 795, 960))],
        },
        "scorer": {
            1: [(473, (565, 638, 618, 779)), (556, (599, 622, 653, 778)),
                (598, (671, 622, 727, 783)), (646, (838, 603, 971, 705))],
            2: [(944, (991, 603, 1143, 687)), (1034, (1390, 595, 1452, 725))],
            3: [(1194, (728, 508, 768, 592)), (1227, (722, 556, 769, 636)),
                (1251, (723, 565, 793, 651)), (1275, (714, 536, 773, 641)),
                (1299, (616, 527, 721, 641))],
        },
    },
    hidden_in_view={
        "passer": {
            1: ((600, 625),), 3: ((1125, 1169), (1234, 1310)), 7: ((2228, 2270), (2326, 2382))},
        "scorer": {1: ((610, 645),), 2: ((968, 1033),)},
        "p12": {10: ((3340, 3356),)},  # England 17: the pose is half Slovakia 6
    },
    corrected_folders={"out_bellingham_fitted": "view"},
    # He stands with his legs apart, facing away: his left foot is the left one in both views.
    legs_exchanged_by_hand={"out_bellingham_fitted": {"defender 3": ((-2.36, -2.16),)}},
    fit_step=0.06,
    leaves_out_loose_cameras=True,
    # From 0.45 s it swings after the ball, 40 to 60 pixels a picture, and every man is a smear.
    clear_range={7: (2228, 2325)},
    scorer_on_his_side=True,
    scorer_wears_white=True,
    goes_on_after_break=True,
    leaves_out_other_shirts=True,
    tracks_by_eye={
        "p1": (("p14", -2.4, -1.6), ("p1", -1.4, 1.6)),  # Slovakia 21
        "p3": (("u2", -2.8, -2.2), ("p6", -2.0, -1.6), ("p6", -0.6, -0.6), ("p3", -0.4, 1.6)),  # 16
        "p10": (("p10", -2.8, -1.0), ("p6", -0.8, -0.8), ("p14", -0.6, -0.6), ("p10", -0.4, 1.6)),
        "p17": (("u1", -2.8, -2.8), ("p3", -1.2, -1.0), ("p17", -0.6, -0.2), ("p19", 0.0, 1.6)),
        "p18": (("p18", -2.6, -1.0),),  # the man who throws
        "p6": (), "p14": (), "p19": (),
        "p15": (),  # the assistant referee
    },
    people_area=((-1.0, 20.0), (-8.0, 35.0)),  # with the man who throws, on the touchline
    ask_finders_in_net=True,
)

# Cristiano Ronaldo's bicycle kick with the whole attack before it: he keeps the ball in play beside
# the goal, the first shot is stopped, number 2 gets the ball on the right and crosses it 1.5 s before
# the shot on goal.
RONALDO = Clip(
    video=ROOT.parent / "video/Nt8198a0acA/source.f616.mp4",
    run=ROOT / "workflows_run/out/run3/ronaldo/events.jsonl",
    out=ROOT / "passer/out_ronaldo",
    frames_per_second=25.0,
    # Shots 0, 3 and 4 are at real speed, the others in slow motion. The stored run refused a camera
    # to shot 5 (close, hardly any paint) and shot 6 (from the grass behind the goal).
    shots=(0, 3, 4, 7, 8, 9),
    shot_speed={7: 1 / 3, 8: 1 / 3, 9: 1 / 3},  # by the ball in flight: 0.333, 0.330, 0.338
    kick_frame={0: 431, 3: 1176, 4: 1458, 7: 2703, 8: 2923, 9: 3160},
    # Shots 3 and 4 begin 9.2 s before the shot on goal. Shot 9 begins at 3099, smeared by a pan.
    shot_range={0: (198, 505), 3: (947, 1227), 4: (1228, 1513), 7: (2571, 2858), 8: (2859, 3060),
                9: (3151, 3330)},
    clock_zero_frame={0: 431, 3: 1176, 4: 1458, 7: 2703, 8: 2923, 9: 3160},
    clock_zero_time=0.0,
    followed_players=("passer", "scorer"),
    whole_stretches={"passer": (-3.60, 2.00, -1.60), "scorer": (-3.20, 2.00, 0.0)},
    # Before his run only shot 3 has him, as he walks back from beside the goal. The passer's goes on
    # after a moment in which only one view shows him.
    more_stretches={
        "passer": [(-0.10, 2.00, 1.00)],
        "scorer": [(-9.10, -6.40, -8.20)]},
    one_view_stretches={"passer": [(3, -4.24, -3.62)], "scorer": [(3, -6.36, -3.22)]},
    parts={
        "passer": [(-3.60, -2.00), (-2.00, -0.80), (-0.80, 2.00)],
        "scorer": [
            (-9.10, -8.00), (-8.00, -6.40), (-3.20, -1.50), (-1.50, -0.50), (-0.50, 0.25),
            (0.25, 2.00),
        ],
    },
    start_boxes={"passer": {
        0: [(375, (1478, 335, 1533, 447)), (391, (1395, 335, 1437, 428)),
            (440, (1475, 212, 1532, 324))],
        3: [(1136, (1182, 313, 1225, 409)), (1075, (1688, 356, 1742, 468)),
            (1083, (1462, 370, 1510, 472)), (1109, (1296, 365, 1330, 445)),
            (1113, (1298, 352, 1338, 440)), (1115, (1298, 351, 1342, 441))],
        4: [(1380, (200, 158, 290, 335)), (1410, (315, 324, 402, 455))],
        7: [(2571, (975, 230, 1365, 860))],
        8: [],
        9: [],
    }, "scorer": {
        0: [(200, (278, 425, 410, 590)), (240, (150, 405, 220, 572)),
            (350, (28, 520, 130, 668)), (390, (455, 490, 512, 662)),
            (415, (705, 503, 835, 650)), (431, (905, 410, 1045, 575)),
            (437, (972, 474, 1088, 628)), (440, (995, 515, 1085, 658)),
            (442, (1025, 553, 1108, 672)),
            (444, (1035, 605, 1140, 682)), (446, (1053, 620, 1198, 690)),
            (448, (1070, 627, 1208, 694)), (451, (1070, 628, 1225, 694)),
            (455, (1038, 620, 1245, 705)), (475, (1065, 615, 1245, 735))],
        3: [(950, (395, 392, 535, 650)), (1020, (283, 550, 355, 695)),
            (1060, (335, 590, 430, 755)), (1095, (608, 568, 705, 715)),
            (1115, (802, 520, 872, 692)), (1135, (873, 476, 950, 662)),
            (1150, (905, 485, 1060, 640)), (1164, (1143, 485, 1222, 620)),
            (1168, (1138, 447, 1300, 585)), (1172, (1160, 445, 1325, 570)),
            (1176, (1170, 370, 1330, 545))],
        4: [(1234, (1090, 380, 1240, 700)), (1445, (1260, 430, 1368, 572)),
            (1458, (765, 335, 905, 480)), (1475, (920, 440, 1060, 550)),
            (1484, (1322, 245, 1435, 385))],
    }},
    contact_frame=None,
    launch_place=(11.508, -2.0, 2.339),
    launch_velocity=(-15.47, 7.88, 2.28),
    every_frame_until=0.9,
    last_ball_time=0.9,
    free_flight=(0.04, 0.64),
    # The scorer's pass, the first shot, the save, two bounces, the first touch, the cross, the shot,
    # the net. The shot has a part of its own: the ball hardly moves while the foot is on it.
    ball_cuts=[
        -9.30, -8.355, -6.78, -6.205, -5.258, -4.495, -4.075, -1.52, -0.02, 0.02, 0.90, 2.00],
    most_ball_calls=1100,
    last_net_time=1.4,
    net_views=(0, 3, 4, 7, 8, 9),
    not_the_ball=None,
    # Started 0.07 s later, his left and right come out exchanged until he sits.
    keeper_stretch=(-5.85, 2.00),
    keeper_parts=[(-5.85, -4.80), (-4.80, -3.00), (-3.00, -1.50), (-1.50, 0.00), (0.00, 2.00)],
    keeper_late_views=(2.00, (0, 3, 4, 7, 8, 9)),
    first_instant=-9.0,
    last_instant=1.9,
    earliest=-9.10,
    latest=2.00,
    longest_unseen=1.05,
    link_by_shirt=True,
    most_people_calls=900,
    base_scene=ROOT / "passer/out_ronaldo/base_scene.json",
    all_scene=SCENES / "ronaldo-all.json",
    scorer_on_his_side=True,
    camera_hold=0.05,
    corrected_folders={"out_ronaldo_fitted": "window"},
    fit_step=0.08,
    ball_in_fit=True,
    fewest_for_clock=8,  # shot 7 sees the cross, and the shot's flight only at its end
    leaves_out_loose_cameras=True,
    largest_jump_in_fit=30,  # in shot 0 the fit took the wrong paint in one picture, by 57 pixels
    goes_on_after_break=True,
    # The number 2 in white and black and Real's 17 cross in front of each other, and Real's 17 and the
    # referee run past the same place.
    tracks_by_eye={
        "p2": (("u9", -3.2, -3.2), ("p11", -2.8, -1.0), ("p2", -0.6, 1.6)),  # 2
        "p9": (  # 17, who has the shot that is saved
            ("u3", -7.2, -7.0), ("p15", -5.6, -5.6), ("u5", -5.4, -5.4), ("u9", -3.0, -3.0),
            ("p9", -2.8, 1.8)),
        "p11": (),
        "p15": (),
        "p16": (("p15", -6.8, -6.4), ("u6", -5.4, -5.0), ("p16", -3.4, -0.4)),
    },
    # p8 is the keeper up to his save, p16 the referee. The back of the striped shirt with the 2 is
    # mostly black.
    roles_by_eye={"p8": "keeper", "p16": "referee", "p2": "defender 6"},
    # The number 2 in white and black is in front of the scorer and of p9 and was taken for them. At
    # the edge of the other pictures, blurred or far away, the referee's limbs do not agree.
    hidden_in_view={
        "scorer": {0: ((432, 438),), 3: ((1163, 1167),)},
        "p9": {0: ((320, 330),), 3: ((1070, 1082),)},
        "p16": {4: ((1436, 1488),), 8: ((2859, 3060),), 9: ((3151, 3330),)},
    },
    note_on_ball=(
        "The ball's path begins when the scorer runs after it beside the goal, {first_ball_time:.2f} "
        "s from the shot, and goes on through his pass back, a first shot the keeper saves, two "
        "bounces, the dribble and the cross. All of these are on the measured path, but only the "
        "cross, the shot and the net are named events. \"Net\" ({net[t]:.2f} s) was found from "
        "the path alone, as a sudden change of its velocity. The ball is still in the net at "
        "{last_ball_time:.2f} s. At 0 s the foot is on the ball, 2.4 m above the grass. The views "
        "begin at different times: {views_begin} s."),
    note_on_keeper="he saves the first shot, 6.2 s before this one, which he does not touch",
    bodies_per_picture=3,  # 75 a second, as the views in slow motion show them
    ball_events=("net",),
    left_right_rule="window",
    longest_without_lines=100,
    most_moved_onto_lines=60,
    raise_contrast=True,
    times_carried=3,
)

CLIPS = {
    "seriea": SERIE_A, "yamal": YAMAL, "pulisic": PULISIC, "modric": MODRIC,
    "bellingham": BELLINGHAM, "ronaldo": RONALDO}
CLIP_NAME = os.environ.get("KICK3D_CLIP", "seriea")
STORED_CLIP = CLIP = CLIPS[CLIP_NAME]
# A folder under pipeline/passer/ with a corrected copy of the clip's files (refit_scene.py). The scripts
# then read and write there.
CORRECTED = os.environ.get("KICK3D_CORRECTED")
if CORRECTED and CORRECTED not in CLIP.corrected_folders:
    raise SystemExit(
        f"KICK3D_CORRECTED={CORRECTED} is set, but the clip is {CLIP_NAME} (KICK3D_CLIP), whose "
        f"corrected folders are {list(CLIP.corrected_folders)}. Unset or change one of the two.")
if CORRECTED:
    CLIP = replace(
        CLIP,
        out=ROOT / "passer" / CORRECTED,
        base_scene=ROOT / "passer" / CORRECTED / "base_scene.json",
        all_scene=ROOT / "passer" / CORRECTED / "all_scene.json",
        left_right_rule=CLIP.corrected_folders[CORRECTED])
    CLIPS[CLIP_NAME] = CLIP
# The other scripts ask `CLIP is SERIE_A`, which must also hold in a corrected folder.
SERIE_A = CLIPS["seriea"]
