"""Playing areas as named straight lines (and landmarks) in metres.

A template is sport-agnostic: the solver only needs `lines`, a dict of name -> (start, end) 3D points.

Soccer axes, for the penalty area of one goal: origin at the middle of the goal line, x into the
pitch, y along the goal line, z up. Painted lines are described by the CENTRE of the paint. The laws
of the game measure to the outer edge, so every distance is moved in by half a line width.
"""

from dataclasses import dataclass, field

import numpy as np

Line = tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class Template:
    lines: dict[str, Line]
    landmarks: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    curves: dict[str, np.ndarray] = field(default_factory=dict)


def soccer_penalty_area(pitch_width: float = 68.0, line_width: float = 0.12) -> Template:
    """One end of a soccer pitch. `pitch_width` varies between stadiums; it only affects touchlines."""
    h = line_width / 2
    goal, six, box = h, 5.5 - h, 16.5 - h
    post = 7.32 / 2 + h                 # 7.32 m between the insides of the posts
    six_y = 7.32 / 2 + 5.5 - h          # measured from the inside of each post
    box_y = 7.32 / 2 + 16.5 - h
    bar = 2.44 + h                      # 2.44 m to the underside of the crossbar
    touch = pitch_width / 2 - h
    spot = (11.0, 0.0, 0.0)
    radius = 9.15 - h
    half_angle = np.arccos((box - spot[0]) / radius)
    t = np.linspace(-half_angle, half_angle, 121)
    arc = np.column_stack([spot[0] + radius * np.cos(t), radius * np.sin(t), np.zeros_like(t)])
    lines: dict[str, Line] = {
        "goal_line": ((goal, -touch, 0), (goal, touch, 0)),
        "six_front": ((six, -six_y, 0), (six, six_y, 0)),
        "six_left": ((goal, six_y, 0), (six, six_y, 0)),
        "six_right": ((goal, -six_y, 0), (six, -six_y, 0)),
        "box_front": ((box, -box_y, 0), (box, box_y, 0)),
        "box_left": ((goal, box_y, 0), (box, box_y, 0)),
        "box_right": ((goal, -box_y, 0), (box, -box_y, 0)),
        "post_left": ((goal, post, 0), (goal, post, bar)),
        "post_right": ((goal, -post, 0), (goal, -post, bar)),
        "crossbar": ((goal, -post, bar), (goal, post, bar)),
        "touch_left": ((goal, touch, 0), (52.5, touch, 0)),
        "touch_right": ((goal, -touch, 0), (52.5, -touch, 0)),
    }
    return Template(lines, {"penalty_spot": spot, "corner_left": (goal, touch, 0)}, {"arc": arc})


def padel_court(line_width: float = 0.05) -> Template:
    """A 20 x 10 m padel court with net and service lines. Origin at the centre, x along the court."""
    h = line_width / 2
    lines: dict[str, Line] = {
        "back_near": ((-10, -5, 0), (-10, 5, 0)),
        "back_far": ((10, -5, 0), (10, 5, 0)),
        "side_left": ((-10, 5, 0), (10, 5, 0)),
        "side_right": ((-10, -5, 0), (10, -5, 0)),
        "service_near": ((-6.95 + h, -5, 0), (-6.95 + h, 5, 0)),
        "service_far": ((6.95 - h, -5, 0), (6.95 - h, 5, 0)),
        "centre": ((-6.95, 0, 0), (6.95, 0, 0)),
        "net_post_left": ((0, 5, 0), (0, 5, 0.92)),
        "net_post_right": ((0, -5, 0), (0, -5, 0.92)),
        "back_wall_far_top": ((10, -5, 3), (10, 5, 3)),
    }
    return Template(lines)
