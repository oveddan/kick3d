"""Where the ball is in 3D from one view: A by physics, B by its size. Nothing here sees another view.

A. Each picture gives a line of sight. A ball in free flight has six unknowns (place and velocity at the first
   picture), a picture gives two equations. The start of the fit is the live step's own linear solution
   (`pipeline/live/ball.py`, `fit`); then the misses are made small in PIXELS, robustly, with the project's flight
   (`pipeline/workflows_run/blocks_track.py`), with or without its textbook drag. A ball on the grass is fitted on its own:
   centre 11 cm up, slowing down along its way. The simpler one that explains the pictures is taken.
B. The ball is 22 cm across: its width in the picture says how far along the line of sight it is.
"""
import sys
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from sources import ROOT, Sighting, blocks_track

sys.path.insert(0, str(ROOT / "pipeline/live"))
import ball as live_ball  # noqa: E402

BALL_RADIUS = 0.11
GRAVITY = np.array([0, 0, -9.81])
PIXEL_ERROR = 1.5               # pixels a stored centre is ordinarily off
START_RANGES = (15.0, 35.0, 60.0, 90.0, 130.0)     # metres from the camera, tried besides the linear solution
FASTEST = 45.0                  # m/s; the hardest shots measured are about 40
FIELD = np.array([[-6, 111], [-40, 40], [-0.3, 40]], float)      # metres: where a ball can be
MOST_UNSURE = 1.0               # metres: a fit that says itself that it is less sure than this, along the view, declines
FEWEST = 4                      # pictures
MOST_MISS = 5.0                 # pixels, middle: more, and it is not one free flight
SLOWS_DOWN_AT_MOST = 4.0        # m/s2 for a ball on the grass
WIDTH_ERROR = 0.15              # of the width: what a stored box is ordinarily off
FOOT_ERROR = 0.3                # metres from the kicking ankle to the ball at the shot (0.12 to 0.42 in the live step)
KINK_WINDOW, KINK_SIGMAS = 0.16, 6.0


@dataclass
class Answer:
    places: np.ndarray | None           # a row a sighting
    velocity: np.ndarray | None = None  # at the first sighting, m/s
    why_not: str | None = None
    unsure_along: float | None = None   # metres, one standard deviation, middle of the stretch
    unsure_across: float | None = None
    miss_px: float | None = None
    on_grass: bool = False


def lines(seen: list[Sighting]) -> tuple[np.ndarray, np.ndarray]:
    return np.array([each.camera.position for each in seen]), np.array([each.camera.rays(each.pixel[None])[0] for each in seen])


def pixels_of(seen: list[Sighting], places: np.ndarray) -> np.ndarray:
    found = np.array([each.camera.project(place[None])[0] for each, place in zip(seen, places)])
    return np.where(np.isfinite(found), found, 1e5)


def flight_places(numbers: np.ndarray, since: np.ndarray, drag: float) -> np.ndarray:
    if not drag:
        return numbers[:3] + numbers[3:6] * since[:, None] + GRAVITY * since[:, None] ** 2 / 2
    return blocks_track.flight_path(np.r_[numbers[:6], drag, 0, 0, 0], since)


def grass_places(numbers: np.ndarray, since: np.ndarray) -> np.ndarray:
    """numbers: x, y, speed along x, speed along y, how fast it slows down."""
    speed = max(float(np.hypot(*numbers[2:4])), 1e-6)
    slowing = float(numbers[4])
    until = np.minimum(since, speed / slowing if slowing > 1e-6 else np.inf)
    way = speed * until - slowing * until ** 2 / 2
    return np.c_[numbers[:2] + np.outer(way, numbers[2:4] / speed), np.full(len(since), BALL_RADIUS)]


def box_width(sighting: Sighting, scales: dict) -> float | None:
    """The ball's width in pixels as the stored box has it, put right by a factor learnt on the other clips."""
    if sighting.box is None:
        return None
    return sighting.box[0] / scales["longer" if sighting.only_longer else "short"]


def range_of_width(sighting: Sighting, width: float) -> float:
    """Metres from the camera to a ball this many pixels wide."""
    edges = sighting.camera.rays(sighting.pixel + np.array([[-width / 2, 0], [width / 2, 0]]))
    return BALL_RADIUS / np.sin(np.arccos(np.clip(edges[0] @ edges[1], -1, 1)) / 2)


def width_at(sighting: Sighting, place: np.ndarray) -> float:
    """How wide a ball at `place` is in this view, pixels."""
    distance = float(np.linalg.norm(place - sighting.camera.position))
    if not np.isfinite(distance) or distance < 1:
        return 1e3
    return 10.0 * range_of_width(sighting, 10.0) / distance


def by_physics(seen: list[Sighting], drag: float = 0.0, scales: dict | None = None, foot: np.ndarray | None = None,
               grass: bool = True) -> Answer:
    """scales: given, the stored widths count too (A and B together). foot: the kicking ankle at time 0, for the
    variant that leans on the 3D body; the flight then starts at time 0."""
    if len(seen) < FEWEST:
        return Answer(None, why_not="fewer than %d pictures" % FEWEST)
    times = np.array([each.seconds for each in seen])
    since = np.maximum(times if foot is not None else times - times[0], 0.0)
    measured = np.array([each.pixel for each in seen])
    widths = np.array([box_width(each, scales) or np.nan for each in seen]) if scales else np.full(len(seen), np.nan)
    with_width = np.isfinite(widths)

    def misses(places: np.ndarray) -> np.ndarray:
        off = ((pixels_of(seen, places) - measured) / PIXEL_ERROR).ravel()
        if with_width.any():
            wanted = np.array([width_at(each, place) for each, place, use in zip(seen, places, with_width) if use])
            off = np.r_[off, np.log(np.maximum(wanted, 1e-3) / widths[with_width]) / WIDTH_ERROR]
        return off

    def air(numbers: np.ndarray) -> np.ndarray:
        off = misses(flight_places(numbers, since, drag))
        return off if foot is None else np.r_[off, (numbers[:3] - foot) / FOOT_ERROR]

    air_fit = best_fit(air, air_starts(seen, since, foot), [1, 1, 1, 5, 5, 5])
    chosen, on_grass = air_fit, False
    if grass and foot is None:
        grass_fit = best_fit(lambda numbers: misses(grass_places(numbers, since)), grass_starts(seen, since), [1, 1, 5, 5, 1],
                             ([-np.inf] * 4 + [0], [np.inf] * 4 + [SLOWS_DOWN_AT_MOST]))
        count = 2 * len(seen)
        # the usual price of an unknown (BIC); 2 * cost is a robust sum of squares
        if grass_fit is not None and (air_fit is None or 2 * grass_fit.cost + 5 * np.log(count) < 2 * air_fit.cost + 6 * np.log(count)):
            chosen, on_grass = grass_fit, True
    if chosen is None:
        return Answer(None, why_not="no fit")
    follow = grass_places if on_grass else lambda numbers, at: flight_places(numbers, at, drag)
    places = follow(chosen.x, since)
    small = 0.001
    velocity = (follow(chosen.x, since[:1] + small) - follow(chosen.x, since[:1]))[0] / small
    miss = float(np.median(np.linalg.norm(pixels_of(seen, places) - measured, axis=1)))
    along, across = how_sure(chosen, follow, since, seen)
    answer = Answer(places, velocity, None, along, across, miss, on_grass)
    answer.why_not = reason_against(answer)
    return answer


def air_starts(seen: list[Sighting], since: np.ndarray, foot: np.ndarray | None) -> list[np.ndarray]:
    positions, rays = lines(seen)

    class View:                         # what pipeline/live/ball.py's `fit` reads of a view
        def __init__(self, position):
            self.pos = position
    masks = [dict(ray=ray, conf=1.0, look=dict(t=float(at), view=View(position))) for ray, at, position in zip(rays, since, positions)]
    starts = [np.concatenate(live_ball.fit(masks, None if foot is None else (foot, FOOT_ERROR)))]
    design = np.c_[np.ones_like(since), since]
    for distance in START_RANGES:
        straight = positions + rays * distance - GRAVITY * since[:, None] ** 2 / 2
        place, velocity = np.linalg.lstsq(design, straight, rcond=None)[0]
        starts.append(np.r_[place, velocity])
    return starts


def grass_starts(seen: list[Sighting], since: np.ndarray) -> list[np.ndarray]:
    if any(each.camera.rays(each.pixel[None])[0][2] > -0.01 for each in seen):
        return []                       # looks above the horizon: not on the grass
    places = np.array([each.camera.on_ground(each.pixel[None], BALL_RADIUS)[0] for each in seen])
    place, velocity = np.linalg.lstsq(np.c_[np.ones_like(since), since], places[:, :2], rcond=None)[0]
    return [np.r_[place, velocity, 0.5]]


def best_fit(misses, starts, scale, bounds=(-np.inf, np.inf)):
    fits = []
    for start in starts:
        if not np.isfinite(start).all():
            continue
        try:
            fits.append(least_squares(misses, start, loss="soft_l1", x_scale=scale, bounds=bounds, max_nfev=80))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return min(fits, key=lambda fit: fit.cost) if fits else None


def how_sure(fit, follow, since: np.ndarray, seen: list[Sighting]) -> tuple[float, float]:
    """One standard deviation of the place in the middle of the stretch, along the view and across it, metres: from how
    flat the misses are round the best fit. A flat valley along the view is what a ball coming straight at it gives."""
    rest = max(2 * len(seen) - len(fit.x), 1)
    spread = np.linalg.pinv(fit.jac.T @ fit.jac, rcond=1e-14) * max(1.0, 2 * fit.cost / rest)
    middle = len(seen) // 2
    at = since[middle:middle + 1]
    steps = np.maximum(np.abs(fit.x) * 1e-4, 1e-4)
    slope = np.array([(follow(fit.x + step * unit, at) - follow(fit.x - step * unit, at))[0] / (2 * step)
                      for step, unit in zip(steps, np.eye(len(fit.x)))]).T
    of_place = slope @ spread @ slope.T
    ray = follow(fit.x, at)[0] - seen[middle].camera.position
    ray = ray / np.linalg.norm(ray)
    along = float(np.sqrt(max(ray @ of_place @ ray, 0)))
    return along, float(np.sqrt(max(np.trace(of_place) - along ** 2, 0) / 2))


def reason_against(answer: Answer) -> str | None:
    if not np.isfinite(answer.places).all():
        return "no fit"
    if answer.miss_px > MOST_MISS:
        return "not one free flight"
    if np.linalg.norm(answer.velocity) > FASTEST:
        return "faster than a ball"
    if (answer.places < FIELD[:, 0]).any() or (answer.places > FIELD[:, 1]).any():
        return "off the pitch"
    if answer.unsure_along > MOST_UNSURE:
        return "unsure along the view"
    return None


def by_size(seen: list[Sighting], scales: dict) -> Answer:
    """Each picture by itself: along its line of sight to where a ball would be as wide as the stored box."""
    positions, rays = lines(seen)
    widths = [box_width(each, scales) for each in seen]
    places = np.array([[np.nan] * 3 if width is None else position + ray * range_of_width(each, width)
                       for each, width, position, ray in zip(seen, widths, positions, rays)])
    known = np.isfinite(places[:, 0])
    if not known.any():
        return Answer(None, why_not="no box stored")
    return Answer(places, start_velocity(np.array([each.seconds for each in seen])[known], places[known]))


def by_grass(seen: list[Sighting]) -> Answer:
    """The yardstick: every ball taken to lie on the grass."""
    if any(each.camera.rays(each.pixel[None])[0][2] > -0.01 for each in seen):
        return Answer(None, why_not="above the horizon")
    places = np.array([each.camera.on_ground(each.pixel[None], BALL_RADIUS)[0] for each in seen])
    return Answer(places, start_velocity(np.array([each.seconds for each in seen]), places))


def start_velocity(times: np.ndarray, places: np.ndarray, first: float = 0.3) -> np.ndarray | None:
    """The velocity at the first of these places, of the free flight nearest to those of the first 0.3 s; on the grass, of a
    straight line."""
    early = times <= times[0] + first
    if early.sum() < 3 or times[early][-1] - times[0] < 0.05:
        return None
    if np.percentile(places[early][:, 2], 90) < 0.35:
        return np.polyfit(times[early] - times[0], places[early], 1)[0]
    return blocks_track.speed_of_free_flight(times[early], places[early], times[0])


def kinks(seen: list[Sighting]) -> list[float]:
    """Times at which the ball's way across ONE view bends too sharply for a free flight: a touch or a bounce. The way is
    taken as directions from the camera, which stands still while it turns."""
    times = np.array([each.seconds for each in seen])
    _, rays = lines(seen)
    middle = rays.mean(0) / np.linalg.norm(rays.mean(0))
    side = np.cross(middle, [0, 0, 1])
    side = side / np.linalg.norm(side)
    ways = np.c_[rays @ side, rays @ np.cross(side, middle)]
    error = PIXEL_ERROR / np.median([each.camera.focal for each in seen])
    found = []
    for at in (times[1:] + times[:-1]) / 2:
        before = (times < at) & (times >= at - KINK_WINDOW)
        after = (times > at) & (times <= at + KINK_WINDOW)
        if min(before.sum(), after.sum()) < 4:
            continue
        slopes, errors = [], []
        for part in (before, after):
            design = np.c_[np.ones(part.sum()), times[part] - at]
            solution = np.linalg.lstsq(design, ways[part], rcond=None)[0]
            slopes.append(solution[1])
            errors.append(error * np.sqrt(np.linalg.inv(design.T @ design)[1, 1]))
        size = np.linalg.norm(slopes[1] - slopes[0]) / np.hypot(*errors)
        # what gravity alone bends it by, at 40 m, is taken off
        size -= 9.81 * KINK_WINDOW / 40 / np.hypot(*errors)
        if size > KINK_SIGMAS:
            found.append((size, at))
    kept: list[float] = []
    for _, at in sorted(found, reverse=True):
        if all(abs(at - other) > KINK_WINDOW / 2 for other in kept):
            kept.append(float(at))
    return sorted(kept)
