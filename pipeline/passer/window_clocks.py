"""How late each view is against the first one, and whether all run at the same speed. For clips
without a long pass; Serie A's clocks come from the flying ball (extra.py, clocks.py).

The views were lined up at the shot on goal by the chain, to a whole picture. Here the scorer's
joints in all pictures (long_follow.py) say how much is left: at the right clocks the lines of
sight of all views meet best. Only the middles of his two shoulders, hips, knees and ankles are
used, so it does not matter which leg a view calls left.

As a check, every view is also tried a little faster and slower: at full speed the lines should
meet about as well as at the best speed.

Writes out/clocks.json {"late": {shot: frames to add to its frame number}, ...}.
window_ball.py then replaces them with what the flying ball gives, which is sharper.

    KICK3D_CLIP=yamal pipeline/workflow/.venv/bin/python -B pipeline/passer/window_clocks.py
"""
from numpy.typing import NDArray
from scipy.optimize import least_squares

from shared import OUT, np
from file_io import read_pickle, write_json
from scene_types import (
    ANKLES, HIPS, LEFT_KNEE, RIGHT_KNEE, SHOULDERS, ExactFrame, Points3D, PosesInShot, Shot,
    Vector3D)
from views import (
    KICK_FRAME, SHOTS, CamerasInShot, frames_either_side, load_cameras, speed_of,
    with_repeats)

# Chosen by hand.
FIRST_CLOCK, LAST_CLOCK, CLOCK_STEP = -60, 70, 2  # frames from the shot on goal
MISS_UNIT = 0.05  # metres: a miss this large counts as 1
# The fit tries steps of this many frames; smaller ones say little, as the lines move in straight
# pieces between two pictures. It takes its steps as a share of the number, so OFFSET is added.
TRIED_STEP = 0.3
OFFSET = 10.0
SPEEDS_TRIED = (0.9, 0.95, 1.0, 1.05, 1.1)
NOT_SEEN = np.nan  # written as the miss where a view has no pose
PAIRS = (SHOULDERS, HIPS, [LEFT_KNEE, RIGHT_KNEE], ANKLES)

Lateness = dict[Shot, float]  # frames


def middle_directions(camera_and_pose: tuple, pairs: tuple = PAIRS) -> Points3D:
    """The directions from a camera to the middles of the pairs of joints, one row a pair."""
    camera, joints = camera_and_pose
    return camera.rays(np.array([joints[pair].mean(0) for pair in pairs]))


def directions_at(
        cameras: CamerasInShot, poses: PosesInShot, moment: ExactFrame) -> Points3D | None:
    """The unit directions to the middles at a moment between two pictures; None if not seen."""
    frame_before, frame_after = frames_either_side(moment)
    if frame_before not in poses or frame_after not in poses:
        return None
    share_after = moment - frame_before
    before, after = (
        middle_directions((cameras[frame], np.array(poses[frame][0])))
        for frame in (frame_before, frame_after))
    directions = before * (1 - share_after) + after * share_after
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def misses_at(starts: list[Vector3D], directions: list[Vector3D]) -> list[float]:
    """How far each view's line passes from the point nearest all of them, metres."""
    across = [np.eye(3) - np.outer(direction, direction) for direction in directions]
    place = np.linalg.solve(
        sum(across), sum(matrix @ start for matrix, start in zip(across, starts)))
    return [float(np.linalg.norm(matrix @ (place - start)))
            for matrix, start in zip(across, starts)]


class Views:
    """The scorer in all views, and how well they agree for given clocks."""

    def __init__(self) -> None:
        self.cameras = load_cameras()
        self.poses = read_pickle(OUT / "long_joints.pkl")["scorer"]

    def misses(self, late: Lateness, speed: dict[Shot, float]) -> NDArray[np.float64]:
        """The misses of all views at all instants, metres; shape (instants, views, pairs)."""
        rows = []
        for clock in range(FIRST_CLOCK, LAST_CLOCK, CLOCK_STEP):
            seen = {}
            for shot in SHOTS:
                moment = with_repeats(
                    shot, KICK_FRAME[shot] + (clock - late[shot]) / speed[shot])
                directions = directions_at(self.cameras[shot], self.poses[shot], moment)
                if directions is not None:
                    seen[shot] = directions
            rows.append(self.misses_of_instant(seen))
        return np.array(rows)

    def misses_of_instant(self, seen: dict[Shot, Points3D]) -> NDArray[np.float64]:
        """One instant's misses, shape (views, pairs); NOT_SEEN for views that lack him."""
        row = np.full((len(SHOTS), len(PAIRS)), NOT_SEEN)
        if len(seen) < 2:
            return row
        starts = [next(iter(self.cameras[shot].values())).position for shot in seen]
        places = [SHOTS.index(shot) for shot in seen]
        for pair in range(len(PAIRS)):
            row[places, pair] = misses_at(starts, [lines[pair] for lines in seen.values()])
        return row

    def fit(self, speed: dict[Shot, float]) -> tuple[Lateness, float]:
        """The clocks at which the lines meet best, and what that costs. The first view is 0."""
        def cost(numbers: NDArray[np.float64]) -> NDArray[np.float64]:
            late = dict(zip(SHOTS, [0.0, *(numbers - OFFSET)]))
            return shares_of_cost(self.misses(late, speed))

        fitted = least_squares(
            cost, np.full(len(SHOTS) - 1, OFFSET), diff_step=TRIED_STEP / OFFSET)
        return dict(zip(SHOTS, [0.0, *map(float, fitted.x - OFFSET)])), float(fitted.cost)


def shares_of_cost(misses: NDArray[np.float64]) -> NDArray[np.float64]:
    """What each miss adds to the cost of a fit, as the root of its share of the mean.

    The mean, not the sum: with the sum, a clock at which fewer instants can be compared would look
    better for that alone. A large miss counts in proportion, not squared ("soft L1").
    """
    seen = ~np.isnan(misses)
    if not seen.any():
        raise SystemExit("no instant at which two views see him")
    squared = np.where(seen, misses / MISS_UNIT, 0.0) ** 2
    return np.sqrt(2 * (np.sqrt(1 + squared) - 1) / seen.sum()).ravel()


def main() -> None:
    """Fits the clocks, tries other speeds, and writes out/clocks.json."""
    views = Views()
    full_speed = {shot: speed_of(shot) for shot in SHOTS}
    late, cost = views.fit(full_speed)
    misses = views.misses(late, full_speed)
    middle_cm = {
        shot: round(100 * float(np.nanmedian(misses[:, place])), 1)
        for place, shot in enumerate(SHOTS)}
    print("late, frames", {shot: round(frames, 2) for shot, frames in late.items()},
          "cost %.3f" % cost, "middle miss, cm", middle_cm, flush=True)
    speeds = {}
    for shot in SHOTS[1:]:
        speeds[shot] = {
            speed: round(views.fit({**full_speed, shot: speed * speed_of(shot)})[1], 3)
            for speed in SPEEDS_TRIED}
        print("shot", shot, "cost by speed", speeds[shot], flush=True)
    write_json(OUT / "clocks.json", dict(
        late=late, how="the scorer's joints (window_clocks.py)", middle_miss_cm=middle_cm,
        cost=cost, cost_by_speed=speeds), indent=1)


if __name__ == "__main__":
    main()
