"""The cameras of all views of a clip, fitted together: on the painted lines and on the players.

Step 1 of refit_scene.py, which makes the folder it works in and then the players and the ball.

long_cameras.py puts each view on the painted lines by itself. A small error in a camera's place,
lens or turn then stays hidden: the lines are met within a pixel or two, but the views disagree by
10 to 20 cm on where a player is. Here one place and one lens a view, and the turn and zoom at every
instant of a grid, are solved in one go, so that
- the painted lines found in the pictures are met, and
- the lines of sight to each player (middles of shoulders, hips, knees, ankles) meet in a point.

The clocks are not fitted: they come from the ball's own track (resync.json, the pictures at which
it is kicked or bounces), which needs no camera. Reads long_cams_before.pkl, the cameras of
long_cameras.py. Writes long_cams.pkl, clocks.json and fit_views.json beside it. No model is asked;
the pictures are read for the painted lines only.

For another clip, run it by itself after keeper.py (or after all_scene.py, with the other men too):

    KICK3D_CLIP=modric pipeline/workflow/.venv/bin/python -B pipeline/passer/fit_views.py

It keeps the cameras there were as long_cams_before.pkl, and the clocks stay those of clocks.json.
The ball is then placed again with `window_ball.py again` and `window_net.py again`, without paid
calls, and the steps from long_fill.py on are run again for the bodies.
"""
import itertools
import shutil
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

from shared import OUT, np, video
from refine import cv2, found as find_lines, points3, track
from pitchcam.ptz import image_kd, ptz_camera
from clip import CLIP, SERIE_A
from clocks import TWIN, views as clock_table
from file_io import read_json, read_pickle, write_json, write_pickle
from ptz_track import Camera
from scene_types import FrameIndex, JsonDict, PosesByShot, PosesInShot, Seconds, Shot
from show_views import poses_of_followed, poses_of_keeper, poses_of_others
from views import (
    FRAMES_PER_SECOND, PASS_FRAME, SHOTS, CamerasByShot, CamerasInShot, exact_frame, frames_late,
    load_cameras, speed_of)

STEP = CLIP.fit_step  # seconds between two instants of the grid
FOLLOWED = 2  # frames either side of an instant, from which a player's place in it is taken
LINE_REACH = 12  # pixels round the expected line that are searched for paint
LINE_POINTS = 1500  # along a painted line, to find the nearest to a pixel
WORKERS = 6

# ---- What an error weighs. All chosen by hand on Serie A; PLAYER_PIXELS by how
# well the views then meet at the ball, which the fit does not use.
# An error well over this counts for little: paint of another line, or another man's joints.
SOFT_LINE_PIXELS = 2.0
SOFT_PLAYER_PIXELS = 8.0
PLAYER_PIXELS = 1.5  # an error of this size in a joint weighs like one pixel in a painted line
PLACE_METRES = 3.0  # a camera's place may move by about this much
LENS_STEP = 0.01  # of the lens term, for a picture radius of 1000 pixels
LENS_STEPS = 3.0  # the lens term may change by about this many steps
HOLD = CLIP.camera_hold  # a pull towards the camera there was, for an instant with little in it
# ---- What holds a camera at an instant (`is_held`). Chosen by hand on the Pulisic clip.
ENOUGH_LINES = 5  # painted lines that hold it by themselves
SHORTEST_HELD = 0.3  # seconds: a shorter piece between two loose ones is left out as well

ROUNDS = 12
SMALL_ENOUGH = 3e-3  # stop when no place moves by more metres than this
NUDGE = 1e-2  # for slopes: in metres, lens steps, and thousandths of a turn or zoom
THOUSANDTH = 1e-3

# The joints taken together in a player: the middle of a pair does not depend on left and right.
PAIRS = [(5, 6), (11, 12), (13, 14), (15, 16)]
# The kinks in the ball's track that are clear in every view (resync_checks.py).
CLEAR_EVENTS = ("pass", "trap", "shot", "bounce")

SHARED = 4  # numbers a view has for all its pictures: place x, y, z and lens
OWN = 4  # numbers a view has at each instant: zoom, and turn about three axes

LinePoints = dict[str, np.ndarray]  # {name of a painted line: pixels on it, shape (count, 2)}
Lines = dict[Shot, dict[FrameIndex, LinePoints]]
Late = dict[Shot, float]  # how late each view is, in frames (clocks.py)


class Seen(NamedTuple):
    """What one view shows at one instant of the grid."""

    camera: Camera  # as it was
    lines: LinePoints
    players: dict[str, np.ndarray]  # {role: pixels of the middles of PAIRS}


class OnLines(NamedTuple):
    """For the pixels of one painted line: the places nearest to them, and the way across it."""

    places: np.ndarray  # shape (count, 3), metres
    across: np.ndarray  # shape (count, 2), unit vectors in the picture


Instant = dict[Shot, Seen]


def main() -> None:
    """Fits the cameras and writes them."""
    if CLIP is not SERIE_A and not (OUT / "long_cams_before.pkl").exists():
        shutil.copyfile(OUT / "long_cams.pkl", OUT / "long_cams_before.pkl")
    cameras = load_cameras("long_cams_before.pkl")
    late = clocks_from_ball() if CLIP is SERIE_A else {shot: frames_late(shot) for shot in SHOTS}
    times = np.arange(CLIP.earliest - 0.2, CLIP.latest, STEP)
    frames = {shot: [frame_at(shot, time, late) for time in times] for shot in SHOTS}
    lines = lines_in_pictures(cameras, frames)
    poses = all_poses()
    ball = ball_in_pictures() if CLIP.ball_in_fit else {}
    instants = [
        {shot: see(shot, time, cameras[shot], lines[shot], poses, ball.get(shot, {}), late)
         for shot in SHOTS if frame_at(shot, time, late) in cameras[shot]}
        for time in times]
    shared, own = fit(instants)
    fitted = {
        shot: refitted_cameras(place, cameras[shot], frames[shot], shared, own)
        for place, shot in enumerate(SHOTS)}
    if CLIP.leaves_out_loose_cameras:
        held = {shot: held_frames(shot, frames[shot], instants) for shot in SHOTS}
        fitted = {
            shot: {frame: camera for frame, camera in in_shot.items() if frame in held[shot]}
            for shot, in_shot in fitted.items()}
    write_pickle(OUT / "long_cams.pkl", {
        shot: dict(cams={frame: track.to_json(camera) for frame, camera in in_shot.items()})
        for shot, in_shot in fitted.items()})
    if CLIP is SERIE_A:
        write_json(OUT / "clocks.json", dict(
            what="frames, from the kinks in the ball's own track", late=late,
            before={shot: frames_late_before(shot) for shot in SHOTS}))
    write_json(OUT / "fit_views.json", describe_changes(shared, cameras, fitted))


# ---- What there is

def all_poses() -> dict[str, PosesByShot]:
    """Every player's poses, without those that were found to be another man's.

    The other men are left out if they have not been made yet.
    """
    others = poses_of_others() if CLIP.all_scene.exists() else {}
    return {**poses_of_followed(), "keeper": poses_of_keeper(), **others}


def ball_in_pictures() -> dict[Shot, dict[FrameIndex, np.ndarray]]:
    """The ball's pixel in the pictures where window_ball.py and window_net.py left one sighting."""
    pixels = {}
    for looks in read_pickle(OUT / "window_ball_seen.pkl")["seen"].values():
        for shot, look in looks.items():
            if len(look["found"]) == 1:
                pixels.setdefault(shot, {})[look["frame"]] = np.array(look["found"][0]["xy"], float)
    return pixels


def frames_late_before(shot: Shot) -> float:
    """How late a view was taken to be so far (clocks.py)."""
    recorded = TWIN.get(shot, shot)
    return next(view["pass_shift"] for view in clock_table() if view["shot"] == recorded)


def clocks_from_ball() -> Late:
    """How late each view is, by when the ball's own track has a kink in it.

    The first view's clock stays as it was, and the others are set by it.
    """
    kinks = read_json(OUT / "resync.json")["kinks"]
    first = SHOTS[0]

    def since_pass(event: str, shot: Shot) -> float:
        """The frame of a kink, counted from the frame of the pass."""
        return kinks[event][str(shot)]["picture"] - PASS_FRAME[shot]

    return {
        shot: round(frames_late_before(first) + float(np.mean([
            since_pass(event, first) - since_pass(event, shot) for event in CLEAR_EVENTS])), 3)
        for shot in SHOTS}


def moment_at(shot: Shot, time: Seconds, late: Late) -> float:
    """A time as a frame of a view, with a fraction."""
    return exact_frame(shot, time) + (frames_late(shot) - late[shot]) / speed_of(shot)


def frame_at(shot: Shot, time: Seconds, late: Late) -> FrameIndex:
    """The frame of a view nearest a time."""
    return int(round(moment_at(shot, time, late)))


def lines_in_pictures(cameras: CamerasByShot, frames: dict[Shot, list[FrameIndex]]) -> Lines:
    """The painted lines in the pictures of the grid."""
    jobs = [
        (shot, {frame: cameras[shot][frame] for frame in frames[shot][start::3]
                if frame in cameras[shot]})
        for shot, start in itertools.product(SHOTS, range(3))]
    lines = {shot: {} for shot in SHOTS}
    with ProcessPoolExecutor(WORKERS) as pool:
        for (shot, _), found in zip(jobs, pool.map(lines_of_job, jobs)):
            lines[shot].update(found)
    return lines


def lines_of_job(job: tuple[Shot, CamerasInShot]) -> dict[FrameIndex, LinePoints]:
    """The painted lines in some pictures of a shot, one picture at a time."""
    source = video()
    return {
        frame: find_lines(source.grab([frame])[frame], camera, LINE_REACH)
        for frame, camera in job[1].items()}


def see(
        shot: Shot, time: Seconds, cameras: CamerasInShot,
        lines: dict[FrameIndex, LinePoints], poses: dict[str, PosesByShot],
        ball: dict[FrameIndex, np.ndarray], late: Late) -> Seen:
    """What a view shows at a time. The ball, where it is to count, is one more player."""
    frame = frame_at(shot, time, late)
    moment = moment_at(shot, time, late)
    players = {
        role: middles_at(moment, cameras[frame], cameras, by_shot.get(shot, {}), speed_of(shot))
        for role, by_shot in poses.items()}
    players["ball"] = ball_at(moment, cameras[frame], cameras, ball)
    return Seen(cameras[frame], lines.get(frame, {}), {
        role: pixels for role, pixels in players.items() if pixels is not None})


def middles_at(
        moment: float, camera: Camera, cameras: CamerasInShot,
        poses: PosesInShot, speed: float) -> np.ndarray | None:
    """Where `camera` would see the middles of a player's pairs at a moment between two pictures.

    A straight line in time through the pictures round it. None if too few of them have a pose.
    speed: of the shot, as a share of real speed.
    """
    frames = pictures_round(moment, {frame for frame in poses if frame in cameras}, speed)
    if frames is None:
        return None
    pixels = []
    for frame in frames:
        joints = np.array(poses[frame][0])
        middles = np.array([joints[list(pair)].mean(0) for pair in PAIRS])
        # The camera turns in between, so the lines of sight are taken and not the pixels.
        pixels.append(camera.project(camera.position + cameras[frame].rays(middles)))
    since = np.array(frames) - moment
    return np.polyfit(since, np.reshape(pixels, (len(since), -1)), 1)[1].reshape(-1, 2)


def pictures_round(
        moment: float, known: set[FrameIndex], speed: float) -> list[FrameIndex] | None:
    """The pictures with a pose from which a player's place at a moment is taken, or None.

    They are FOLLOWED on each side, one after the other. In slow motion the same time holds more
    pictures, and the other men have a pose in only some of them: there it is all that are known
    in that time, if they are as many on each side.
    """
    last_before = int(np.floor(moment))
    reach = round(FOLLOWED / speed)
    before = [frame for frame in range(last_before - reach + 1, last_before + 1) if frame in known]
    after = [frame for frame in range(last_before + 1, last_before + reach + 1) if frame in known]
    if len(before) < FOLLOWED or len(after) < FOLLOWED:
        return None
    return before + after


def ball_at(
        moment: float, camera: Camera, cameras: CamerasInShot,
        ball: dict[FrameIndex, np.ndarray]) -> np.ndarray | None:
    """Where `camera` would see the ball at a moment, between the nearest pictures that show it.

    None if one of the two is more than FOLLOWED frames away.
    """
    frames = np.array([frame for frame in ball if frame in cameras])
    before, after = frames[frames <= moment], frames[frames > moment]
    if not len(before) or not len(after):
        return None
    first, second = int(before.max()), int(after.min())
    if moment - first > FOLLOWED or second - moment > FOLLOWED:
        return None
    pixels = [
        camera.project(camera.position + cameras[frame].rays(ball[frame][None]))[0]
        for frame in (first, second)]
    share = (moment - first) / (second - first)
    return (pixels[0] * (1 - share) + pixels[1] * share)[None]


# ---- The fit

def fit(instants: list[Instant]) -> tuple[np.ndarray, list[dict[Shot, np.ndarray]]]:
    """The numbers all pictures of a view share, and those of each view at each instant.

    Gauss-Newton: the numbers of an instant only touch each other and the shared ones, so they are
    solved for within the instant, and only the shared ones for all together.
    """
    shared = np.zeros(SHARED * len(SHOTS))
    pull = np.tile([PLACE_METRES] * 3 + [LENS_STEPS], len(SHOTS)) ** -2.0
    own = [{shot: np.zeros(OWN) for shot in instant} for instant in instants]
    for number in range(ROUNDS):
        matrix, right_side = np.diag(pull), -pull * shared
        solved = []
        for instant, numbers in zip(instants, own):
            part = solve_instant(instant, shared, numbers)
            matrix += part.matrix
            right_side += part.right_side
            solved.append(part)
        step = np.linalg.solve(matrix, right_side)
        shared = shared + step
        for part, numbers in zip(solved, own):
            for place, shot in enumerate(numbers):
                own_step = part.own_step - part.follows_shared @ step
                numbers[shot] = numbers[shot] + own_step[OWN * place:OWN * (place + 1)]
        print("round", number, "largest step %.3f" % np.abs(step).max(), flush=True)
        if np.abs(step).max() < SMALL_ENOUGH:
            break
    return shared, own


class SolvedInstant(NamedTuple):
    """One instant's part in the equations for the shared numbers, and how its own follow."""

    matrix: np.ndarray
    right_side: np.ndarray
    own_step: np.ndarray  # if the shared numbers stay
    follows_shared: np.ndarray


def solve_instant(
        instant: Instant, shared: np.ndarray, own: dict[Shot, np.ndarray]) -> SolvedInstant:
    """The equations of one instant, with its own numbers taken out of them."""
    now = np.concatenate([shared, *own.values()])
    on_lines = nearest_on_lines(instant, cameras_from(instant, now))
    errors, weights, soft_limits = errors_of(instant, now, on_lines)
    # Each error counts for less the larger it is.
    weights = weights / np.sqrt(1 + (errors / soft_limits) ** 2)
    slopes = np.array([
        (errors_of(instant, now + nudge, on_lines)[0] - errors) / NUDGE
        for nudge in NUDGE * np.eye(len(now))]).T
    slopes = slopes * weights[:, None]
    matrix, right_side = slopes.T @ slopes, -slopes.T @ (errors * weights)
    count = len(shared)
    inverse = np.linalg.inv(matrix[count:, count:] + HOLD * np.eye(len(now) - count))
    own_step = inverse @ (right_side[count:] - HOLD * now[count:])
    between = matrix[:count, count:]
    return SolvedInstant(
        matrix[:count, :count] - between @ inverse @ between.T,
        right_side[:count] - between @ own_step, own_step, inverse @ between.T)


def cameras_from(instant: Instant, numbers: np.ndarray) -> dict[Shot, Camera]:
    """The cameras of an instant. numbers: the shared ones, then those of each view in it."""
    own = numbers[SHARED * len(SHOTS):].reshape(-1, OWN)
    return {
        shot: moved_camera(seen.camera, shared_of(shot, numbers), own[place])
        for place, (shot, seen) in enumerate(instant.items())}


def shared_of(shot: Shot, shared: np.ndarray) -> np.ndarray:
    """A view's part of the shared numbers."""
    start = SHARED * SHOTS.index(shot)
    return shared[start:start + SHARED]


def moved_camera(camera: Camera, shared: np.ndarray, own: np.ndarray) -> Camera:
    """A camera with another place and lens, zoomed and turned."""
    turn = cv2.Rodrigues(own[1:] * THOUSANDTH)[0]
    return ptz_camera(
        camera.position + shared[:3], turn @ camera.rotation,
        camera.focal * np.exp(own[0] * THOUSANDTH), camera.size,
        image_kd(camera) + shared[3] * LENS_STEP)


def nearest_on_lines(
        instant: Instant, cameras: dict[Shot, Camera]) -> dict[tuple[Shot, str], OnLines]:
    """For every pixel of paint, the place on its line that is nearest to it in the picture."""
    nearest = {}
    for shot, seen in instant.items():
        for name, pixels in seen.lines.items():
            places = points3(name, LINE_POINTS)
            drawn = cameras[shot].project(places)
            visible = np.isfinite(drawn).all(1)
            places, drawn = places[visible], drawn[visible]
            distances = np.linalg.norm(pixels[:, None] - drawn[None], axis=2)
            index = np.clip(distances.argmin(1), 1, len(drawn) - 2)
            along = drawn[index + 1] - drawn[index - 1]
            along = along / np.linalg.norm(along, axis=1, keepdims=True)
            across = np.column_stack([-along[:, 1], along[:, 0]])
            nearest[shot, name] = OnLines(places[index], across)
    return nearest


def errors_of(
        instant: Instant, numbers: np.ndarray,
        on_lines: dict[tuple[Shot, str], OnLines]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every error at an instant in pixels, what each weighs, and its soft limit."""
    cameras = cameras_from(instant, numbers)
    errors, weights, soft_limits = [np.zeros(0)], [np.zeros(0)], [np.zeros(0)]
    for (shot, name), line in on_lines.items():
        pixels = instant[shot].lines[name]
        off = pixels - cameras[shot].project(line.places)
        errors.append(np.nan_to_num((off * line.across).sum(1)))
        weights.append(np.full(len(pixels), len(pixels) ** -0.5))
        soft_limits.append(np.full(len(pixels), SOFT_LINE_PIXELS))
    for role in {role: None for seen in instant.values() for role in seen.players}:
        shots = [shot for shot, seen in instant.items() if role in seen.players]
        if len(shots) < 2:
            continue
        seen_at = {shot: instant[shot].players[role] for shot in shots}
        places = where_lines_meet(cameras, seen_at)
        for shot, pixels in seen_at.items():
            errors.append((cameras[shot].project(places) - pixels).ravel())
            weights.append(np.full(pixels.size, len(pixels) ** -0.5 / PLAYER_PIXELS))
            soft_limits.append(np.full(pixels.size, SOFT_PLAYER_PIXELS))
    return np.concatenate(errors), np.concatenate(weights), np.concatenate(soft_limits)


def where_lines_meet(cameras: dict[Shot, Camera], pixels: dict[Shot, np.ndarray]) -> np.ndarray:
    """The places nearest the lines of sight through the pixels, one place a row."""
    matrix, right_side = 0, 0
    for shot, in_picture in pixels.items():
        rays = cameras[shot].rays(in_picture)
        across = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        matrix = matrix + across
        right_side = right_side + across @ cameras[shot].position
    return np.linalg.solve(matrix, right_side[:, :, None])[:, :, 0]


# ---- Where a view is held

def is_held(shot: Shot, instant: Instant) -> bool:
    """Whether a view shows enough at an instant to say where its camera looks.

    That is many painted lines, or some paint and a player whom another view sees too.
    """
    line_count = len(instant[shot].lines)
    seen_by_others = {role for other, seen in instant.items() if other != shot
                      for role in seen.players}
    has_shared_player = bool(seen_by_others & set(instant[shot].players))
    return line_count >= ENOUGH_LINES or (line_count > 0 and has_shared_player)


def held_frames(shot: Shot, frames: list[FrameIndex], instants: list[Instant]) -> set[FrameIndex]:
    """The frames of a view in its stretches of held instants, but for the shortest ones.

    frames: of the view, at each instant. What comes before its first instant or after its last
    belongs to that one.
    """
    held = set()
    in_view = [(frame, instant) for frame, instant in zip(frames, instants) if shot in instant]
    first, last = CLIP.shot_range[shot]
    for is_good, group in itertools.groupby(in_view, key=lambda each: is_held(shot, each[1])):
        stretch = [frame for frame, _ in group]
        if not is_good or stretch[-1] - stretch[0] < SHORTEST_HELD * FRAMES_PER_SECOND:
            continue
        start = first if stretch[0] == in_view[0][0] else stretch[0]
        end = last if stretch[-1] == in_view[-1][0] else stretch[-1]
        held.update(range(start, end + 1))
    return held


# ---- The result

def refitted_cameras(
        place: int, cameras: CamerasInShot, frames: list[FrameIndex], shared: np.ndarray,
        own: list[dict[Shot, np.ndarray]]) -> CamerasInShot:
    """A camera for every picture of a shot: between two instants the change is in proportion.

    place: of the shot in SHOTS; frames: its frame at each instant.
    """
    shot = SHOTS[place]
    changes = {frame: numbers[shot] for frame, numbers in zip(frames, own) if shot in numbers}
    if CLIP.largest_jump_in_fit is not None:
        changes = without_jumps(changes, cameras, shared_of(shot, shared))
    return {
        frame: moved_camera(camera, shared_of(shot, shared), change_at(frame, changes))
        for frame, camera in cameras.items()}


def change_at(frame: FrameIndex, changes: dict[FrameIndex, np.ndarray]) -> np.ndarray:
    """A view's own numbers at a picture, in proportion between those at the instants round it."""
    at_instants = np.array(list(changes.values()))
    return np.array([
        np.interp(frame, list(changes), at_instants[:, which]) for which in range(OWN)])


def without_jumps(
        changes: dict[FrameIndex, np.ndarray], cameras: CamerasInShot,
        shared: np.ndarray) -> dict[FrameIndex, np.ndarray]:
    """The changes without the instants at which the fit made one picture jump, the worst first.

    The cameras from before the fit follow the picture smoothly, so a change that is not between
    its neighbours' is a fit to the wrong paint. shared: the view's part of the shared numbers.
    """
    left = dict(changes)
    while len(left) > 2:
        jumps = {}
        for frame in list(left)[1:-1]:
            if frame not in cameras:
                continue
            others = {other: change for other, change in left.items() if other != frame}
            jumps[frame] = track.moved(
                moved_camera(cameras[frame], shared, left[frame]),
                moved_camera(cameras[frame], shared, change_at(frame, others)))
        worst = max(jumps, key=jumps.get, default=None)
        if worst is None or jumps[worst] <= CLIP.largest_jump_in_fit:
            break
        print("left out, a jump of %.0f pixels at frame %d" % (jumps[worst], worst))
        del left[worst]
    return left


def describe_changes(
        shared: np.ndarray, before: CamerasByShot, after: CamerasByShot) -> JsonDict:
    """How far each camera moved, and the picture with it for a man in the middle of the pitch."""
    return {
        str(shot): dict(
            place_moved_m=np.round(shared_of(shot, shared)[:3], 3).tolist(),
            lens_changed=round(float(shared_of(shot, shared)[3] * LENS_STEP), 4),
            picture_moved_px={
                str(frame): round(track.moved(before[shot][frame], after[shot][frame]), 1)
                for frame in list(after[shot])[::int(FRAMES_PER_SECOND / 2)]})
        for shot in SHOTS}


if __name__ == "__main__":
    main()
