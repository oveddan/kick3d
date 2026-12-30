"""Step 5: the ball followed from the shot back through the move, and on after it.

It goes outwards from where the live run has the ball at contact, STEP_SECONDS at a time. The
pictures of several instants are asked for together, each round where the ball should be then; the
answers are read in order, and what was asked at a wrong place is asked again. Looked at with the
hosted definition kick3d-ball-looks: our detector everywhere, SAM 3 only where it is needed at the
end (`fill`).

A place always needs two views (pipeline/passer/goal_look.py, `agree`). Writes sightings.json, in the shape
kick3d-ball-track wants, and ball_rough.json.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import clip  # noqa: F401
from shared import OUT, cv2, np, video
from ask_workflow import ask
from clip import CLIP
from file_io import write_json
from goal_look import (
    HALF_CROP, agree, ball_width_in_pixels, could_be_ball, crop_corner, cut_crop, middle_and_width)
from hosted import image as as_input
from picture_geometry import is_in_picture
from scene_types import BALL_RADIUS
from tell import HOSTED_WORKFLOW, tell
from views import SHOTS, exact_frame, load_cameras, seconds_from_shot

LOOKS = "workflows_run/hosted/kick3d-ball-looks"
STEP_SECONDS = 0.04
COARSE = 2  # steps from one instant to the next on the way out; those between are asked for at the end
INSTANTS_AT_ONCE = 5
FASTEST = 30.0  # m/s
POINT_ERROR = 0.3  # metres
ROUGH_LIMIT = 0.25  # metres from a line of sight
STILL_IN_CROP = 0.6  # of half a crop: a guess further off than this is asked again
POINTS_FOR_SPEED = 4
OLDEST_FOR_SPEED = 0.3  # seconds
FASTEST_GUESS = 28.0  # m/s
LONGEST_LOST = 0.7  # seconds without the ball before it is given up
TILES = [(across, down) for across in (-1, 1) for down in (-1, 1)]  # of a wide look
JPEG_QUALITY = 95
LONGEST_HOLE_FILLED = 0.5  # seconds
MOST_PICTURES = 24  # in one request
PICTURES_IN_ROUND = 6  # the same while one round waits for the last: small requests side by side are sooner back
AT_REST_SECONDS, AT_REST_METRES = 0.4, 0.2  # a ball that moved less in this time lies still


class Search:
    """The cameras, the pictures and everything seen so far."""

    def __init__(self) -> None:
        self.cameras = load_cameras()
        self.source = video()
        self.pictures: dict[tuple[int, int], Any] = {}
        self.seen: dict[int, dict[int, dict]] = {}  # {step: {shot: what was found}}
        self.met: dict[int, Any] = {0: np.array(CLIP.launch_place, float)}
        self.pool = ThreadPoolExecutor(8)
        self.longest_lost = LONGEST_LOST
        self.most_rounds = 1000  # of requests in `follow`

    def frame(self, shot: int, step: int) -> int | None:
        """The picture of a view nearest an instant, if it has a camera."""
        frame = int(round(exact_frame(shot, step * STEP_SECONDS)))
        return frame if frame in self.cameras[shot] else None

    def read(self, steps: list[int]) -> None:
        """Reads the pictures of these instants and forgets the others."""
        wanted = {(shot, frame) for shot in SHOTS for step in steps
                  if (frame := self.frame(shot, step)) is not None}
        self.pictures = {key: picture for key, picture in self.pictures.items() if key in wanted}

        def grab(shot: int) -> dict:
            frames = [frame for of_shot, frame in wanted - set(self.pictures) if of_shot == shot]
            return {(shot, frame): picture
                    for frame, picture in (self.source.grab(frames) if frames else {}).items()}

        for found in self.pool.map(grab, SHOTS):
            self.pictures.update(found)

    def look(self, guesses: dict[int, Any], rule: str = "never", wide: bool = False,
             most: int = MOST_PICTURES) -> dict:
        """What each view shows round the guess at each instant: {step: {shot: {frame, found}}}."""
        jobs = []
        for step, guess in guesses.items():
            for shot in SHOTS:
                frame = self.frame(shot, step)
                if frame is None:
                    continue
                camera = self.cameras[shot][frame]
                pixel = camera.project(np.asarray(guess)[None])[0]
                if not is_in_picture(pixel):
                    continue
                middles = [pixel] if not wide else [
                    pixel + np.array(tile) * HALF_CROP * 0.9 for tile in TILES]
                corners = {crop_corner(middle) for middle in middles}
                jobs += [(step, shot, frame, corner, guess) for corner in sorted(corners)]
        looks: dict[int, dict[int, dict]] = {step: {} for step in guesses}
        parts = [jobs[start:start + most] for start in range(0, len(jobs), most)]
        for part, rows in zip(parts, self.pool.map(lambda part: self.ask(part, rule), parts)):
            for (step, shot, frame, _, guess), row in zip(part, rows):
                look = looks[step].setdefault(shot, dict(frame=frame, found=[]))
                look["found"] += self.sightings(row["found"]["finds"], shot, frame, guess)
        return looks

    def ask(self, jobs: list[tuple], rule: str) -> list[dict]:
        """One request to the hosted definition: a row for each crop."""
        images = []
        for _, shot, frame, corner, _ in jobs:
            crop = cut_crop(self.pictures[shot, frame], corner)
            images.append(as_input(cv2.imencode(
                ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()))
        side = 2 * HALF_CROP
        return ask(LOOKS, dict(
            image=images, crop=[[0, 0, side, side]] * len(jobs), sam3_rule=[rule] * len(jobs),
            corner=[list(map(int, job[3])) for job in jobs], place=[{}] * len(jobs)))

    def sightings(self, finds: list[dict], shot: int, frame: int, guess: Any) -> list[dict]:
        """The finds of a ball's size, as lines of sight."""
        camera = self.cameras[shot][frame]
        width_wanted = ball_width_in_pixels(camera, np.asarray(guess, float))
        good = []
        for find in finds:
            middle, width = middle_and_width(find["ring"], (0, 0))
            if could_be_ball(find["conf"], width, width_wanted):
                good.append(dict(xy=middle, conf=find["conf"], wide=float(width), by=find["by"],
                                 pos=np.array(camera.position), ray=camera.rays(middle[None])[0]))
        return good

    # ---- the way out from the shot
    def guess(self, step: int, direction: int) -> tuple[Any, int]:
        """Where the ball should be at an instant, and the last instant at which it was found."""
        steps = sorted((each for each in self.met if each * direction >= 0),
                       key=lambda each: abs(each - step))
        nearest = steps[0]
        recent = [each for each in steps[:POINTS_FOR_SPEED]
                  if abs(each - nearest) * STEP_SECONDS <= OLDEST_FOR_SPEED]
        place = self.met[nearest]
        if len(recent) >= 3:
            times = np.array(recent, float) * STEP_SECONDS
            velocity = np.polyfit(times, np.array([self.met[each] for each in recent]), 1)[0]
            speed = np.linalg.norm(velocity)
            velocity *= min(1.0, FASTEST_GUESS / max(speed, 1e-6))
            place = place + velocity * (step - nearest) * STEP_SECONDS
            place = np.array([place[0], place[1], max(place[2], BALL_RADIUS)])
        return place, nearest

    def accept(self, step: int, direction: int) -> bool:
        """Takes the place the views agree on, if the ball can have come there."""
        guess, nearest = self.guess(step, direction)
        reach = POINT_ERROR + FASTEST * abs(step - nearest) * STEP_SECONDS
        finds = {shot: look["found"] for shot, look in self.seen[step].items() if look["found"]}
        agreed = agree(finds, self.met[nearest], reach, ROUGH_LIMIT)
        if agreed is None or agreed.place[2] < -ROUGH_LIMIT:
            return False
        self.met[step] = agreed.place
        return True

    def tell(self, steps: Any, direction: str) -> None:
        """The event with the places met at these instants."""
        points = [dict(time=step * STEP_SECONDS, place=self.met[step])
                  for step in steps if step in self.met]
        if points:
            tell("whole_ball", HOSTED_WORKFLOW,
                 "The ball is found in several views and placed in 3D where they meet.",
                 [LOOKS.rsplit("/", maxsplit=1)[-1]], points=points, direction=direction, rough=True)

    def at_rest(self, step: int) -> bool:
        """Whether the ball has stopped by this instant."""
        recent = [each for each in self.met if 0 <= step - each <= AT_REST_SECONDS / STEP_SECONDS]
        if len(recent) < POINTS_FOR_SPEED or (max(recent) - min(recent)) * STEP_SECONDS < (
                AT_REST_SECONDS - COARSE * STEP_SECONDS):
            return False
        return max(np.linalg.norm(self.met[each] - self.met[max(recent)])
                   for each in recent) < AT_REST_METRES

    def off_crop(self, step: int, asked: Any, direction: int) -> bool:
        """Whether the ball should by now be far from where it was looked for."""
        guess, _ = self.guess(step, direction)
        for shot in SHOTS:
            frame = self.frame(shot, step)
            if frame is not None:
                pixels = self.cameras[shot][frame].project(np.array([guess, asked]))
                if np.abs(pixels[0] - pixels[1]).max() > STILL_IN_CROP * HALF_CROP:
                    return True
        return False

    def follow(self, last_step: int, first_step: int = 0) -> str:
        """Outwards from the shot, or from `first_step`, to an instant. Returns why it stopped."""
        direction = 1 if last_step > 0 else -1
        stride = direction * COARSE
        step = first_step + stride
        rounds = 0
        while abs(step) <= abs(last_step):
            rounds += 1
            if rounds > self.most_rounds:
                return "enough"
            block = [each for each in range(step, step + stride * INSTANTS_AT_ONCE, stride)
                     if abs(each) <= abs(last_step)]
            self.read(block)
            guesses = {each: self.guess(each, direction)[0] for each in block}
            looks = self.look(guesses, most=PICTURES_IN_ROUND)
            next_step = block[-1] + stride
            before = set(self.met)
            for each in block:
                if self.off_crop(each, guesses[each], direction):
                    next_step = each
                    break
                self.seen[each] = looks[each]
                if not self.accept(each, direction):
                    _, nearest = self.guess(each, direction)
                    if self.look_wider(each, nearest, direction):
                        next_step = each + stride
                        break
            self.tell(sorted(set(self.met) - before, key=abs), "back" if direction < 0 else "ahead")
            step = next_step
            if direction > 0 and self.at_rest(max(self.met)):
                return "it lies still since %.2f s" % (max(self.met) * STEP_SECONDS - AT_REST_SECONDS)
            _, nearest = self.guess(step, direction)
            if abs(step - nearest) * STEP_SECONDS > self.longest_lost:
                return "lost since %.2f s" % (nearest * STEP_SECONDS)
        return "the end of the window"

    def look_wider(self, step: int, nearest: int, direction: int) -> bool:
        """A second look at one instant, round the last place and over four times the area."""
        looks = self.look({step: self.met[nearest]}, wide=True, most=PICTURES_IN_ROUND)[step]
        for shot, look in looks.items():
            self.seen[step].setdefault(shot, dict(frame=look["frame"], found=[]))["found"] += [
                find for find in look["found"]
                if all(np.linalg.norm(find["xy"] - other["xy"]) > 2
                       for other in self.seen[step][shot]["found"])]
        return self.accept(step, direction)

    def between(self) -> dict[int, Any]:
        """Where the ball should be at the instants not met yet that lie between two that were."""
        known = sorted(self.met)
        guesses = {}
        for start, end in zip(known, known[1:]):
            if 1 < end - start <= LONGEST_HOLE_FILLED / STEP_SECONDS:
                for step in range(start + 1, end):
                    share = (step - start) / (end - start)
                    guesses[step] = (1 - share) * self.met[start] + share * self.met[end]
        return guesses

    def fill(self, rule: str) -> None:
        """All instants of `between` at once, with or without SAM 3; those that agree are met."""
        guesses = self.between()
        if not guesses:
            return
        self.read(sorted(guesses))
        before = set(self.met)
        for step, looks in self.look(guesses, rule=rule).items():
            self.seen[step] = looks
            finds = {shot: look["found"] for shot, look in looks.items() if look["found"]}
            nearest = min(self.met, key=lambda each: abs(each - step))
            reach = POINT_ERROR + FASTEST * abs(step - nearest) * STEP_SECONDS
            agreed = agree(finds, self.met[nearest], reach, ROUGH_LIMIT)
            if agreed is not None:
                self.met[step] = agreed.place
        self.tell(sorted(set(self.met) - before), "between")


def main() -> None:
    """Follows the ball both ways and writes what was seen."""
    start, end = CLIP.earliest, CLIP.latest
    back, ahead = Search(), Search()
    with ThreadPoolExecutor(2) as pool:
        why_back = pool.submit(back.follow, int(start / STEP_SECONDS))
        why_ahead = pool.submit(ahead.follow, int(end / STEP_SECONDS))
        print("back:", why_back.result(), "| ahead:", why_ahead.result())
    whole = Search()
    whole.seen, whole.met = {**back.seen, **ahead.seen}, {**back.met, **ahead.met}
    # the shot itself
    whole.read([0])
    whole.seen[0] = whole.look({0: whole.met[0]}, rule="if nothing")[0]
    whole.fill("never")
    whole.fill("always")  # where fewer than two views agreed: SAM 3 too
    write_sightings(whole)


def write_sightings(search: Search) -> None:
    """Everything that was seen, for ball_track.py, and the rough places."""
    rows = []
    for step, looks in sorted(search.seen.items()):
        for shot, look in looks.items():
            rows.append(dict(
                shot=shot, t=round(seconds_from_shot(shot, look["frame"]), 5), frame=look["frame"],
                pos=np.round(search.cameras[shot][look["frame"]].position, 4).tolist(),
                finds=[dict(ray=np.round(find["ray"], 7).tolist(), conf=round(find["conf"], 3),
                            by=find["by"], xy=np.round(find["xy"], 2).tolist())
                       for find in look["found"]]))
    write_json(OUT / "sightings.json", rows)
    write_json(OUT / "ball_rough.json", {
        str(round(step * STEP_SECONDS, 3)): np.round(place, 3).tolist()
        for step, place in sorted(search.met.items())}, indent=1)
    looked = sorted(search.seen)
    print("instants", len(looked), "met", len(search.met),
          "from %.2f to %.2f" % (looked[0] * STEP_SECONDS, looked[-1] * STEP_SECONDS))
