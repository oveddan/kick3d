"""Made-up pictures that stand in for footage.

Each carries its frame number in its first pixels, so that the stand-ins for the models can tell
which stored answer belongs to it. Balls are painted where the stored run saw them."""
from typing import Any, NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

ColourImage = NDArray[np.uint8]         # shape (height, width, 3), blue-green-red
PixelPoint = NDArray[np.float64]        # shape (2,), x then y, pixels of the 1920 x 1080 frame
PixelPoints = NDArray[np.float64]       # shape (count, 2), the same
# One stored kick or one of its rows: decoded JSON.
Json = dict[str, Any]
Outline = tuple[list[list[int]], float]     # corners in pixels, and the finder's confidence

HEIGHT, WIDTH = 1080, 1920
BACKGROUND = 90                     # grey level
DIGIT_BASE = 200                    # a frame number is two grey pixels: number // 200, number % 200
BALL_FOR_BOTH = 250                 # grey level both stand-in ball finders see
BALL_FOR_SAM_ONLY = 225             # the stand-in detector misses this one: the backup is asked
STREAK = 150                        # neither finder sees it, only the search for blurred balls does
DETECTOR_SEES_FROM, SAM_SEES_FROM = 240, 200
USUAL_BALL_WIDTH = 14.0             # pixels, where the stored run has no outline for a view
CONFIDENCE = 0.9


class PaintedStreak(NamedTuple):
    """A blurred ball: a thick line."""

    centre: PixelPoint
    half: PixelPoint                # from the centre to one end
    thickness: int                  # pixels


def write_number(picture: ColourImage, frame: int) -> None:
    """Puts the frame number into the first two pixels."""
    picture[0, 0], picture[0, 1] = frame // DIGIT_BASE, frame % DIGIT_BASE


def read_number(picture: NDArray[np.uint8]) -> int:
    """The frame number of a picture, colour or grey."""
    first, second = (int(np.ravel(picture[0, column])[0]) for column in (0, 1))
    return first * DIGIT_BASE + second


def flat_picture(frame: int, level: int) -> ColourImage:
    """A picture of one grey level with its number."""
    picture = np.full((HEIGHT, WIDTH, 3), level, np.uint8)
    write_number(picture, frame)
    return picture


class FlatFilm:
    """Pictures of one grey level each. The level changes from picture to picture, except where the
    stored run said that a picture repeats the one before."""

    LEVEL_STEP, LEVELS, DARKEST = 29, 97, 40

    def __init__(self, views: list[Json], fps: float) -> None:
        """views: of a stored kick. fps: frames a second."""
        self.fps = fps
        self.repeats = {view["contact"] + offset for view in views
                        for offset in view.get("repeated") or []}

    def _level(self, frame: int) -> int:
        """The grey level of a picture: that of the last picture that was not a repeat."""
        while frame in self.repeats:
            frame -= 1
        return self.DARKEST + frame * self.LEVEL_STEP % self.LEVELS

    def grab(self, frames: list[int]) -> dict[int, ColourImage]:
        """{frame number: picture}"""
        return {frame: flat_picture(frame, self._level(frame)) for frame in frames}


def _ball_width(kick: Json, shot: int) -> float:
    """Pixels across the ball in one view: the middle of its stored outlines."""
    outlines = [find["ring"] for row in kick["finds"] if row["shot"] == shot
                for find in row["finds"]]
    widths = [np.ptp(np.array(outline)[:, 0]) for outline in outlines]
    return float(np.median(widths)) if widths else USUAL_BALL_WIDTH


def _painted_streak(row: Json, before: PixelPoint, after: PixelPoint, ball_width: float
                    ) -> PaintedStreak:
    """A stored streak as a line that points from the streak before to the streak after."""
    found = row["found"][0]
    direction = (after - before) / max(float(np.linalg.norm(after - before)), 1e-9)
    thickness = max(3, round(found["short"] * ball_width * 0.9))
    half_length = max(found["long"] * ball_width - thickness, 0) / 2
    return PaintedStreak(np.array(found["xy"]), direction * half_length, thickness)


class BallFilm:
    """Pictures with the balls and streaks of a stored run painted in."""

    def __init__(self, kick: Json) -> None:
        """kick: a stored kick with the outlines of the ball that were found."""
        self.shots = sorted({view["shot"] for view in kick["views"]})
        self.outlines: dict[int, tuple[list[PixelPoints], int]] = {
            row["frame"]: ([np.array(find["ring"]) for find in row["finds"]],
                           self._ball_level(row["shot"])) for row in kick["finds"]}
        self.streaks: dict[int, PaintedStreak] = {}
        first_round = (kick["streaks"] or [[]])[0]
        for shot in self.shots:
            rows = [row for row in first_round if row["shot"] == shot]
            self._add_streaks(rows, _ball_width(kick, shot))

    def _ball_level(self, shot: int) -> int:
        """In every third view the stand-in detector sees no ball."""
        only_sam = self.shots.index(shot) % 3 == 1
        return BALL_FOR_SAM_ONLY if only_sam else BALL_FOR_BOTH

    def _add_streaks(self, rows: list[Json], ball_width: float) -> None:
        """The streaks of one view."""
        rows = sorted(rows, key=lambda row: row["frame"])
        centres = [np.array(row["found"][0]["xy"]) for row in rows]
        for number, row in enumerate(rows):
            before, after = centres[max(number - 1, 0)], centres[min(number + 1, len(rows) - 1)]
            self.streaks[row["frame"]] = _painted_streak(row, before, after, ball_width)

    def grab(self, frames: list[int]) -> dict[int, ColourImage]:
        """{frame number: picture}"""
        return {frame: self._paint(frame) for frame in frames}

    def _paint(self, frame: int) -> ColourImage:
        """One picture: first its streak, then its balls."""
        picture = flat_picture(frame, BACKGROUND)
        if frame in self.streaks:
            centre, half, thickness = self.streaks[frame]
            start, end = (tuple(int(value) for value in point)
                          for point in (centre - half, centre + half))
            cv2.line(picture, start, end, (STREAK,) * 3, thickness)
        outlines, level = self.outlines.get(frame, ([], 0))
        for outline in outlines:
            cv2.fillPoly(picture, [outline.round().astype(np.int32)], (level,) * 3)
        return picture


def bright_outlines(picture: ColourImage, sees_from: int) -> list[Outline]:
    """Everything at least this bright: what the stand-in for a ball model answers."""
    bright = (picture[:, :, 0] >= sees_from).astype(np.uint8)
    rings = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return [(ring[:, 0].tolist(), CONFIDENCE) for ring in rings if len(ring) >= 3]
