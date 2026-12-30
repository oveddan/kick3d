"""A free ball finder: what moved and is white, in one picture held against its neighbours.

The camera only turns and zooms, so the pictures a little before and after can be laid over this one
exactly. Their middle is the scene without the ball; what is brighter than that is something white
that moves. It finds the blurred ball behind a net, where the trained finders often fail. It cannot
say that a thing is a ball, so its sightings count only where two or more views agree in 3D.
"""
from numpy.typing import NDArray

from shared import cv2, np
from clip import CLIP
from goal_look import LONGEST_STREAK, STREAK_EXTRA_PIXELS, Sighting, ball_width_in_pixels
from ptz_track import Camera
from scene_types import ColourImage, FrameIndex, Metres, Point3D
from views import CamerasInShot, pixels_per_metre

# Every number below was chosen by hand on the Lamine Yamal clip.
NEIGHBOURS = (-6, -5, -4, 4, 5, 6)  # frames: far enough for the ball to have left its place
FEWEST_NEIGHBOURS = 3
FAR_AWAY = 30.0  # metres: where lines of sight are held against each other; any distance does
SMOOTHING = 0.25  # ball widths
SMALLEST_CHANGE = 5.0  # of 255: weaker than this is noise
NOISE_TIMES = 4.0  # a change must be this many times the crop's own noise
CORE_SHARE = 0.5  # the ball is where the change is at least this share of its strongest
MOST_FINDS = 4  # the strongest ones are kept

Grey = NDArray[np.uint8]
Change = NDArray[np.float32]


def whiteness(picture: ColourImage) -> Grey:
    """How much of the ball's own colour each pixel has, 0 to 255.

    For a white ball the darkest colour channel: high for white, low for grass and for a yellow
    shirt. For a yellow one, how much red and green there is over the blue: low for white.
    """
    if CLIP.ball_colour == "white":
        return picture.min(axis=2)
    blue, green, red = cv2.split(picture)
    return cv2.subtract(cv2.min(green, red), blue)


def find_moving_white(
        greys: dict[FrameIndex, Grey], cameras: CamerasInShot, frame: FrameIndex, place: Point3D,
        reach: Metres) -> list[Sighting]:
    """What moved round a place in one picture, as lines of sight, strongest first.

    greys: the shot's pictures as `whiteness` gives them.
    """
    camera = cameras[frame]
    half_side = int(reach * pixels_per_metre(camera, place))
    middle = camera.project(place[None])[0]
    left, top = (middle - half_side).astype(int)
    height, width = greys[frame].shape
    if not (0 < middle[0] < width and 0 < middle[1] < height):
        return []
    neighbours = [frame + step for step in NEIGHBOURS if frame + step in greys]
    if len(neighbours) < FEWEST_NEIGHBOURS:
        return []

    across, down = np.meshgrid(
        np.arange(left, left + 2 * half_side), np.arange(top, top + 2 * half_side))
    pixels = np.stack([across.ravel(), down.ravel()], 1).astype(float)
    far_places = camera.position + camera.rays(pixels) * FAR_AWAY
    laid_over = [
        lay_over(greys[other], cameras[other], far_places, across.shape) for other in neighbours]
    # A pixel that some picture lacks is NaN, and stays out.
    change = lay_over(greys[frame], camera, far_places, across.shape) - np.median(laid_over, 0)
    ball_width = ball_width_in_pixels(camera, place)
    change = cv2.GaussianBlur(
        np.nan_to_num(change).astype(np.float32), (0, 0), max(1.0, SMOOTHING * ball_width))
    longest = LONGEST_STREAK * ball_width + STREAK_EXTRA_PIXELS
    return [
        Sighting(
            xy=spot + [left, top], conf=strength / 255, wide=wide, by="motion",
            pos=np.array(camera.position), ray=camera.rays((spot + [left, top])[None])[0])
        for spot, strength, wide in strongest_spots(change) if wide < longest]


def lay_over(
        grey: Grey, camera: Camera, far_places: NDArray, shape: tuple[int, int]) -> Change:
    """A picture as another camera direction from the same place would show it; NaN outside it."""
    pixels = camera.project(far_places).reshape(*shape, 2).astype(np.float32)
    return cv2.remap(
        grey.astype(np.float32), pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))


def strongest_spots(change: Change) -> list[tuple[NDArray[np.float64], float, float]]:
    """The separate spots of change: (middle in pixels, strength, longer side), strongest first."""
    noise = float(np.median(np.abs(change)))
    limit = max(SMALLEST_CHANGE, NOISE_TIMES * noise)
    spots = []
    left_over = change.copy()
    while len(spots) < MOST_FINDS and left_over.max() > limit:
        strength = float(left_over.max())
        row, column = np.unravel_index(int(left_over.argmax()), change.shape)
        core = (left_over >= CORE_SHARE * strength).astype(np.uint8)
        _, labels = cv2.connectedComponents(core)
        rows, columns = np.where(labels == labels[row, column])
        weights = left_over[rows, columns]
        middle = np.array([np.average(columns, weights=weights), np.average(rows, weights=weights)])
        spots.append((middle, strength, float(max(np.ptp(rows), np.ptp(columns)) + 1)))
        left_over[rows, columns] = 0
    return spots
