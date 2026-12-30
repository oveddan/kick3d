"""The blocks that read pictures, on the De Bruyne video if it is on this machine: videos are not in
git, and without it these tests are skipped.

Against the numbers of run 4 of 2026-12-27 (fixtures debruyne_film and ball). Nothing here asks a
hosted model or the ViTPose service.
"""
import base64
import os
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from tests.workflow_engine import (DE_BRUYNE_VIDEO, ROOT, Json, assert_same, kit, load_definition,
                                   load_fixture, run_all_rows, run_step, runner)

pytestmark = pytest.mark.skipif(
    not DE_BRUYNE_VIDEO.is_file(),
    reason="the video is not here: %s" % DE_BRUYNE_VIDEO.relative_to(ROOT))
VIDEO = str(DE_BRUYNE_VIDEO)
WEIGHTS = ROOT / "pipeline/autocam/downloads/pnlcalib_weights"
CAMERA_WORKERS = 3                      # a real run has up to 14
THREADS_SETTING = "VECLIB_MAXIMUM_THREADS"

Known = dict[str, Json]                 # the content of the fixture debruyne_film
Image = NDArray[np.uint8]               # shape (height, width, 3)

# ---- the sheets of a shot, pixels and pictures
SHEET_TILES = 6                         # across and down
TILE_WIDTH, TILE_HEIGHT = 480, 270
BOX_PICTURES, SAMPLE_PICTURES = 6, 5    # sent after the 36 of the sheet


class InThisProcess:
    """In place of the process that holds the two PnLCalib networks: the same call, made here."""

    def submit(self, function: Callable[..., Any], *arguments: Any) -> Future:
        """As ProcessPoolExecutor.submit, whose arguments may be anything; done on return."""
        done = Future()
        done.set_result(function(*arguments))
        return done


@pytest.fixture(scope="module", autouse=True)
def camera_workers() -> Iterator[None]:
    """What kit.start() sets up for a real run, with fewer camera workers."""
    before = os.environ.get(THREADS_SETTING)
    os.environ[THREADS_SETTING] = "1"
    kit.paths()
    import parallel_run
    pool = ProcessPoolExecutor(CAMERA_WORKERS)
    kit._one.update(pool=pool, cams=parallel_run.Cores(pool, CAMERA_WORKERS), net=InThisProcess())
    yield
    kit._one["cams"].close()
    pool.shutdown()
    kit._one.clear()
    if before is None:
        del os.environ[THREADS_SETTING]
    else:
        os.environ[THREADS_SETTING] = before


@pytest.fixture(scope="module")
def known() -> Known:
    """What run 4 made of this video."""
    return load_fixture("debruyne_film")


def decoded(jpeg_as_text: str) -> Image:
    """A picture that was sent as text."""
    data = np.frombuffer(base64.b64decode(jpeg_as_text), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---- the shots
def test_shots_of_the_whole_file(known: Known) -> None:
    """The local way: the file read in one go gives the shots of run 4."""
    want = {key: known[key] for key in ("shots", "fps", "frames")}
    assert_same(run_step("video-to-shots", path=VIDEO), want)


def test_shots_from_pieces(known: Known) -> None:
    """The hosted way: the file in pieces, the cuts of each piece, joined, gives the same shots."""
    film = run_step("video-to-pieces", path=VIDEO, most=runner.PIECE)
    pieces = film["pieces"]
    assert all(piece["bytes"] <= runner.PIECE for piece in pieces)
    assert_same([without_video(piece) for piece in pieces], known["pieces"])

    cuts = [run_step("kick3d-piece-cuts", piece=piece) for piece in pieces]
    assert [found["decoded"] for found in cuts] == [piece["frames"] for piece in pieces]
    candidates = [candidate for found in cuts for candidate in found["candidates"]]
    assert_same(candidates, known["candidates"])
    joined = run_step("kick3d-join-cuts", candidates=candidates, fps=film["fps"],
                      frames=film["frames"])
    assert_same(joined["shots"], known["shots"])


def without_video(piece: dict[str, Json]) -> dict[str, Json]:
    """What is stored of a piece: all but the video itself and its size."""
    return {key: value for key, value in piece.items() if key not in ("video", "bytes")}


# ---- the pictures of a shot
def test_the_two_sheets_of_a_shot(known: Known) -> None:
    """The pictures that are taken, the facts about the shot, and the sizes of both sheets."""
    taken = run_step("sheet-frames", path=VIDEO, n=0, shot=known["shots"][0])
    pictures = taken["pictures"]
    assert_same(taken["row"], known["sheet"]["row"])
    tile_count = SHEET_TILES ** 2
    assert len(pictures) == tile_count + BOX_PICTURES + SAMPLE_PICTURES

    sheets = run_step("kick3d-sheets", pictures=pictures, row=taken["row"])
    assert_same(sheets["shot"], known["sheet"]["shot"])
    coarse_shape = (SHEET_TILES * TILE_HEIGHT, SHEET_TILES * TILE_WIDTH, 3)
    assert decoded(sheets["coarse"]).shape == coarse_shape
    sheet, first_of_six = decoded(sheets["sheet"]), decoded(pictures[tile_count])
    assert sheet.shape[1] // 2 >= first_of_six.shape[1]         # two across, not made smaller
    assert sheet.std() > 10                                     # not one plain colour


def test_every_picture_round_contact(known: Known) -> None:
    """2.2 s before the coarse contact to 0.6 s after, 25 a second, small enough for one request;
    never from before the shot."""
    shot = known["shots"][0]
    answer = run_step("contact-frames", path=VIDEO, shot=shot, coarse=117)
    assert answer["numbers"] == list(range(62, 133))
    assert len(answer["pictures"]) == 71
    bytes_a_character = 0.75                                    # base64: 4 characters for 3 bytes
    assert sum(len(picture["value"]) for picture in answer["pictures"]) * bytes_a_character <= 14e6

    near_the_start = run_step("contact-frames", path=VIDEO, shot=shot, coarse=20)
    assert near_the_start["numbers"][0] == 0


# ---- the camera and the view
@pytest.mark.skipif(not (WEIGHTS / "MV_kp").is_file(), reason="the PnLCalib weights are not here")
def test_the_camera_of_the_contact_picture(known: Known, tmp_path: Path) -> None:
    """The networks, our solver, no fallback needed: the camera of run 4."""
    answer = run_step("contact-to-camera", path=VIDEO, n=0, shot=known["shots"][0],
                      frame=known["view"]["contact"], kicker_box=known["kicker_box"],
                      drawing=str(tmp_path / "camera_%s.jpg"))
    assert_same({key: answer["found"][key] for key in known["found"]}, known["found"])
    assert_same(answer["view"], known["view"])
    assert decoded(answer["jpeg"]["value"]).shape == (1080, 1920, 3)


def test_the_view_round_contact(known: Known) -> None:
    """Cameras of the pictures round contact, the crops of the first ring, and the view in numbers,
    as run 4 had them."""
    view, want = known["view"], known["numbers"]
    followed = run_step("follow-camera", path=VIDEO, view=view, reach=[], asked=[])
    first_ring = list(range(-6, 7))
    assert followed == dict(rings=[first_ring, [-12, -9]], failed="")
    assert_asked_pictures_are_left_out(view, first_ring)
    crops = run_step("kicker-crops", path=VIDEO, view=view, ring=first_ring, seen=[])["rows"]
    assert [crop["offset"] for crop in crops] == first_ring
    assert_crop_holds_the_kicker(next(crop for crop in crops if crop["offset"] == 0), view["box"])

    seen = [dict(offset=int(offset), corner=[0, 0], expected=view["box"], people=people)
            for offset, people in want["people"].items()]
    answer = run_step("view-to-numbers", path=VIDEO, view=view, seen=seen, failed="")
    numbers = answer["numbers"]
    # the ViTPose service is cut off here: the body goes on without toes, and it is said
    assert numbers.pop("toes", {}) == {}
    assert "no toes" in answer["toe_note"]
    # said since 2026-12-28, after the numbers were stored
    had_people = sum(bool(picture["people"]) for picture in seen)
    assert numbers.pop("looked") == dict(asked=len(seen), had_people=had_people)
    assert_same(numbers, want)


def assert_asked_pictures_are_left_out(view: dict[str, Json], first_ring: list[int]) -> None:
    """Pictures that were already asked for do not come again."""
    again = run_step("follow-camera", path=VIDEO, view=view, reach=[], asked=[0, -9])
    assert again["rings"] == [[offset for offset in first_ring if offset != 0], [-12]]


def assert_crop_holds_the_kicker(crop: dict[str, Json], box: list[float]) -> None:
    """The crop of the contact picture has the kicker's box inside it, where it should be.

    box: his box in the whole picture, [left, top, right, bottom] in pixels.
    """
    assert crop["expected"] == pytest.approx(box, abs=1e-3)     # through the camera and back
    in_whole_picture = [pixel + offset for pixel, offset in zip(crop["box"], crop["corner"] * 2)]
    assert in_whole_picture == pytest.approx(crop["expected"])
    left, top, right, bottom = crop["box"]
    height, width = decoded(crop["image"]["value"]).shape[:2]
    assert 0 < left < right < width
    assert 0 < top < bottom < height


def test_a_failed_view_still_gives_its_contact_picture(known: Known) -> None:
    """Without the pictures round contact, the view has one camera and one time."""
    answer = run_step("view-to-numbers", path=VIDEO, view=known["view"], seen=[],
                      failed="failed: no pictures")
    numbers = answer["numbers"]
    assert numbers["cameras"] == {"0": numbers["camera"]}
    assert numbers["clock"] == {"0": 0}


def test_toes_missing_leave_the_people_as_they_are(known: Known) -> None:
    """The ViTPose service is cut off here: the people come back unchanged, and it is said."""
    people = known["numbers"]["people"]["0"]
    answer = run_step("contact-toes", path=VIDEO, view=known["view"], people=people)
    assert answer["people"] == people
    assert "no toes" in answer["note"]
    answer = run_step("contact-toes", path=VIDEO, view=known["view"], people=[])
    assert answer == dict(people=[], note="nobody to give toes to")


# ---- the ball's streaks
def test_streaks_along_the_flight() -> None:
    """ball-crops, then kick3d-ball-streaks. The same streaks as Roboflow's answer of 2026-12-24, to
    0.2 pixel (0.11 measured). Not exactly the same: probably because Roboflow makes a JPEG of each
    picture once more on its way in."""
    stored = load_fixture("ball")
    looks = stored["streak_looks"]
    crops = run_step("ball-crops", path=VIDEO, looks=looks)["rows"]
    assert [crop["place"] for crop in crops] == [
        dict(shot=look["shot"], frame=look["frame"]) for look in looks]
    assert {crop["rule"] for crop in crops} == {"never", "if nothing"}

    first_row = run_all_rows(load_definition("kick3d-ball-streaks"),
                             image=[crop["image"] for crop in crops],
                             look=[crop["look"] for crop in crops], flight=stored["flight"])[0]
    pictures, want_pictures = first_row["streaks"], stored["streaks"][0]
    assert [picture_facts(picture) for picture in pictures] == [
        picture_facts(picture) for picture in want_pictures]
    for picture, want in zip(pictures, want_pictures):
        for streak, want_streak in zip(picture["found"], want["found"]):
            assert streak_pixels(streak) == pytest.approx(streak_pixels(want_streak), abs=0.2)


def picture_facts(picture: dict[str, Json]) -> tuple[int, int, int]:
    """Which picture it is, and how many streaks were found in it."""
    return picture["shot"], picture["frame"], len(picture["found"])


def streak_pixels(streak: dict[str, Json]) -> list[float]:
    """Where a streak is and how large, in pixels: x, y, short side, long side."""
    return [*streak["xy"], streak["short"], streak["long"]]
