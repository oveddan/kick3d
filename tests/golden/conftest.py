"""Set-up of every golden test: import paths, a closed network, and no key helper."""
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import closed_network  # noqa: E402
import codec  # noqa: E402
import names  # noqa: E402

# Recordings that only the kind of machine they were made on answers alike, even with the allowance in codec.py. They
# still run elsewhere, and a difference is reported as expected (xfail), with the reason.
HASHED = "the recording is a hash, which one different last bit changes"
TIED = "choices that are equally good are taken in another order"
ROUNDED = "a number right between two roundings falls on the other side"
DIFFERENT_ELSEWHERE = {
    "laptop.pictures_by_number-usual": HASHED, "laptop.pictures_by_number-small": HASHED, "laptop.pictures_by_number-large": HASHED,
    "missing_number.motion_numbers": HASHED,
    "missing_number.motion_stages-vinicius/pixel": HASHED, "missing_number.motion_stages-vinicius/confidence": HASHED,
    "missing_number.motion_stages-vinicius/camera": HASHED, "missing_number.motion_stages-debruyne/pixel": HASHED,
    "missing_number.motion_stages-debruyne/confidence": HASHED, "missing_number.motion_stages-debruyne/camera": HASHED,
    "track.ball_track-strict": ROUNDED, "track.ball_track-loose": ROUNDED,
    "body3d.person": TIED, "sequence.candidates": TIED, "missing_number.motion_candidates": TIED,
    "blocks.streaks-seriea": "OpenCV finds the corner of a box half a pixel away on other processors",
    "contact.tile_found_in_frame": "OpenCV scales a picture slightly differently on other processors",
    "passer.ball_after_the_shot": "a search for the best flight stops a hundred-thousandth away",
}


def case_of(test: str) -> str:
    """test_scenario[track.ball_track-loose] -> track.ball_track-loose"""
    return test.partition("[")[2].rstrip("]")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Says whether the numbers were compared exactly, so that a lenient run is not taken for an exact one."""
    terminalreporter.write_line(codec.how_exact(leave_out=lambda test: case_of(test) in DIFFERENT_ELSEWHERE))


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Marks the recordings of DIFFERENT_ELSEWHERE, except on the kind of machine they were made on."""
    if codec.IS_RECORDING_MACHINE:
        return
    for item in items:
        case = case_of(item.name)
        if case in DIFFERENT_ELSEWHERE:
            item.add_marker(pytest.mark.xfail(reason=DIFFERENT_ELSEWHERE[case], raises=AssertionError, strict=False))


def pytest_configure(config: pytest.Config) -> None:
    """Declares the marker of tests in which a failure is a judgment call."""
    config.addinivalue_line("markers", "advisory: error-path, advisory: a failure here is a "
                                       "judgment call, not a broken refactor")


@pytest.fixture(autouse=True)
def kept_apart(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No network, no key helper; the import path is put back afterwards."""
    codec.test_now = request.node.name
    monkeypatch.delenv("KICK3D_KEYHELPER", raising=False)
    path_before = list(sys.path)
    names.put_import_folders_first()
    with closed_network.closed():
        yield
    sys.path[:] = path_before
