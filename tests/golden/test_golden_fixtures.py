"""The fixtures themselves: complete, small, and free of anything that must not be in git."""
import re

import fixture_files
from test_golden_scenarios import SCENARIOS

LARGEST_FOLDER = 5_000_000          # bytes
# Home and temporary folders, email addresses, encoded pictures, and the usual starts of keys.
FORBIDDEN = {
    "path": re.compile(r"/Users/|/private/|/home/|/var/folders"),
    "email address": re.compile(r"[\w.]+@[\w-]+\.[a-z]{2,}"),
    "picture": re.compile(r"/9j/4AAQ|iVBORw0KGgo"),
    "key": re.compile(r"sk-[A-Za-z0-9]{16,}|rf_[A-Za-z0-9]{16,}|Bearer [A-Za-z0-9]")}


def test_every_scenario_has_its_answer() -> None:
    """No scenario without a recording and no recording without a scenario."""
    recorded = set(fixture_files.names_in("answers"))
    assert recorded == {name.replace("/", "+") for name in SCENARIOS}


def _texts_by_file_and_name() -> dict[tuple[str, str], str]:
    """The JSON text of every fixture of every kind."""
    return {(file.name, name): text for file in fixture_files.FIXTURES.iterdir()
            for name, text in fixture_files.texts_by_name(file).items()}


def test_fixtures_are_small() -> None:
    """Within the limits agreed for git: each fixture, and all files together."""
    fixture_sizes = [len(text.encode()) for text in _texts_by_file_and_name().values()]
    file_sizes = [file.stat().st_size for file in fixture_files.FIXTURES.iterdir()]
    assert max(fixture_sizes) < fixture_files.LARGEST_FIXTURE
    assert sum(file_sizes) < LARGEST_FOLDER


def test_fixtures_hold_nothing_private() -> None:
    """Numbers and plain text only."""
    found = [(fixture, kind) for fixture, text in _texts_by_file_and_name().items()
             for kind, pattern in FORBIDDEN.items() if pattern.search(text)]
    assert not found
