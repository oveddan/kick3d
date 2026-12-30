"""Set-up of every golden test: import paths, a closed network, and no key helper."""
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import closed_network  # noqa: E402
import names  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Declares the marker of tests in which a failure is a judgment call."""
    config.addinivalue_line("markers", "advisory: error-path, advisory: a failure here is a "
                                       "judgment call, not a broken refactor")


@pytest.fixture(autouse=True)
def kept_apart(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No network, no key helper; the import path is put back afterwards."""
    monkeypatch.delenv("KICK3D_KEYHELPER", raising=False)
    path_before = list(sys.path)
    names.put_import_folders_first()
    with closed_network.closed():
        yield
    sys.path[:] = path_before
