"""Every module the pages of app/explorer/ import is one that their server, serve_live.py, hands out.

The browser asks for each import by its address; one address the server does not know and the page stays
empty. The built files are not in git, so a module is read from its source in src/ where it has one. The
pages Vite bundles (show/live_react.js, show/live_story.js) are read only where they are built: a bundle
should import nothing.
"""
import re
import sys
from pathlib import Path
from urllib.parse import urljoin

import pytest

EXPLORER = Path(__file__).resolve().parent.parent / "app/explorer"
sys.path.insert(0, str(EXPLORER))
import serve_live  # noqa: E402

PAGES = ["/live.html", "/show.html"]
MODULE_IN_PAGE = re.compile(r"""<script type="module" src="([^"]+)"|'(\./[^']+\.js)'""")
# tsc drops an "import type", so the browser never asks for that one
MODULE_IN_SCRIPT = re.compile(
    r"""^(?:import|export)\s+(?!type\b)(?:[\w*{][^;'"]*?\bfrom\s*)?['"](\.[^'"]+)['"]"""
    r"""|\bimport\(\s*['"](\.[^'"]+)['"]""", re.MULTILINE)


def imports_of(address: str) -> list[str]:
    """The addresses of the modules that the page or module at this address imports."""
    source = EXPLORER / "src" / address[1:].replace(".js", ".ts")
    file = source if source.is_file() else EXPLORER / address[1:]
    if not file.is_file():
        return []  # a bundle that is not built here
    pattern = MODULE_IN_PAGE if address.endswith(".html") else MODULE_IN_SCRIPT
    names = [next(filter(None, groups)) for groups in pattern.findall(file.read_text())]
    return [urljoin(address, name) for name in names]


def modules_of_page(page: str) -> set[str]:
    """The addresses of all modules the browser asks for to show this page."""
    found, waiting = set(), imports_of(page)
    while waiting:
        address = waiting.pop()
        if address not in found:
            found.add(address)
            waiting += imports_of(address)
    return found


@pytest.mark.parametrize("page", PAGES)
def test_every_module_of_a_page_is_served(page):
    modules = modules_of_page(page)
    assert modules, "no module found in the page"
    server_files = serve_live.Files()
    not_served = [address for address in sorted(modules)
                  if server_files.get(address, (None, None))[0] != EXPLORER / address[1:]]
    assert not not_served


def test_the_walk_finds_the_modules():
    live, show = map(modules_of_page, PAGES)
    assert {"/live.js", "/live/kicker_found.js", "/show/space.js", "/show/live_react.js", "/show/live_story.js"} <= live
    assert {"/show.js", "/show/space.js", "/geometry.js"} <= show


def test_every_compiled_module_could_be_imported():
    """Also those that only a bundle uses today, with digits in their names or not."""
    server_files = serve_live.Files()
    for folder in ("live", "show"):
        for source in (EXPLORER / "src" / folder).glob("*.ts"):
            address = f"/{folder}/{source.stem}.js"
            assert server_files.get(address, (None, None))[0] == EXPLORER / address[1:]


@pytest.mark.parametrize("address", [
    "/live/../serve_live.js", "/live/%2e%2e/live.js", "/live/deeper/name.js", "/live/.js",
    "/live/kicker_found.ts", "/live/kicker_found.js\n", "/src/live.js", "/runs/name.js"])
def test_nothing_else_is_served_as_a_module(address):
    assert serve_live.Files().get(address) is None
