"""tools/setup/: what it downloads is checked, and the check says what is missing. Nothing here leaves this machine."""
import hashlib
import importlib.util
import json
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools/setup"


def load_tool(name: str) -> ModuleType:
    """By its file: other folders of this project have a check.py too."""
    found = importlib.util.spec_from_file_location("kick3d_" + name, TOOLS / (name + ".py"))
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


check = load_tool("check")
parts, setup_tool = check.parts, check.setup

CONTENT = b"made-up weights " * 1000


class FileServer(BaseHTTPRequestHandler):
    """Sends CONTENT, or the rest of it if a Range is asked for. Notes each Range."""
    def __init__(self, ranges: list, *arguments: object) -> None:
        self.ranges = ranges
        super().__init__(*arguments)

    def do_GET(self) -> None:
        asked = self.headers.get("Range")
        self.ranges.append(asked)
        start = int(asked.removeprefix("bytes=").rstrip("-")) if asked else 0
        self.send_response(206 if asked else 200)
        self.send_header("Content-Length", str(len(CONTENT) - start))
        self.end_headers()
        self.wfile.write(CONTENT[start:])

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(parts, "PROJECT", tmp_path)
    return tmp_path


@pytest.fixture
def server():
    """-> (address, the Range of each request)"""
    ranges: list = []
    running = ThreadingHTTPServer(("127.0.0.1", 0), partial(FileServer, ranges))
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d/weights" % running.server_port, ranges
    running.shutdown()
    running.server_close()


def made_up_download(address: str, sha256: str = hashlib.sha256(CONTENT).hexdigest()) -> parts.Download:
    return parts.Download("weights/file", address, len(CONTENT), sha256)


@pytest.fixture
def real_connections(monkeypatch):
    """Some tests of this folder close every way out of the process; this server is on this machine."""
    workflow_engine = sys.modules.get("tests.workflow_engine") or sys.modules.get("workflow_engine")
    if workflow_engine:
        monkeypatch.setattr("socket.socket.connect", workflow_engine.original_connect)


def test_a_download_ends_in_its_place(project, server, real_connections):
    download = made_up_download(server[0])
    assert not download.is_there()
    setup_tool.fetch(download)
    assert download.is_there() and download.file.read_bytes() == CONTENT


def test_a_download_goes_on_where_it_stopped(project, server, real_connections):
    address, ranges = server
    download = made_up_download(address)
    download.file.parent.mkdir()
    download.file.with_name("file.part").write_bytes(CONTENT[:100])
    setup_tool.fetch(download)
    assert ranges == ["bytes=100-"] and download.file.read_bytes() == CONTENT


def test_a_file_with_a_wrong_checksum_is_not_kept(project, server, real_connections):
    download = made_up_download(server[0], sha256="0" * 64)
    with pytest.raises(setup_tool.Problem, match="wrong checksum"):
        setup_tool.fetch(download)
    assert list(download.file.parent.iterdir()) == []


def test_weights_that_are_there_are_not_downloaded(project, monkeypatch):
    download = made_up_download("http://127.0.0.1:9/nobody-answers-here")
    monkeypatch.setattr(parts, "WEIGHTS", (parts.Weights("made-up", "a test", "none", (download,)),))
    download.file.parent.mkdir()
    download.file.write_bytes(CONTENT)
    monkeypatch.setattr(setup_tool, "fetch", lambda _: pytest.fail("it was downloaded again"))
    setup_tool.fetch_weights()


def test_the_check_notices_a_missing_and_a_changed_file(project):
    download = made_up_download("http://127.0.0.1:9/nobody-answers-here")
    weights = parts.Weights("made-up", "a test", "none", (download,))
    assert not check.check_weights(weights, with_checksums=False).ok
    download.file.parent.mkdir()
    download.file.write_bytes(CONTENT[::-1])
    assert check.check_weights(weights, with_checksums=False).ok  # the size is right
    assert not check.check_weights(weights, with_checksums=True).ok


def test_the_json_names_what_is_missing(project, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check.py", "--json", "--skip", "service", "--skip", "page", "--skip", "program"])
    assert check.main() == 1
    told = json.loads(capsys.readouterr().out)
    assert told["ready"] is False
    assert told["missing"] == ["environment:workflow", "weights:pnlcalib", "weights:vitpose", "weights:vitpose-toes"]
    assert all(set(item) == {"name", "kind", "needed", "ok", "detail", "fix"} for item in told["items"])


@pytest.mark.parametrize("platform, has_nvidia, build", [("darwin", False, "gpu"), ("linux", True, "gpu"), ("linux", False, "cpu")])
def test_which_pytorch_is_installed(monkeypatch, platform, has_nvidia, build):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(setup_tool.shutil, "which", lambda _: "/usr/bin/nvidia-smi" if has_nvidia else None)
    assert setup_tool.torch_build("auto") == build
    assert setup_tool.torch_build("cpu") == "cpu"
