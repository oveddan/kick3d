"""tools/setup/: what it downloads is checked, and the check says what is missing. Nothing here leaves this machine."""
import ast
import hashlib
import importlib.util
import json
import socket
import subprocess
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools/setup"


def load_tool(name: str) -> ModuleType:
    """By its file: other folders of this project have a check.py too."""
    found = importlib.util.spec_from_file_location("kick3d_" + name, TOOLS / (name + ".py"))
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


check = load_tool("check")
parts, setup_tool, demo_setup = check.parts, check.setup, check.demo_setup

CONTENT = b"made-up weights " * 1000
REFUSED_START = 300  # the server below cannot go on from here


class FileServer(BaseHTTPRequestHandler):
    """Sends CONTENT, or the rest of it if a Range is asked for. Notes each Range."""
    def __init__(self, ranges: list, *arguments: object) -> None:
        self.ranges = ranges
        super().__init__(*arguments)

    def do_GET(self) -> None:
        asked = self.headers.get("Range")
        self.ranges.append(asked)
        if asked == "bytes=%d-" % REFUSED_START:
            self.send_error(416)
            return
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


@pytest.mark.parametrize("left_over", [CONTENT + b"too much", b"x" * 100, CONTENT[:REFUSED_START], b"x" * len(CONTENT)],
                         ids=["larger than the file", "other contents", "the server refuses to go on", "as long, other contents"])
def test_a_left_over_that_cannot_be_used_is_fetched_from_the_start(project, server, real_connections, left_over):
    download = made_up_download(server[0])
    download.file.parent.mkdir()
    download.unfinished.write_bytes(left_over)
    setup_tool.fetch(download)
    assert server[1][-1] is None and download.file.read_bytes() == CONTENT and not download.unfinished.exists()


def test_what_is_there_already_needs_no_room_again(project, monkeypatch):
    download = made_up_download("http://127.0.0.1:9/nobody-answers-here")
    monkeypatch.setattr(parts, "WEIGHTS", (parts.Weights("made-up", "a test", "none", (download,)),))
    monkeypatch.setattr(setup_tool.shutil, "disk_usage", lambda _: SimpleNamespace(free=setup_tool.SPARE_ROOM + 100))
    fetched = []
    monkeypatch.setattr(setup_tool, "fetch", fetched.append)
    with pytest.raises(setup_tool.Problem, match="only 2.0 GB free"):
        setup_tool.fetch_weights()
    download.file.parent.mkdir()
    download.unfinished.write_bytes(CONTENT[:-100])
    setup_tool.fetch_weights()
    assert fetched == [download]


def test_a_second_setup_is_refused(project):
    (project / "tools/setup").mkdir(parents=True)
    with setup_tool.only_one_setup():
        with pytest.raises(setup_tool.Problem, match="another setup is running"):
            with setup_tool.only_one_setup():
                pass
    with setup_tool.only_one_setup():
        pass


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
    fetched = []
    monkeypatch.setattr(setup_tool, "fetch", fetched.append)
    setup_tool.fetch_weights(with_checksums=True)
    assert fetched == []
    download.file.write_bytes(CONTENT[::-1])
    setup_tool.fetch_weights()
    assert fetched == []  # the size is right
    setup_tool.fetch_weights(with_checksums=True)
    assert fetched == [download]


def test_the_check_notices_a_missing_and_a_changed_file(project):
    download = made_up_download("http://127.0.0.1:9/nobody-answers-here")
    weights = parts.Weights("made-up", "a test", "none", (download,))
    assert not check.check_weights(weights, with_checksums=False).ok
    download.file.parent.mkdir()
    download.file.write_bytes(CONTENT[::-1])
    assert check.check_weights(weights, with_checksums=False).ok  # the size is right
    told = check.check_weights(weights, with_checksums=True)
    assert not told.ok and told.fix.endswith("setup.py --only-weights --checksums")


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


# ---- the check
def helper_status(used: int = 10, limit: int = 3000, hours_left: float = 7, has_key: bool = True) -> dict:
    return {"keyhelper": 1, "seconds_left": hours_left * 3600,
            "services": {"roboflow": {"available": has_key, "calls": used, "limit": limit}}}


@pytest.mark.parametrize("status, why_not", [
    (helper_status(), None), (helper_status(used=3000), "too few calls"), (helper_status(used=10_500, limit=30_000), "too few calls"),
    (helper_status(hours_left=1.9), "not more than 2 hours"), (helper_status(has_key=False), "no Roboflow key"), ({"hello": 1}, "no key helper answers")])
def test_a_key_helper_that_will_not_last_is_not_ready(monkeypatch, status, why_not):
    monkeypatch.setenv(parts.HELPER_VARIABLE, parts.HELPER_DEFAULT)
    monkeypatch.delenv(parts.MOST_CALLS_VARIABLE, raising=False)
    monkeypatch.setattr(demo_setup, "fetch_json", lambda *_: status)
    told = check.check_key_helper()
    assert told.ok == (why_not is None)
    if why_not:
        assert why_not in told.detail and "start it" in told.fix


def test_another_program_on_the_port_is_no_service(monkeypatch, real_connections):
    """It answers, but not in http."""
    with socket.create_server(("127.0.0.1", 0)) as listening:
        def answer_twice() -> None:
            for _ in range(2):
                asker, _ = listening.accept()
                with asker:
                    asker.recv(1000)
                    asker.sendall(b"SSH-2.0-something-else\r\n\r\n")

        threading.Thread(target=answer_twice, daemon=True).start()
        for variable in (parts.HELPER_VARIABLE, parts.POSE_VARIABLE):
            monkeypatch.setenv(variable, "http://127.0.0.1:%d" % listening.getsockname()[1])
        assert not check.check_key_helper().ok
        assert not check.check_pose_service().ok


@pytest.mark.parametrize("module, why_not", [("", None), ("raise RuntimeError('broken')", "RuntimeError: broken"),
                                             ("import os; os._exit(3)", "ended with 3"),
                                             ("import atexit, os; atexit.register(os._exit, 4)", "ended with 4")])
def test_an_environment_with_a_package_that_does_not_import_is_not_ready(tmp_path, monkeypatch, module, why_not):
    (tmp_path / "made_up_package.py").write_text(module)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(parts, "ENVIRONMENT_PYTHON", sys.executable)
    monkeypatch.setattr(parts, "MODULES", ("json", "made_up_package"))
    told = check.check_environment()
    assert told.ok == (why_not is None) and (why_not or "has Python") in told.detail


def test_the_page_is_needed_only_if_asked_for(monkeypatch, capsys):
    monkeypatch.setattr(demo_setup, "stale_page_scripts", lambda: "not built yet")
    only_page = [word for kind in check.KINDS if kind != "page" for word in ("--skip", kind)]
    for more, status in (([], 0), (["--page"], 1)):
        monkeypatch.setattr(sys, "argv", ["check.py", "--json", *only_page, *more])
        assert check.main() == status
        assert json.loads(capsys.readouterr().out)["ready"] == (status == 0)


# ---- the Python they run with
USED_BEFORE_THE_ENVIRONMENT = ["tools/setup/setup.py", "tools/setup/check.py", "tools/setup/parts.py", "tools/demo/demo_setup.py",
                               "tools/keyhelper/client.py", "tools/keyhelper/keyhelper.py"]


@pytest.mark.parametrize("name", USED_BEFORE_THE_ENVIRONMENT)
def test_python_3_9_can_read_it(name):
    ast.parse((TOOLS.parents[1] / name).read_text(), feature_version=(3, 9))


@pytest.mark.parametrize("name", ["setup.py", "check.py"])
def test_an_older_python_is_told_so_in_one_line(name):
    as_if_older = "import runpy, sys; sys.version_info = (3, 8, 1); runpy.run_path(sys.argv[1], run_name='__main__')"
    told = subprocess.run([sys.executable, "-c", as_if_older, str(TOOLS / name)], capture_output=True, text=True)
    assert told.returncode == 1 and told.stderr.startswith("Python 3.9 or later is needed, this is 3.8.") and told.stderr.count("\n") == 1
