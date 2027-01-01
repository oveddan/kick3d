"""Who may ask the pose service, and what happens when the asker is gone. No model is loaded and no port is opened."""
import json
import os
import socket
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

LIVE = Path(__file__).resolve().parents[1] / "pipeline/live"


@pytest.fixture(scope="module")
def service() -> ModuleType:
    pytest.importorskip("torch")
    with mock.patch.dict(os.environ), mock.patch.object(sys, "path", [str(LIVE), *sys.path]):  # it sets variables for its own process
        import vitpose_server
    return vitpose_server


def ask(service: ModuleType, method: str = "POST", body: str = '{"items": []}', allowed: tuple = (), **headers: str) -> int:
    """The status of the answer to one request, over a pair of connected sockets."""
    sent = {"Host": "127.0.0.1:8782", "Content-Type": "application/json", "Content-Length": str(len(body))}
    sent.update({name.replace("_", "-"): value for name, value in headers.items()})
    lines = ["%s / HTTP/1.0" % method, *("%s: %s" % pair for pair in sent.items()), "", body]

    class Handler(service.Handler):
        pose = SimpleNamespace(load_seconds=1.0, toe_head=None, no_toes="made up")
        allowed_hosts = service.THIS_MACHINE | set(allowed)

    asker, answerer = socket.socketpair()
    with asker, answerer:
        asker.sendall("\r\n".join(lines).encode())
        Handler(answerer, ("127.0.0.1", 1), None)
        answerer.close()
        status, _, rest = asker.makefile("rb").read().partition(b"\r\n")
        json.loads(rest.partition(b"\r\n\r\n")[2])
    return int(status.split()[1])


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_the_projects_own_programs_are_answered(service, method):
    assert ask(service, method) == 200
    assert ask(service, method, Host="localhost:9999") == 200
    assert ask(service, method, Host="pose:8782", allowed=("pose",)) == 200


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_a_web_page_is_refused(service, method):
    assert ask(service, method, Origin="https://example.com") == 403
    assert ask(service, method, Origin="null") == 403
    assert ask(service, method, Host="example.com:8782") == 403
    assert ask(service, method, Host="pose:8782") == 403


@pytest.mark.parametrize("kind", ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data", ""])
def test_what_a_page_can_send_without_asking_first_is_refused(service, kind):
    assert ask(service, Content_Type=kind) == 403


@pytest.mark.parametrize("step", ["send_response", "end_headers"])
def test_an_asker_that_is_gone_is_no_error(service, monkeypatch, step):
    handler = service.Handler.__new__(service.Handler)
    for name in ("send_response", "send_header", "end_headers"):
        monkeypatch.setattr(handler, name, mock.Mock(side_effect=BrokenPipeError if name == step else None), raising=False)
    handler.wfile = mock.Mock()
    handler.answer(200, {})
