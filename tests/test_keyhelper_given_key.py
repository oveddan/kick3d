"""The key helper with a key from an environment variable instead of 1Password. All keys here are made up; 1Password is never asked."""
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROGRAM = Path(__file__).resolve().parents[1] / "tools/keyhelper/keyhelper.py"
MADE_UP_KEY = "made-up-key-for-this-test"

# Runs the helper with a 1Password program that does not exist and its log in a folder of the test
START = """
import importlib.util, pathlib, sys
found = importlib.util.spec_from_file_location("keyhelper", sys.argv[1])
keyhelper = importlib.util.module_from_spec(found)
found.loader.exec_module(keyhelper)
keyhelper.OP = "/there/is/no/op"
keyhelper.LOG_DIR = pathlib.Path(sys.argv[2])
sys.exit(keyhelper.main(["--port", "0", "--only", "roboflow,fal"]))
"""
# Asks it from a process of its own: some tests of this folder close every connection of this one
ASK = """
import sys, urllib.request
request = urllib.request.Request(sys.argv[1], sys.argv[3].encode() or None, {"X-Keyhelper": "1", "Content-Type": "application/json"}, method=sys.argv[2])
print(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10).read().decode())
"""


@pytest.fixture
def keyhelper(monkeypatch):
    found = importlib.util.spec_from_file_location("keyhelper_under_test", PROGRAM)
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    monkeypatch.setattr(module, "_op", lambda *_: pytest.fail("1Password was asked"))
    return module


def test_a_given_key_is_taken_out_of_the_environment(keyhelper, monkeypatch):
    monkeypatch.setenv("KICK3D_ROBOFLOW_KEY", MADE_UP_KEY + "\n")
    monkeypatch.setenv("KICK3D_FAL_KEY", "")
    given = keyhelper.take_given_keys()
    assert given == {"roboflow": MADE_UP_KEY}
    assert "KICK3D_ROBOFLOW_KEY" not in os.environ


def test_a_given_key_is_held_without_asking_1password_and_is_scrubbed(keyhelper):
    assert keyhelper.read_keys(["roboflow"], {"roboflow": MADE_UP_KEY}) == {"roboflow": MADE_UP_KEY}
    assert keyhelper.scrub("the key is %s." % MADE_UP_KEY) == "the key is ***."


def test_a_text_that_cannot_be_a_key_is_refused(keyhelper, capsys):
    assert keyhelper.read_keys(["roboflow"], {"roboflow": "two words"}) == {}
    assert "two words" not in capsys.readouterr().out


def test_without_the_variable_1password_is_asked_as_before(keyhelper, monkeypatch):
    monkeypatch.setenv("KICK3D_OP_ROBOFLOW_ITEM", "an item")
    monkeypatch.setenv("KICK3D_OP_ROBOFLOW_ACCOUNT", "an account")
    answer = {"fields": [{"type": "CONCEALED", "value": MADE_UP_KEY}]}
    for variable in keyhelper.KEY_VARIABLES.values():
        monkeypatch.delenv(variable, raising=False)
    asked = []
    monkeypatch.setattr(keyhelper, "_op", lambda *arguments: asked.append(arguments) or json.dumps(answer))
    assert keyhelper.read_keys(["roboflow"], keyhelper.take_given_keys()) == {"roboflow": MADE_UP_KEY}
    assert len(asked) == 1


def test_a_key_comes_from_a_file_or_from_standard_input(keyhelper, monkeypatch, tmp_path):
    (tmp_path / "key").write_text(MADE_UP_KEY + "\n")
    assert keyhelper.key_from_file("roboflow=%s" % (tmp_path / "key")) == ("roboflow", MADE_UP_KEY)
    monkeypatch.setattr(sys, "stdin", io.StringIO(MADE_UP_KEY + "\nmore"))
    assert keyhelper.key_from_file("fal=-") == ("fal", MADE_UP_KEY)
    for wrong in ("roboflow", "nobody=/a", "roboflow=%s" % (tmp_path / "not there")):
        with pytest.raises(ValueError, match="--key-file"):
            keyhelper.key_from_file(wrong)


@pytest.mark.parametrize("answer", [0, -1])
@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_a_process_that_stays_open_to_others_says_so(keyhelper, monkeypatch, capsys, answer, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr("ctypes.CDLL", lambda _: SimpleNamespace(prctl=lambda *_: answer, ptrace=lambda *_: answer))
    monkeypatch.setattr("resource.setrlimit", lambda *_: None)
    keyhelper.harden()
    assert ("WARNING" in capsys.readouterr().out) == (answer != 0)


# ---- the demo's tools, which look at other programs of this project
def test_a_key_in_another_programs_environment_is_never_shown(keyhelper, monkeypatch):
    monkeypatch.syspath_prepend(str(PROGRAM.parents[1] / "demo"))
    import demo_setup
    listed = "python -B serve_live.py " + " ".join("%s=%s" % (variable, MADE_UP_KEY) for variable in keyhelper.KEY_VARIABLES.values()) + " KICK3D_POSE=ours"
    monkeypatch.setattr(demo_setup.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=listed))
    server = demo_setup.page_server(8799)
    told = "\n".join(demo_setup.switches_that_differ(server, 1))
    assert "KICK3D_ROBOFLOW_KEY" in told and "KICK3D_POSE is ours, not vitpose" in told
    assert MADE_UP_KEY not in told + str(demo_setup.switches_of(1))


def test_the_running_helper_holds_the_key_and_never_says_it(tmp_path):
    environment = {name: value for name, value in os.environ.items() if not name.startswith("KICK3D_")}
    helper = subprocess.Popen([sys.executable, "-I", "-B", "-c", START, str(PROGRAM), str(tmp_path)], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(environment, KICK3D_ROBOFLOW_KEY=MADE_UP_KEY))

    def ask(method: str, address: str, body: str = "") -> str:
        return subprocess.run([sys.executable, "-I", "-c", ASK, address, method, body], check=True, capture_output=True, text=True).stdout

    said = []
    try:
        for line in helper.stdout:
            said.append(line)
            if line.startswith("listening on "):
                address = line.split()[-1]
            if line.startswith("log: "):
                break
        status = ask("GET", address + "/status")
        if sys.platform.startswith("linux") and os.getuid() != 0:
            with pytest.raises(PermissionError):
                Path("/proc/%d/environ" % helper.pid).read_bytes()
        ask("POST", address + "/stop", "{}")
        said.append(helper.communicate(timeout=20)[0])
    finally:
        helper.kill()
    services = json.loads(status)["services"]
    assert services["roboflow"]["available"] and not services["fal"]["available"]
    logs = [file.read_text() for file in tmp_path.iterdir()]
    assert len(logs) == 1
    assert MADE_UP_KEY not in "".join([*said, status, *logs])
