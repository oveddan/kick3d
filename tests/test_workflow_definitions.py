"""The Workflow definitions are valid, and in step with the code they are built from. Nothing is run
and nobody is asked."""
import ast
import base64
import json
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from tests.workflow_engine import (ROOT, WORKFLOWS_RUN, Definition, engine, load_definition,
                                   load_module, refused_calls, run_all_rows, runner)

KEY_HELPER_ADDRESS = ("127.0.0.1", 8796)        # where the key helper listens when it runs


def definition_files() -> list[str]:
    """Every definition of the chain, from the project's folder."""
    own = {str(path.relative_to(ROOT)) for folder in ("hosted", "local")
           for path in (WORKFLOWS_RUN / folder).glob("*.json")}
    called = {"pipeline/" + file for _, file in runner.STEPS.values()}
    return sorted(own | called)


FILES = definition_files()
# not called by the runner: two of ours are built from them
MADE_FROM = {"pipeline/workflows_hosted/motion/kick3d-motion.json",
             "pipeline/workflows_hosted/motion/kick3d-ball-pictures.json"}
# Definitions known to be behind their builder by one line that changes no answer: marked as
# expected failures. None today
BEHIND: set[str] = set()
LINE_BEHIND = "CHECK_EVERY = 0.25\\n\\n\\n"     # as it stands in the JSON
EXPECTED_FAILURE = pytest.mark.xfail(strict=True,
                                     reason="built before the last change of pipeline/live/sequence.py")


# ---- the engine reads them
@pytest.mark.parametrize("file", FILES)
def test_the_engine_accepts_the_definition(file: str) -> None:
    """Compiled as for a request: every block known, every selector leads somewhere, kinds fit, the
    Python blocks load."""
    engine.start(json.loads((ROOT / file).read_text()))


def break_a_wire(definition: Definition) -> None:
    """A step asks for an input that is not there."""
    definition["steps"][0]["fps"] = "$inputs.fpss"


def break_the_code(definition: Definition) -> None:
    """The Python of a block does not parse."""
    code = definition["dynamic_blocks_definitions"][0]["code"]
    code["run_function_code"] += "\ndef broken(:\n"


def break_a_block_name(definition: Definition) -> None:
    """A step is of a type that nobody defines."""
    definition["steps"][0]["type"] = "NoSuchBlock"


@pytest.mark.parametrize("spoil", [break_a_wire, break_the_code, break_a_block_name])
def test_the_engine_refuses_a_broken_definition(spoil: Callable[[Definition], None]) -> None:
    """Shows that the test above can fail."""
    definition = load_definition("kick3d-join-cuts")
    spoil(definition)
    with pytest.raises(Exception):
        engine.start(definition)


# ---- they are what their build scripts write
@pytest.fixture(scope="module")
def rebuilt() -> dict[str, str]:
    """{file: its text, built again now}. Nothing is written."""
    # the other build scripts import the first one under the name `build`
    base = load_module(ROOT / "pipeline/workflows_hosted/build.py", "build")
    motion = load_module(ROOT / "pipeline/workflows_hosted/motion/build.py", "build_motion")
    exact = load_module(ROOT / "pipeline/workflows_hosted/contact_exact/build.py", "build_exact")
    ours = load_module(WORKFLOWS_RUN / "build.py", "build_run")
    local_steps = load_module(ROOT / "pipeline/workflows_local/local_steps.py", "local_steps")
    ball_track = load_module(WORKFLOWS_RUN / "build_track.py", "build_track")
    base.check_live()

    built = {}
    built.update({"pipeline/workflows_run/local/%s.json" % name: made for name, made in ours.local()})
    built.update({"pipeline/workflows_run/hosted/%s.json" % name: made for name, made in ours.hosted()})
    built.update({"pipeline/workflows_hosted/%s.json" % name: make() for name, make in base.ALL.items()})
    built.update({"pipeline/workflows_hosted/motion/%s.json" % name: make()
                  for name, make in motion.ALL.items()})
    built["pipeline/workflows_run/hosted/kick3d-ball-track.json"] = ball_track.track()
    built["pipeline/workflows_local/video-to-shots.json"] = local_steps.VIDEO_TO_SHOTS
    texts = {file: json.dumps(made, indent=1) + "\n" for file, made in built.items()}
    # this one's script writes no line break at the end
    exact_file = "pipeline/workflows_hosted/contact_exact/kick3d-contact-exact.json"
    texts[exact_file] = json.dumps(exact.exact(), indent=1)
    return texts


def with_expected_failures(files: list[str]) -> list[object]:
    """The files as test parameters, those of BEHIND marked."""
    return [pytest.param(file, marks=EXPECTED_FAILURE) if file in BEHIND else file
            for file in files]


@pytest.mark.parametrize("file", with_expected_failures(sorted({*FILES, *MADE_FROM})))
def test_building_again_gives_the_same_bytes(file: str, rebuilt: dict[str, str]) -> None:
    """Fails when a block, pipeline/live/ or a build script was changed and the definitions were not built
    again, or when a definition was changed by hand."""
    advice = "build again: pipeline/workflows_run/build.py (or the build.py beside the definition)"
    assert rebuilt[file].encode() == (ROOT / file).read_bytes(), advice


@pytest.mark.parametrize("file", sorted(BEHIND))
def test_only_the_known_line_is_behind(file: str, rebuilt: dict[str, str]) -> None:
    """A definition listed in BEHIND differs from its builder in that one line and no other."""
    assert rebuilt[file].replace(LINE_BEHIND, "") == (ROOT / file).read_text()


def test_every_block_function_is_in_a_definition(rebuilt: dict[str, str]) -> None:
    """No `run_...` function of the block files is left that nothing uses."""
    ours = [json.loads(text) for file, text in rebuilt.items() if file.startswith("pipeline/workflows_run/")]
    used = {block["code"]["run_function_name"] for definition in ours
            for block in definition["dynamic_blocks_definitions"]}
    for name in ("blocks_hosted.py", "blocks_local.py"):
        assert block_functions(WORKFLOWS_RUN / name) <= used, name


def block_functions(path: Path) -> set[str]:
    """The names of the functions of a file that start with `run_`."""
    statements = ast.parse(path.read_text()).body
    return {statement.name for statement in statements
            if isinstance(statement, ast.FunctionDef) and statement.name.startswith("run_")}


# ---- run.py calls them rightly
def test_the_runner_gives_each_definition_its_inputs() -> None:
    """Every call in run.py that names its inputs in place names inputs the definition has, and all
    that it cannot do without."""
    checked = set()
    for name, given in inputs_named_in_calls(WORKFLOWS_RUN / "run.py"):
        inputs = load_definition(name)["inputs"]
        needed = {wanted["name"] for wanted in inputs if "default_value" not in wanted}
        assert given <= {wanted["name"] for wanted in inputs}, name
        assert needed <= given, name
        checked.add(name)
    # the inputs of the first are put together from a variable; of the others the name is one
    assert set(runner.STEPS) - checked == {"kick3d-ball", "body-solver", "kick3d-body-solver"}


def test_the_body_solver_is_the_same_here_and_at_roboflow() -> None:
    """Two names, one definition, and the runner's inputs for it."""
    here, hosted = load_definition("body-solver"), load_definition("kick3d-body-solver")
    assert here == hosted
    assert [wanted["name"] for wanted in here["inputs"]] == ["motion", "views", "at_contact"]


def test_the_body_solver_runs_without_its_files() -> None:
    """In a program of its own, where nothing has loaded body_solver/ yet, as in a run: all its
    modules load from the definition alone."""
    program = """
import json, sys
sys.path[:0] = ["pipeline/workflows_local"]
import engine
definition = json.load(open("pipeline/workflows_run/local/body-solver.json"))
code = definition["dynamic_blocks_definitions"][0]["code"]
space = {}
exec(code["run_function_code"], space)
fit = space["_module_from_files"]("fit", {})
assert fit.solve.__module__ == "body_solver_block.solver"
rows, _, _ = engine.run(definition, dict(motion=dict(verdict="refused"), views=[], at_contact=None))
assert rows[0]["event"] is None
assert not {"body", "evidence", "solver", "own_checks", "fit", "sequence"} & set(sys.modules)
"""
    ended = subprocess.run([sys.executable, "-B", "-c", program], cwd=ROOT, capture_output=True,
                           text=True, check=False)
    assert ended.returncode == 0, ended.stderr[-2000:]


def inputs_named_in_calls(path: Path) -> list[tuple[str, set[str]]]:
    """For each call that has the name of a definition and a `dict(...)` among its arguments: that
    name, and the names in the dict."""
    calls = [node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.Call)]
    found = []
    for call in calls:
        constants = [argument.value for argument in call.args if isinstance(argument, ast.Constant)]
        name = next((value for value in constants if value in runner.STEPS), None)
        given = next((argument for argument in call.args if is_dict_of_names(argument)), None)
        if name and given:
            found.append((name, {keyword.arg for keyword in given.keywords}))
    return found


def is_dict_of_names(argument: ast.expr) -> bool:
    """Whether this is `dict(name=..., ...)` and nothing else."""
    if not isinstance(argument, ast.Call) or argument.args:
        return False
    return getattr(argument.func, "id", "") == "dict"


# ---- the tests themselves cannot ask anybody
def test_a_model_step_fails_instead_of_sending() -> None:
    """The engine is cut off, from the services on this laptop too: a model step in a test fails."""
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(KEY_HELPER_ADDRESS, 1)
    _, png = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))
    black_picture = dict(type="base64", value=base64.b64encode(png.tobytes()).decode())
    refused_before = len(refused_calls)
    with pytest.raises(Exception, match="Could not connect to Roboflow"):
        run_all_rows(load_definition("kick3d-contact"), sheet=[black_picture], frames=[[1]])
    assert len(refused_calls) > refused_before
