"""What the Workflow tests share: the local engine with every way out closed, a way to run one block
of a definition by itself, and the comparison with a stored answer."""
import importlib.util
import json
import socket
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import pytest

pytest.importorskip("inference", reason="the Workflow engine is only in pipeline/workflow/.venv")
ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_RUN = ROOT / "pipeline/workflows_run"
FIXTURES = ROOT / "tests/workflow_fixtures"
# De Bruyne, the shortest of the seven clips. Videos are not in git
DE_BRUYNE_VIDEO = ROOT / "video/RNVDMLhgVbk/source.f137.mp4"
SAME_NUMBER = 1e-6              # by how much two numbers with decimals may differ

# engine.py is in workflows_local, kit.py and run.py in workflows_run
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "pipeline/workflows_local"), str(WORKFLOWS_RUN)]
import engine  # noqa: E402
import kit  # noqa: E402
import run as runner  # noqa: E402

Json = Any                      # a value read from JSON: definitions and answers have many shapes
Definition = dict[str, Json]    # a Workflow definition, or a part of one
Predictions = dict[str, Json]   # a model's answer, as Roboflow's service writes it


# ---- nothing leaves: not to Roboflow, not to the key helper, not to the services on this laptop
# (engine.py itself still lets the last two through)
refused_calls: list[int] = []           # gets one entry for each attempt


def refuse(*_: object, **__: object) -> NoReturn:
    """In place of anything that would ask another machine or service."""
    refused_calls.append(1)
    raise ConnectionRefusedError("the tests ask nobody")


def connect_to_files_only(self: socket.socket, address: object) -> None:
    """In place of socket.connect. An address that is a file lets the processes of this machine
    talk to their own workers; an address with a host and a port is refused."""
    if isinstance(address, tuple):
        refuse()
    return original_connect(self, address)


original_connect = engine._connect
socket.socket.connect = connect_to_files_only
engine.requests.Session.send = engine.client.request = refuse


# ---- loading
def load_module(path: Path, name: str) -> ModuleType:
    """A build script under a name of its own, since three of them are called build.py."""
    found = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(found)
    sys.modules[name] = module
    found.loader.exec_module(module)
    return module


def load_definition(name: str) -> Definition:
    """A definition of the chain, by the name that run.py has for it."""
    _, file = runner.STEPS[name]
    return json.loads((runner.ROOT / file).read_text())


def load_fixture(name: str) -> dict[str, Json]:
    """The content of a file of tests/workflow_fixtures."""
    return json.loads((FIXTURES / (name + ".json")).read_text())


# ---- running
def run_all_rows(definition: Definition, **inputs: Json) -> list[dict[str, Json]]:
    """The outputs of a definition, one row for each picture given."""
    rows, _, _ = engine.run(definition, inputs)
    return engine.plain(rows)


def run_one_row(definition: Definition, **inputs: Json) -> dict[str, Json]:
    """The outputs of a definition that answers with a single row."""
    [row] = run_all_rows(definition, **inputs)
    return row


def run_step(name: str, **inputs: Json) -> dict[str, Json]:
    """The outputs of a whole definition of the chain, by name, run here."""
    return run_one_row(load_definition(name), **inputs)


# ---- one block of a definition by itself
def block_alone(name: str, step_name: str, batches: dict[str, str] | None = None,
                model_inputs: tuple[str, ...] = ()) -> Definition:
    """One custom block of a definition as a Workflow of its own: the same code and manifest, its
    inputs given instead of coming from the steps before it.

    batches: {input: kind} for the inputs that hold one value a picture.
    model_inputs: the inputs that are a model's answers about the crop of a picture, one level
    deeper. They are given as one more input, `models`: for each picture {input: Predictions}.
    """
    definition = load_definition(name)
    step = next(step for step in definition["steps"] if step["name"] == step_name)
    block = next(block for block in definition["dynamic_blocks_definitions"]
                 if block["manifest"]["block_type"] == step["type"])
    given = [key for key in step if key not in ("type", "name", *model_inputs)]
    alone = dict(step, **{key: "$inputs." + key for key in given})
    kinds = dict(batches or {})
    blocks, steps = [block], [alone]
    if model_inputs:
        alone.update({key: "$steps.the_models." + key for key in model_inputs})
        blocks.append(models_block(model_inputs))
        steps.insert(0, dict(type="TheModels", name="the_models", models="$inputs.models"))
        given.append("models")
        kinds["models"] = "dictionary"
    return {"version": "1.0", "dynamic_blocks_definitions": blocks, "steps": steps,
            "inputs": [workflow_input(key, kinds.get(key)) for key in given],
            "outputs": [workflow_output(step_name, key) for key in block["manifest"]["outputs"]]}


def workflow_input(name: str, kind: str | None) -> Definition:
    """An input of a definition. kind: of an input with one value a picture; None: one value."""
    if kind is None:
        return {"type": "WorkflowParameter", "name": name}
    return {"type": "WorkflowBatchInput", "name": name, "kind": [kind], "dimensionality": 1}


def workflow_output(step_name: str, name: str) -> Definition:
    """An output of a definition that hands on the output of a step with the same name."""
    return {"type": "JsonField", "name": name, "selector": "$steps.%s.%s" % (step_name, name)}


MODELS_CODE = """def run(self, models):
    def read(name):
        if models[name] is None:
            return None
        return deserialize_detections_kind(name, models[name])
    return [{name: read(name) for name in %r}]
"""
MODELS_IMPORT = ("from roboflow_workflows.core_steps.common.deserializers "
                 "import deserialize_detections_kind")


def models_block(names: tuple[str, ...]) -> Definition:
    """A block that stands where the model steps stand: it gives the answers it was given, one level
    deeper, all from the same crop. names: of the answers."""
    given = {"type": "DynamicInputDefinition", "selector_types": ["input_parameter"]}
    return {
        "type": "DynamicBlockDefinition",
        "code": {"type": "PythonCode", "run_function_code": MODELS_CODE % (tuple(names),),
                 "run_function_name": "run", "imports": [MODELS_IMPORT]},
        "manifest": {
            "type": "ManifestDescription", "block_type": "TheModels",
            "output_dimensionality_offset": 1,
            "inputs": {"models": given},
            "outputs": {name: {"type": "DynamicOutputDefinition", "kind": []} for name in names}}}


# ---- comparing with a stored answer
def assert_same(got: Json, want: Json) -> None:
    """Fail with the first few places where an answer is not the one wanted."""
    found = differences(got, want)
    assert not found, "%d differences, the first: %s" % (len(found), found[:5])


def differences(got: Json, want: Json, at: str = "") -> list[str]:
    """Every place where two answers differ: text and whole numbers exactly, numbers with decimals
    by more than SAME_NUMBER. at: where in the whole answer these two are."""
    if isinstance(got, dict) and isinstance(want, dict):
        return differences_of_dictionaries(got, want, at)
    if isinstance(got, list) and isinstance(want, list):
        return differences_of_lists(got, want, at)
    if are_numbers_with_decimals(got, want):
        equal = abs(got - want) <= SAME_NUMBER
    else:
        equal = type(got) is type(want) and got == want
    return [] if equal else ["%s: %r, not %r" % (at, got, want)]


def differences_of_dictionaries(got: dict[str, Json], want: dict[str, Json], at: str) -> list[str]:
    """Keys that only one of them has, and what differs under the others."""
    found = []
    for key in sorted(set(got) | set(want)):
        place = "%s/%s" % (at, key)
        if key in got and key in want:
            found += differences(got[key], want[key], place)
        else:
            found.append("%s only in the %s" % (place, "answer" if key in got else "fixture"))
    return found


def differences_of_lists(got: list[Json], want: list[Json], at: str) -> list[str]:
    """Another length, or what differs item by item."""
    if len(got) != len(want):
        return ["%s: %d long, not %d" % (at, len(got), len(want))]
    found = []
    for index, (one, other) in enumerate(zip(got, want)):
        found += differences(one, other, "%s/%d" % (at, index))
    return found


def are_numbers_with_decimals(got: Json, want: Json) -> bool:
    """Whether both are numbers and at least one has decimals. True and False are not numbers."""
    are_numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool)
                      for value in (got, want))
    return are_numbers and (isinstance(got, float) or isinstance(want, float))
