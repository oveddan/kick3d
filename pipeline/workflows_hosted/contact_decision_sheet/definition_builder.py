"""Loads pipeline/workflows_hosted/build.py, whose functions make the parts of a Workflow definition.

By its path, because other folders have a build.py too.
"""
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

BUILD_SCRIPT = Path(__file__).resolve().parent.parent / "build.py"

# Decoded JSON whose shape the hosted service decides: a definition, a step, inputs, an answer.
JsonObject = dict[str, Any]


def load_hosted_build() -> ModuleType:
    """pipeline/workflows_hosted/build.py as a new module; it is not entered in sys.modules."""
    found = importlib.util.spec_from_file_location("hosted_build", BUILD_SCRIPT)
    hosted_build = importlib.util.module_from_spec(found)
    found.loader.exec_module(hosted_build)
    return hosted_build
