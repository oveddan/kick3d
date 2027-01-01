"""The steps of the chain, read from `STEPS` in pipeline/workflows_run/run.py and from the definition of each."""
import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
PIPELINE = PROJECT / "pipeline"
CHAIN = PIPELINE / "workflows_run/run.py"
# what a definition that runs on this machine needs beside the engine: {text in its blocks: the program}
LOCAL_PROGRAMS = {
    "kit.look_at_person": "ViTPose, which the run starts itself",
    "ViTPose": "the ViTPose service (KICK3D_VITPOSE, port 8782)",
    "kit.markings": "the PnLCalib networks (weights in pipeline/autocam/downloads)",
}


@cache
def load_chain() -> ModuleType:
    """pipeline/workflows_run/run.py as a module. Starts nothing."""
    name = "workflow_chain"  # there are several files called run.py
    found = importlib.util.spec_from_file_location(name, CHAIN)
    module = importlib.util.module_from_spec(found)
    sys.modules[name] = module
    found.loader.exec_module(module)
    return module


def programs_needed(definition: dict[str, Any]) -> list[str]:
    """What must be on this machine for a local definition."""
    text = json.dumps(definition)
    found = [program for mark, program in LOCAL_PROGRAMS.items() if mark in text]
    if LOCAL_PROGRAMS["kit.look_at_person"] in found:  # then it does not ask the service
        return [program for program in found if program != LOCAL_PROGRAMS["ViTPose"]]
    return found


def models_asked(value: Any) -> set[str]:
    """Every model that a definition names."""
    if isinstance(value, dict):
        named = {model for key in ("model_id", "model_version") if isinstance(model := value.get(key), str)
                 and not model.startswith("$")}
        if "sam3" in str(value.get("type")):
            named.add("SAM 3")
        return named.union(*map(models_asked, value.values()))
    if isinstance(value, list):
        return set().union(*map(models_asked, value))
    return set()


def list_steps() -> list[dict[str, Any]]:
    """Every step in order: {name, where, definition, what, needs, gives, models, programs}."""
    chain, steps = load_chain(), []
    for name, (where, file) in chain.STEPS.items():
        definition = json.loads((PIPELINE / file).read_text())
        blocks = definition.get("dynamic_blocks_definitions") or []
        steps.append({
            "name": name, "where": where, "definition": "pipeline/" + file,
            "what": [block["manifest"]["description"] for block in blocks if block["manifest"].get("description")],
            "needs": [given["name"] for given in definition["inputs"]],
            "gives": [output["name"] for output in definition["outputs"]],
            "models": sorted(models_asked(definition["steps"])),
            "programs": programs_needed(definition) if where == chain.LOCAL else [],
        })
    return steps


def as_text(steps: list[dict[str, Any]]) -> str:
    """The steps, a few lines each."""
    lines = []
    for number, step in enumerate(steps, 1):
        lines += ["%2d. %s (%s)" % (number, step["name"], step["where"]),
                  "    what:       " + " ".join(step["what"]),
                  "    needs:      " + ", ".join(step["needs"]),
                  "    gives:      " + ", ".join(step["gives"]),
                  "    definition: " + step["definition"]]
        if step["models"]:
            lines.append("    models:     " + ", ".join(step["models"]))
        if step["programs"]:
            lines.append("    on this machine: " + ", ".join(step["programs"]))
    return "\n".join(lines + [
        "", "No run asks all of them: some stand in for others, by the switches in pipeline/workflows_run/README.md.",
        "The whole move (kick3d.py whole-move) comes after these: pipeline/whole_move/README.md."])
