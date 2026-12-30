"""The Python block of the definitions local/body-solver.json and hosted/kick3d-body-solver.json.

build.py puts this file into both, after `FILES`: {name: text} of the files of body_solver/ and of
those of live/ that they use. The maths is theirs. Numbers in and out, nothing kept.
"""
import builtins
import json
import sys
from types import ModuleType
from typing import Any

FILES: dict[str, str]  # filled in by build.py

# A motion, a view in numbers, a body: nested JSON of mixed values.
Answer = dict[str, Any]


def run_body_solver(self, motion: Answer, views: list[Answer],
                    at_contact: list[Any] | None) -> Answer:
    """The motion with one body of fixed limb lengths fitted to it, or None without a motion.

    views: as `view-to-numbers` gives them. at_contact: the 17 joints of the 3D body at contact.
    """
    fit = _module_from_files("fit", {})
    event = fit.event_of_solver(motion, views, at_contact)
    # to JSON and back: Roboflow's sandbox does not take shot numbers as keys unless they are text
    return {"event": json.loads(json.dumps(event))}


def _module_from_files(name: str, loaded: dict[str, ModuleType]) -> ModuleType:
    """Runs one of FILES. What it imports comes from FILES too, if it is there.

    loaded: the modules so far, by name. In `sys.modules`, where dataclasses look for theirs, they
    have longer names: on a laptop other modules are called the same.
    """
    if name in loaded:
        return loaded[name]

    def import_module(wanted: str, *details: Any) -> ModuleType:
        """In place of Python's own `__import__`."""
        if wanted in FILES:
            return _module_from_files(wanted, loaded)
        return builtins.__import__(wanted, *details)

    module = loaded[name] = ModuleType("body_solver_block." + name)
    sys.modules[module.__name__] = module
    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": import_module}
    exec(compile(FILES[name], name + ".py", "exec"), module.__dict__)  # noqa: S102  (our own files)
    return module
