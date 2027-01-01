"""One step of the whole move with a given detector: pipeline/whole_move/step.py, with swap.py before it.

    KICK3D_WHOLE_MOVE=FOLDER python -B step_with_model.py current|new STEP
"""
import importlib
import os
import sys
from pathlib import Path

import swap

if __name__ == "__main__":
    tag, name = sys.argv[1:3]
    sys.argv = [name + ".py"]
    swap.use_model(tag, Path(os.environ["KICK3D_WHOLE_MOVE"]) / "requests.jsonl")
    sys.path[:0] = [str(swap.ROOT / "pipeline/whole_move"), str(swap.ROOT / "pipeline/passer")]
    importlib.import_module(name).main()
