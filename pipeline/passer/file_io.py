"""Reading and writing the files in out/ and the scene files."""
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def read_pickle(path: Path) -> Any:
    """What was stored in a pickle file. Any: each file holds something else."""
    with open(path, "rb") as file:
        return pickle.load(file)


def write_pickle(path: Path, value: object) -> None:
    """Stores a value in a pickle file."""
    with open(path, "wb") as file:
        pickle.dump(value, file)


def read_json(path: Path) -> Any:
    """What was stored in a JSON file. Any: each file holds something else."""
    return json.loads(path.read_text())


def write_json(path: Path, value: object, indent: int | None = None) -> None:
    """Stores a value in a JSON file; `indent` as in json.dumps."""
    path.write_text(json.dumps(value, indent=indent))


def rounded(values: NDArray[np.float64] | list[float], places: int) -> list[Any]:
    """Numbers as a plain list (nested like the array), rounded for writing to a JSON file.

    Any: the list holds numbers, or lists of numbers if the array had more than one axis.
    """
    return np.round(values, places).tolist()
