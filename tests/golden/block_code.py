"""The Python blocks of the Workflow definitions, run by themselves without the Workflow engine.

A block is found through the definition it belongs to (its block type, and the run function the
definition names), so a renamed run function needs no change here."""
import functools
import json
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import supervision
from numpy.typing import NDArray

import names

ColourImage = NDArray[np.uint8]     # shape (height, width, 3), blue-green-red
# A Workflow definition: decoded JSON.
Definition = dict[str, Any]

BUILD_MOTION = "pipeline/workflows_hosted/motion/build.py"
BUILD_CHAIN = "pipeline/workflows_run/build.py"
BUILD_TRACK = "pipeline/workflows_run/build_track.py"


class Picture:
    """What a block needs of the engine's WorkflowImageData."""

    def __init__(self, numpy_image: ColourImage, parent_metadata: str | None = None) -> None:
        """parent_metadata: whatever the block is to hand on unread."""
        self.numpy_image, self.parent_metadata = numpy_image, parent_metadata

    @staticmethod
    def copy_and_replace(origin_image_data: "Picture", numpy_image: ColourImage) -> "Picture":
        """The same image with other pixels."""
        return Picture(numpy_image, origin_image_data.parent_metadata)


def _picture_label(parent_id: str) -> str:
    """In place of the engine's ImageParentMetadata: only the label is kept."""
    return parent_id


@functools.lru_cache(maxsize=None)
def definitions_from_sources() -> dict[str, Definition]:
    """{definition name: definition} as the build scripts would write them from today's sources."""
    motion, chain, track = (names.module(file) for file in (BUILD_MOTION, BUILD_CHAIN, BUILD_TRACK))
    built = {name: make() for name, make in motion.ALL.items()}
    built.update(chain.local())
    built.update(chain.hosted())
    built["kick3d-ball-track"] = track.track()
    return built


def committed_definition(path: str) -> Definition:
    """The definition as it is stored in git, which is what the service gets."""
    return json.loads((names.SOURCE / path).read_text())


def run_function(definition: Definition, block_type: str) -> Callable:
    """The function the engine would call for this block, from the code the definition carries."""
    block = next(one for one in definition["dynamic_blocks_definitions"]
                 if one["manifest"]["block_type"] == block_type)
    space = {"np": np, "cv2": cv2, "sv": supervision, "json": json, "WorkflowImageData": Picture,
             "ImageParentMetadata": _picture_label, "__name__": "block_" + block_type}
    source = compile(block["code"]["run_function_code"], block_type + ".py", "exec")
    exec(source, space)      # noqa: S102  (the project's own block)
    # The engine passes the block itself first; no block here uses it.
    return functools.partial(space[block["code"]["run_function_name"]], None)


def source_block(definition_name: str, block_type: str) -> Callable:
    """The same for a definition built from the sources of today."""
    return run_function(definitions_from_sources()[definition_name], block_type)
