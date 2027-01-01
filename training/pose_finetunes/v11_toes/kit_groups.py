"""Which clips show the same kit, by CLIP: build_sets.py then limits them together.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    $PYTHON kit_groups.py       # after a first run of build_sets.py; then run build_sets.py again

One Workflow, sent with each request and saved nowhere, cuts the player out of the whole frame
(`dynamic_crop`) and embeds him (`clip`). Clips that may not be named in public are not sent: each
counts as a kit of its own. Writes work/kit_groups.json.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

import places
from places import WORK
import hosted  # noqa: E402  (pipeline/workflows_hosted, put on the path by places)
from follow import Film

PICTURES_PER_REQUEST = 8        # whole frames are large
REQUESTS_AT_ONCE = 4
PICTURES_PER_CLIP = 40          # enough to know a kit by
SAME_KIT = 0.3                  # share of a clip's pictures whose nearest picture is in the other clip

PLAYER_BOX_CODE = '''
def run(self, box):
    """The player's box as a detection, which is what dynamic_crop takes."""
    return {"player": sv.Detections(
        xyxy=np.array([box], float), confidence=np.array([1.0]), class_id=np.array([0]),
        data={"class_name": np.array(["player"]), "detection_id": np.array(["player"]),
              "image_dimensions": np.array([[1080, 1920]])})}        # the engine fails without it
'''


def definition() -> dict[str, Any]:
    """The Workflow: whole frame and box in, CLIP's embedding of the crop out."""
    box_block = {
        "type": "DynamicBlockDefinition",
        "manifest": {
            "type": "ManifestDescription", "block_type": "PlayerBox", "description": "A box as a detection.",
            "inputs": {"box": {"type": "DynamicInputDefinition", "selector_types": ["input_parameter"],
                               "value_types": ["list"]}},
            "outputs": {"player": {"type": "DynamicOutputDefinition", "kind": ["object_detection_prediction"]}}},
        "code": {"type": "PythonCode", "run_function_code": PLAYER_BOX_CODE, "run_function_name": "run",
                 "imports": ["import numpy as np", "import supervision as sv"]}}
    return {
        "version": "1.0",
        "inputs": [{"type": "WorkflowImage", "name": "image"},
                   {"type": "WorkflowBatchInput", "name": "box", "kind": ["list_of_values"], "dimensionality": 1}],
        "dynamic_blocks_definitions": [box_block],
        "steps": [
            {"type": "PlayerBox", "name": "player_box", "box": "$inputs.box"},
            {"type": "roboflow_core/dynamic_crop@v1", "name": "crop", "images": "$inputs.image",
             "predictions": "$steps.player_box.player"},
            {"type": "roboflow_core/clip@v1", "name": "embed", "data": "$steps.crop.crops", "version": "ViT-B-32"}],
        "outputs": [{"type": "JsonField", "name": "embedding", "selector": "$steps.embed.embedding"}]}


def main() -> None:
    """Embed some pictures of every public clip and group the clips."""
    picked = [row for row in places.read(WORK / "pool.json") if row["clip"] in places.PUBLIC_CLIPS]
    rows = []
    for clip in places.PUBLIC_CLIPS:
        of_clip = [row for row in picked if row["clip"] == clip]
        rows += [of_clip[number] for number in
                 np.unique(np.linspace(0, len(of_clip) - 1, PICTURES_PER_CLIP).round().astype(int))] if of_clip else []
    places.write(WORK / "kit_workflow.json", definition())
    embeddings = embed(rows)
    groups = grouped(embeddings, [row["clip"] for row in rows], [row["shot"] for row in rows])
    places.write(WORK / "kit_groups.json", groups)
    print(groups, len(hosted.calls), "requests")


def embed(rows: list[dict[str, Any]]) -> NDArray[np.float64]:
    """One embedding of length 1 for each picture."""
    batches = []
    for clip in dict.fromkeys(row["clip"] for row in rows):
        film, of_clip = Film(places.PUBLIC_CLIPS[clip]), sorted(
            (row for row in rows if row["clip"] == clip), key=lambda row: row["frame"])
        film.load([row["frame"] for row in of_clip])
        for row in of_clip:
            row["sent"] = hosted.image(cv2.imencode(".jpg", film.kept[row["frame"]])[1].tobytes())
    for start in range(0, len(rows), PICTURES_PER_REQUEST):
        batches.append(rows[start:start + PICTURES_PER_REQUEST])
    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        answers = [answer for answers in pool.map(ask, batches) for answer in answers]
    vectors = np.array(answers, float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def ask(batch: list[dict[str, Any]]) -> list[list[float]]:
    """One request. The crop comes one level deeper than its picture: a list of one."""
    outputs, _ = hosted.run(str(WORK / "kit_workflow"), {"image": [row["sent"] for row in batch],
                                                         "box": [row["video_box"] for row in batch]})
    return [row["embedding"][0] for row in outputs]


def grouped(embeddings: NDArray[np.float64], clips: list[str], shots: list[str]) -> dict[str, str]:
    """{clip: name of its kit group}. Two clips join when each often has its nearest in the other."""
    alike = embeddings @ embeddings.T
    alike[np.equal.outer(np.array(shots), np.array(shots))] = -1     # the same shot is no evidence
    nearest = np.array(clips)[alike.argmax(axis=1)]
    names = list(dict.fromkeys(clips))
    share = {(one, other): float(np.mean(nearest[np.array(clips) == one] == other)) for one in names for other in names}
    print(json.dumps({f"{one} -> {other}": round(value, 2) for (one, other), value in share.items() if value >= 0.1}))
    group = {name: name for name in names}
    for one in names:
        for other in names:
            if one != other and min(share[one, other], share[other, one]) >= SAME_KIT:
                old, new = group[other], group[one]
                group = {name: new if held == old else held for name, held in group.items()}
    return group


if __name__ == "__main__":
    sys.exit(main())
