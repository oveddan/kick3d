"""Can a Workflow's dataset upload block carry our labels? Three public pictures, tagged, into project B.

    export KICK3D_KEYHELPER=http://127.0.0.1:8799
    $SDK_PYTHON upload_block_test.py        # once; the definition goes with the request and is saved nowhere

Version 1 of the project was frozen before, so no training sees these pictures.

On January 1, 2027 this ran against project A by mistake. The labels are in B's slots (toes in the ears,
ankles kept), so the three pictures that wait for approval in project A must not be approved there.
"""
import json
import sys
import time

import requests

import places
from places import WORK
from roboflow_round import Round, WORKSPACE
import hosted  # noqa: E402  (pipeline/workflows_hosted)

PICTURES = 3
TAG = "upload-block-test"
LABELS_CODE = '''
def run(self, labels):
    """Our own labels as a keypoint prediction, which is what the upload block takes."""
    box, names, places, size = labels
    return {"player": sv.Detections(
        xyxy=np.array([box], float), confidence=np.array([1.0]), class_id=np.array([0]),
        data={"class_name": np.array(["player"]), "detection_id": np.array(["player"]),
              "image_dimensions": np.array([size]), "keypoints_xy": np.array([places], float),
              "keypoints_confidence": np.ones((1, len(names))), "keypoints_class_name": np.array([names]),
              "keypoints_class_id": np.arange(len(names))[None]})}
'''


def definition(project: str) -> dict:
    """Picture and labels in, registered in the project."""
    block = {"type": "DynamicBlockDefinition",
             "manifest": {"type": "ManifestDescription", "block_type": "OurLabels", "description": "Labels as a prediction.",
                          "inputs": {"labels": {"type": "DynamicInputDefinition", "selector_types": ["input_parameter"],
                                                "value_types": ["list"]}},
                          "outputs": {"player": {"type": "DynamicOutputDefinition", "kind": ["keypoint_detection_prediction"]}}},
             "code": {"type": "PythonCode", "run_function_code": LABELS_CODE, "run_function_name": "run",
                      "imports": ["import numpy as np", "import supervision as sv"]}}
    return {"version": "1.0",
            "inputs": [{"type": "WorkflowImage", "name": "image"},
                       {"type": "WorkflowBatchInput", "name": "labels", "kind": ["list_of_values"], "dimensionality": 1},
                       {"type": "WorkflowBatchInput", "name": "file_name", "kind": ["string"], "dimensionality": 1}],
            "dynamic_blocks_definitions": [block],
            "steps": [{"type": "OurLabels", "name": "labels_in", "labels": "$inputs.labels"},
                      {"type": "roboflow_core/roboflow_dataset_upload@v2", "name": "register", "images": "$inputs.image",
                       "predictions": "$steps.labels_in.player", "target_project": project, "usage_quota_name": "toes",
                       "fire_and_forget": False, "registration_tags": [TAG], "image_name": "$inputs.file_name",
                       "labeling_batch_prefix": TAG}],
            "outputs": [{"type": "JsonField", "name": "failed", "selector": "$steps.register.error_status"},
                        {"type": "JsonField", "name": "message", "selector": "$steps.register.message"}]}


def main() -> None:
    """Send, then look at what the project got."""
    this = Round("b")         # the slots of sets/b3
    if "upload_block" in this.state:
        sys.exit("done before")
    folder = WORK / "sets/b3/train"
    stored = places.read(folder / "_annotations.coco.json")
    names = stored["categories"][0]["keypoints"]
    rows = [(image, label) for image, label in zip(stored["images"], stored["annotations"])
            if image["file_name"].startswith("salah")][:PICTURES]
    labels = []
    for image, label in rows:
        left, top, width, height = label["bbox"]
        numbers = label["keypoints"]
        known = [place for place in range(len(names)) if numbers[3 * place + 2]]
        labels.append([[left, top, left + width, top + height], [names[place] for place in known],
                       [numbers[3 * place:3 * place + 2] for place in known], [image["height"], image["width"]]])
    places.write(WORK / "upload_block.json", definition(this.project))
    answer, seconds = hosted.run(str(WORK / "upload_block"), {
        "image": [hosted.image(folder / image["file_name"]) for image, _ in rows], "labels": labels,
        "file_name": [image["file_name"] for image, _ in rows]}, tries=1)
    this.remember(upload_block=answer)
    print(answer, round(seconds, 1), "s")
    time.sleep(20)
    about = requests.get(f"{this.rfapi.API_URL}/{WORKSPACE}/{this.project}", params=dict(api_key=this.key), timeout=60).json()["project"]
    print({name: about.get(name) for name in ("images", "unannotated", "splits", "classes")})
    places.write(WORK / "upload_block_sent.json", labels)
    print(json.dumps(labels[0])[:300])


if __name__ == "__main__":
    main()
