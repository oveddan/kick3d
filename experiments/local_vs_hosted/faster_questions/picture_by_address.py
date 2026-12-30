"""Whether the hosted service takes a picture by its address, and how long that takes.

    KICK3D_KEYHELPER=... python3 -B .../picture_by_address.py ONE_OF_OUR_JPEGS
The address is Roboflow's own public example picture. Nothing is downloaded here.
"""
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/keyhelper"))
import client  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"
ADDRESS = "https://media.roboflow.com/inference/people-walking.jpg"
SIZE_OF_PICTURE = {
    "version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [{"type": "roboflow_core/property_definition@v1", "name": "size",
               "data": "$inputs.image",
               "operations": [{"type": "ExtractImageProperty", "property_name": "size"}]}],
    "outputs": [{"type": "JsonField", "name": "size", "selector": "$steps.size.output"}]}


def ask(pictures: list[dict[str, Any]]) -> tuple[float, int, str]:
    """(seconds, bytes sent, start of the answer)"""
    body = json.dumps(dict(specification=SIZE_OF_PICTURE, inputs=dict(image=pictures))).encode()
    started = time.time()
    status, _, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, 300)
    return round(time.time() - started, 2), len(body), "%d %s" % (status, data[:160].decode())


def main() -> None:
    """One picture and forty, by address and sent."""
    ours = dict(type="base64", value=base64.b64encode(Path(sys.argv[1]).read_bytes()).decode())
    theirs = dict(type="url", value=ADDRESS)
    for count in (1, 40):
        for name, picture in (("by address", theirs), ("sent", ours)):
            print(count, name, [ask([picture] * count) for _ in range(4)], flush=True)


if __name__ == "__main__":
    main()
