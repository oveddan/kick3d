"""How long the bodies of a recorded run take to send: the same bytes to a Workflow with no steps.

    KICK3D_KEYHELPER=... python3 -B .../time_sending.py speed
    KICK3D_KEYHELPER=... python3 -B .../time_sending.py calls FOLDER_OF_RECORDED_CALLS AT_ONCE
"""
import base64
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/keyhelper"))
import client  # noqa: E402

URL = "https://serverless.roboflow.com/workflows/run"
NO_STEPS = {"version": "1.0", "steps": [],
            "inputs": [{"type": "WorkflowParameter", "name": "load"},
                       {"type": "WorkflowParameter", "name": "back"}],
            "outputs": [{"type": "JsonField", "name": "back", "selector": "$inputs.back"}]}


def seconds_to_send(load: str, back: str = "") -> float:
    """The seconds of a call that carries `load` there and `back` back, and does nothing."""
    body = json.dumps(dict(specification=NO_STEPS, inputs=dict(load=load, back=back))).encode()
    started = time.time()
    status, _, data = client.request("POST", URL, {"Content-Type": "application/json"}, body, 300)
    if status != 200:
        raise SystemExit("HTTP %d %s" % (status, data[:500]))
    return time.time() - started


def noise(megabytes: float) -> str:
    """Text that does not compress, as pictures in base64."""
    return base64.b64encode(os.urandom(int(megabytes * 750_000))).decode()


def speed() -> None:
    """Bodies of known sizes, alone and eight at a time."""
    print("load of the laptop", os.getloadavg())
    for megabytes in (0, 1, 4, 8, 16):
        taken = sorted(seconds_to_send(noise(megabytes)) for _ in range(5))
        print("%4.1f MB alone: %s s" % (megabytes, [round(each, 2) for each in taken]), flush=True)
    for at_once in (3, 8):
        started, loads = time.time(), [noise(10) for _ in range(at_once * 2)]
        started = time.time()
        with ThreadPoolExecutor(at_once) as threads:
            taken = sorted(threads.map(seconds_to_send, loads))
        whole = time.time() - started
        print("%d x 10 MB, %d at once: %.1f s in all, %.0f Mbit/s, each %s" % (
            len(loads), at_once, whole, len(loads) * 80 / whole,
            [round(each, 1) for each in taken]), flush=True)
    there = sorted(seconds_to_send(noise(1.5)) for _ in range(5))[2]
    both = sorted(seconds_to_send("", noise(1.5)) for _ in range(5))[2]
    print("1.5 MB there %.2f s, there and back %.2f s" % (there, both))


def calls(folder: Path, at_once: int) -> None:
    """The inputs of every recorded call, as they are."""
    recorded = [(json.loads(file.read_text())) for file in sorted(folder.glob("*.json"))]
    names = collections.defaultdict(list)
    for call in recorded:
        names[call["name"]].append(json.dumps(call["inputs"]))
    for name, loads in names.items():
        started = time.time()
        with ThreadPoolExecutor(at_once) as threads:
            taken = sorted(threads.map(seconds_to_send, loads))
        print("%-24s %2d calls %6.1f MB  sending: middle %.2f most %.2f, all %.1f s" % (
            name, len(loads), sum(map(len, loads)) / 1e6, taken[len(taken) // 2], taken[-1],
            time.time() - started), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "speed":
        speed()
    else:
        calls(Path(sys.argv[2]), int(sys.argv[3]))
