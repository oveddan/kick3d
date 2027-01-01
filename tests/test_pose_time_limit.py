"""How long a run waits for its own ViTPose: longer where that is on the CPU. No model is loaded."""
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline/workflows_run"))
import kit  # noqa: E402


@pytest.mark.parametrize("device, seconds", [("cpu", kit.MOST_SECONDS_FOR_A_POSE_ON_CPU), ("mps", kit.MOST_SECONDS_FOR_A_POSE), ("cuda", kit.MOST_SECONDS_FOR_A_POSE)])
def test_the_limit_follows_the_device(monkeypatch, tmp_path, device, seconds):
    monkeypatch.setattr(kit, "_one", {})
    address: Future = Future()
    kit._wait_for_poses(SimpleNamespace(stdout=["a warning\n", "ready on port 1234 on %s\n" % device]), address, tmp_path / "log.txt")
    assert address.result(0) == "http://127.0.0.1:1234/"
    assert kit._one["seconds_for_a_pose"] == seconds
