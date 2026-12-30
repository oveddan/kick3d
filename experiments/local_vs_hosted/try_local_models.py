"""Runs a definition with its model steps set to run in this process, to see what it needs.

    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B \\
        experiments/local_vs_hosted/try_local_models.py WORK_FOLDER DEFINITION

The engine asks Roboflow for the weights through the key helper. A refusal is final: the script
prints what was asked and stops.
"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "pipeline/workflows_local"), str(ROOT / "pipeline/workflows_run")]
import engine  # noqa: E402
import run as chain  # noqa: E402
from inference.core.managers.base import ModelManager  # noqa: E402
from inference.core.registries.roboflow import RoboflowModelRegistry  # noqa: E402
from roboflow_workflows.execution_engine.entities.workload import StepExecutionMode  # noqa: E402
from inference.models.utils import ROBOFLOW_MODEL_TYPES  # noqa: E402


def main() -> None:
    """One call of one definition."""
    work, name = Path(sys.argv[1]), sys.argv[2]
    recorded = json.loads(sorted(work.glob("calls/*_%s.json" % name))[0].read_text())
    inputs = {key: value[:1] if isinstance(value, list) else value
              for key, value in recorded["inputs"].items()}
    settings = engine.install_workflows_platform_bindings({
        "workflows_core.api_key": engine.KEY,
        "workflows_core.model_manager": ModelManager(RoboflowModelRegistry(ROBOFLOW_MODEL_TYPES)),
        "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
        "workflows_core.background_tasks": None, "workflows_core.thread_pool_executor": None})
    definition = json.loads((ROOT / "pipeline" / chain.STEPS[name][1]).read_text())
    started = time.time()
    try:
        workflow = engine.ExecutionEngine.init(
            workflow_definition=definition, init_parameters=settings, max_concurrent_steps=1,
            workflow_id=None)
        workflow.run(runtime_parameters=inputs, serialize_results=True)
        print("RAN in %.1f s" % (time.time() - started))
    except Exception as error:  # noqa: BLE001
        print("FAILED", type(error).__name__, str(error)[:600])
    print("ASKED", json.dumps(engine.sent, indent=1), "BLOCKED", engine.blocked)


if __name__ == "__main__":
    main()
