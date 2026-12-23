"""Run custom blocks here the way Roboflow's hosted sandbox does, without contacting it.

The hosted service sets WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE=modal: a block's inputs are turned into JSON (every image as
JPEG), sent to a container, and run there with a NEW, empty `self` each call. This keeps the engine's own code for the first
part and replaces the network call. The container side is imitated from modal/modal_app.py in roboflow/inference: it is a
model of the hosted service, not the service.
"""
import json
from dataclasses import replace

CALLS = 0


def install():
    # the bare engine does not read the environment variable; only the Inference server passes it on
    from roboflow_workflows.configuration import configure_process, default_configuration
    c = default_configuration()
    configure_process(replace(c, engine=replace(c.engine, custom_python_execution_mode="modal")))
    from roboflow_workflows.execution_engine.entities.base import Batch
    from roboflow_workflows.execution_engine.v1.dynamic_blocks import modal_executor as m
    namespaces = {}

    def decode(value):
        if isinstance(value, dict) and value.get("_type") == "batch":
            return Batch(content=[decode(v) for v in value["value"]], indices=[tuple(i) for i in value["indices"] or []])
        return m.deserialize_for_modal_remote_execution(json.dumps(value))

    class Sandbox:
        def execute_remote(self, block_type_name, python_code, inputs, workspace_id=None, workflow_context=None):
            global CALLS
            CALLS += 1
            sent = json.loads(m.serialize_for_modal_remote_execution(inputs))
            key = python_code.run_function_code
            if key not in namespaces:
                namespaces[key] = {}
                exec("\n".join(python_code.imports or []) + "\n" + key, namespaces[key])
            fresh_self = type("BlockSelf", (), {"get_workflow_context": lambda self: dict(workflow_context or {})})()
            result = namespaces[key][python_code.run_function_name](fresh_self, **{k: decode(v) for k, v in sent.items()})
            return m.deserialize_for_modal_remote_execution(m.serialize_for_modal_remote_execution(result))

        def close(self):
            pass

    m.get_modal_executor = lambda workspace_id=None: Sandbox()
    m.validate_code_in_modal = lambda *args, **kwargs: True
