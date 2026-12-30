"""The body solver for the players of one whole move, on this laptop, as a program of its own.

    pipeline/workflow/.venv/bin/python -B pipeline/whole_move/solver_server.py --port PORT

Runs the same Workflow definition as the live run, pipeline/workflows_run/local/body-solver.json, in the same
engine. Importing that engine takes about ten seconds, so it is done once, while the players are still being
followed; one_body.py then asks here. Makes no call to Roboflow. run.py starts it and stops it.
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PIPELINE = Path(__file__).resolve().parent.parent
DEFINITION = PIPELINE / "workflows_run/local/body-solver.json"
READY = "ready on port"
SWITCH = "KICK3D_WHOLE_SOLVER"  # "1": bodies are fitted; else the triangulated ones stay as they are
ADDRESS = "KICK3D_WHOLE_SOLVER_AT"  # the variable with the address of this program


def is_wanted() -> bool:
    """Whether somebody switched it on."""
    return os.environ.get(SWITCH) == "1"


def end_with_parent(parent: int) -> None:
    """Ends this program when run.py does, however that ended."""
    while os.getppid() == parent:
        time.sleep(1)
    os._exit(0)


def main() -> None:
    """Loads the engine, says that it is ready, answers until it is stopped."""
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--port", type=int, required=True)
    port = options.parse_args().port
    threading.Thread(target=end_with_parent, args=(os.getppid(),), daemon=True).start()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"  # as in body_solver/fit.py: as fast, and waits for nobody
    sys.path.insert(0, str(PIPELINE / "workflows_local"))
    import engine
    definition = json.loads(DEFINITION.read_text())

    class Answer(BaseHTTPRequestHandler):
        """One player's motion in, the motion with one body fitted to it out."""

        def do_POST(self) -> None:  # noqa: N802  the name is http.server's
            """The inputs of the definition as JSON."""
            inputs = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                rows, seconds, _ = engine.run(definition, inputs)
                said: dict[str, Any] = dict(event=engine.plain(rows)[0]["event"], seconds=seconds)
            except Exception as error:  # noqa: BLE001  who asks goes on without it
                said = dict(error="%s: %s" % (type(error).__name__, str(error)[:300]))
            body = json.dumps(said).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: Any) -> None:
            """Not every request."""

    server = ThreadingHTTPServer(("127.0.0.1", port), Answer)
    print(READY, port, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
