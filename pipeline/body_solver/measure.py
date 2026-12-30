"""Measures the jointed body on every prepared case.

    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/prepare_cases.py      # once
    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/measure.py            # results/jointed.json
    pipeline/workflow/.venv/bin/python -B pipeline/body_solver/table.py              # the tables
"""
import os
import sys
from pathlib import Path

for threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(threads, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import body  # noqa: E402
import solver  # noqa: E402
from measurements import measure_all  # noqa: E402


def jointed_body(views, times, first_points):
    """The solver as an engine of measurements.py."""
    solved = solver.solve(views, times, first_points)
    return dict(points=solved.points, measured=solved.measured, seconds=solved.seconds,
                start=solved.start, rounds=solved.rounds, lateness=solved.lateness,
                trust=solved.trust, pictures=solved.pictures_used,
                exchanged={shot: {group: len(offsets) for group, offsets in groups.items()}
                           for shot, groups in solved.exchanged.items()},
                lengths=dict(zip(body.LENGTH_NAMES, solved.lengths)))


if __name__ == "__main__":
    measure_all(sys.argv[1] if len(sys.argv) > 1 else "jointed", jointed_body)
