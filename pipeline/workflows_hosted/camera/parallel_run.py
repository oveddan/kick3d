"""Moved to pipeline/live/cam/parallel_run.py, so that the laptop chain and the hosted block share one copy. This name still works from here."""
from pathlib import Path

_file = Path(__file__).resolve().parents[2] / "live/cam/parallel_run.py"
exec(compile(_file.read_text(), str(_file), "exec"))
