"""Step 3: the scorer in every view, both ways from the shot. Writes long_joints.pkl."""
import clip  # noqa: F401
from shared import OUT
from file_io import write_pickle
from players import follow_everywhere, scorer_starts
from views import load_cameras


def main() -> None:
    """Follows him in all views side by side."""
    cameras = load_cameras()
    poses, looked = follow_everywhere(
        scorer_starts(cameras), cameras, "whole_scorer",
        "The scorer is followed back and forth from the shot in this view.")
    write_pickle(OUT / "long_joints.pkl", {"scorer": poses})
    write_pickle(OUT / "looked.pkl", {"scorer": looked})
