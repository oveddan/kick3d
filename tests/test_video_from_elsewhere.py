"""A video named by its path, outside video/, is copied in, also in a fresh clone, which has no video/ yet."""
import sys
from pathlib import Path

import cv2
import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app/explorer"))
import serve_live  # noqa: E402


def test_a_path_is_copied_into_a_video_folder_that_is_not_there_yet(tmp_path, monkeypatch):
    source = tmp_path / "my clip.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(3):
        writer.write(numpy.zeros((48, 64, 3), numpy.uint8))
    writer.release()
    videos = tmp_path / "clone/video"
    monkeypatch.setattr(serve_live, "VIDEOS", videos)
    monkeypatch.setattr(serve_live, "DROPPED", videos / "_dropped")
    copy = serve_live.Run(str(source), "cuts-live", 1.0, None).fetch()
    assert copy.parent == videos / "_dropped"
    assert copy.read_bytes() == source.read_bytes()
