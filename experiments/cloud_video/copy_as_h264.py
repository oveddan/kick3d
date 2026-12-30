"""Make an H.264 copy of a clip: every frame, same size and frame rate, no sound.

    nice -n 15 pipeline/workflow/.venv/bin/python -B experiments/cloud_video/copy_as_h264.py CLIP COPY

Used to see whether a Cloud Job fails because of the clip's own codec (AV1).
"""
import sys
from pathlib import Path

import av

QUALITY = "18"          # x264's crf: close to the source
PRESET = "fast"
PIXEL_FORMAT = "yuv420p"


def copy_as_h264(clip: Path, copy: Path) -> int:
    """Write the copy. Returns the number of frames written."""
    frame_count = 0
    with av.open(str(clip)) as source, av.open(str(copy), "w") as target:
        video = source.streams.video[0]
        encoder = target.add_stream("libx264", rate=video.average_rate)
        encoder.width, encoder.height = video.codec_context.width, video.codec_context.height
        encoder.pix_fmt = PIXEL_FORMAT
        encoder.options = {"crf": QUALITY, "preset": PRESET}
        for frame in source.decode(video):
            picture = frame.reformat(format=PIXEL_FORMAT)
            # Frames are numbered afresh, so that none is dropped or doubled
            picture.pts = frame_count
            picture.time_base = 1 / video.average_rate
            target.mux(encoder.encode(picture))
            frame_count += 1
        target.mux(encoder.encode(None))
    return frame_count


if __name__ == "__main__":
    print("frames written: %d" % copy_as_h264(Path(sys.argv[1]), Path(sys.argv[2])))
