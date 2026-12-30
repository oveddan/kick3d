"""The one place where a model's 0-1000 answer becomes frame pixels. Used by mark.py (new answers) and score.py (saved answers).

Two conventions meet here. The prompt puts 0 and 1000 on the EDGES of the picture, and a crop box [x, y, s] is in the same edge coordinates (mark.crop's warp shows it: the
first crop pixel's centre is x + s / SIZE / 2 - .5). The cameras are in pixel-INDEX coordinates, where a whole number is the centre of a pixel: they were fitted to paint found
with cv2.remap (pipeline/pitchcam/marks.py, pipeline/ronaldo/cam2/paint.py). Index = edge - .5. The files in raw/ hold an 'xy' made without the - .5; score.py does not use it, it maps 'answer' again."""
import json, re
JOINTS = ("left_ankle", "right_ankle", "left_toe", "right_toe")


def to_frame(box, xy): x, y, s = box; return [x + xy[0] / 1000 * s - .5, y + xy[1] / 1000 * s - .5]


def read(answer, box):
    """Answer text -> {joint: [x, y] in frame pixel-index coordinates, or None if not marked visible}."""
    pts = json.loads(re.search(r"\{.*\}", answer, re.S).group(0))["points"]
    return {n: to_frame(box, pts[n]["xy"]) if pts[n]["status"] == "visible" and pts[n]["xy"] is not None else None for n in JOINTS}
