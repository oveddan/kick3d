"""Writes the two small local Workflows of gaps.py. Their blocks import the live chain's own code (pipeline/live/, pipeline/live/cam), so they only run on this machine."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

SHOTS = '''
def read_shots(self, path):
    """The whole file in one block: the live chain's reader and cut finder."""
    from video import Video
    from cut_clip import find_shots
    v = Video(path)
    for hist, grey in v.scan():
        pass
    return {"shots": [[int(a), int(b), k] for a, b, k in find_shots(hist, grey, v.fps)[0]], "fps": v.fps, "frames": len(hist)}
'''
FRAME = '''
def grab_frame(self, path, frame):
    import finish
    im = finish.stored_video(path).grab([int(frame)])[int(frame)]
    return {"picture": WorkflowImageData(parent_metadata=ImageParentMetadata(parent_id="frame_%d" % frame), numpy_image=im)}
'''
CAMERA = '''
def find_camera(self, picture):
    """Both PnLCalib networks (weights on this disk, loaded once a process) and our solver: the first of the live chain's three ways."""
    import time
    import cv2, nets, solve
    t = time.time(); nets.load(); u = time.time()
    im = picture.numpy_image
    seen = nets.look(im if im.shape[:2] == (1080, 1920) else cv2.resize(im, (1920, 1080)))
    w = time.time()
    r = solve.solve("learned", im, seen)
    return {"camera": dict(r, load_s=round(u - t, 2), networks_s=round(w - u, 2), solve_s=round(time.time() - w, 2))}
'''
TOES = '''
def joints_and_toes(self, picture, kicker_box):
    """ViTPose on this machine (port 8782), asked as the live chain asks it."""
    import joints
    im = picture.numpy_image
    best = joints.look_vitpose(im, kicker_box)["people"][0]
    toe, sure = joints.own_toes(best["xy"], best["conf"], joints.toes([(im, kicker_box, best["turn"])])[0])
    return {"kicker": dict(xy=best["xy"].tolist(), conf=best["conf"].tolist(), score=best["score"], turn=best["turn"], toes=[None if t[0] != t[0] else t.tolist() for t in toe], toe_conf=sure.tolist())}
'''


def block(name, code, function, inputs, outputs, about):
    one = {"type": "DynamicInputDefinition", "selector_types": ["input_parameter"]}
    image = {"type": "DynamicInputDefinition", "selector_types": ["input_image", "step_output_image"]}
    return {"type": "DynamicBlockDefinition",
            "manifest": {"type": "ManifestDescription", "block_type": name, "description": about, "inputs": {n: image if n == "picture" else one for n in inputs},
                         "outputs": {n: {"type": "DynamicOutputDefinition", "kind": [k]} for n, k in outputs.items()}},
            "code": {"type": "PythonCode", "run_function_code": code, "run_function_name": function,
                     "imports": ["from roboflow_workflows.execution_engine.entities.base import WorkflowImageData, ImageParentMetadata"]}}


def workflow(inputs, blocks, steps, outputs):
    return {"version": "1.0", "inputs": [{"type": "WorkflowParameter", "name": n} for n in inputs], "dynamic_blocks_definitions": blocks, "steps": steps,
            "outputs": [{"type": "JsonField", "name": n, "selector": s} for n, s in outputs.items()]}


VIDEO_TO_SHOTS = workflow(["path"], [block("ReadShots", SHOTS, "read_shots", ["path"], {"shots": "list_of_values", "fps": "float", "frames": "integer"}, "Reads a video file and finds its shots.")],
                          [{"type": "ReadShots", "name": "read", "path": "$inputs.path"}], {n: "$steps.read." + n for n in ("shots", "fps", "frames")})
FRAME_TO_CAMERA = workflow(["path", "frame", "kicker_box"],
                           [block("GrabFrame", FRAME, "grab_frame", ["path", "frame"], {"picture": "image"}, "One frame of a video file, by number."),
                            block("FindCamera", CAMERA, "find_camera", ["picture"], {"camera": "dictionary"}, "The camera of one picture."),
                            block("JointsAndToes", TOES, "joints_and_toes", ["picture", "kicker_box"], {"kicker": "dictionary"}, "The kicker's 17 joints and two toes.")],
                           [{"type": "GrabFrame", "name": "grab", "path": "$inputs.path", "frame": "$inputs.frame"},
                            {"type": "FindCamera", "name": "camera", "picture": "$steps.grab.picture"},
                            {"type": "JointsAndToes", "name": "joints", "picture": "$steps.grab.picture", "kicker_box": "$inputs.kicker_box"}],
                           {"camera": "$steps.camera.camera", "kicker": "$steps.joints.kicker"})

if __name__ == "__main__":
    for name, w in (("video-to-shots", VIDEO_TO_SHOTS), ("frame-to-camera-and-toes", FRAME_TO_CAMERA)):
        (HERE / (name + ".json")).write_text(json.dumps(w, indent=1) + "\n")
