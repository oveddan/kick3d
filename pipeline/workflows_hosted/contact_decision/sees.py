"""Does Gemini Decision 2 in the Roboflow block read the picture? The same question on 3 frames before and 3 after a known contact, and on a grey picture.
    ... sees.py cut    # cut the frames and draw them on one sheet, to check by eye
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/contact_decision/sees.py ask"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import clips  # noqa: E402
import hosted  # noqa: E402

CONTACT, OFFSETS = 2704, (-60, -40, -25, 6, 8, 10)      # Ronaldo, the slow side view (training/labels/shots.json)
QUESTION = "Has the ball already been struck by the kicker's foot in this picture?"      # fixed before any answer was seen
OUT = HERE / "out"
NAMES = ["%+d" % o for o in OFFSETS] + ["grey"]


def cut():
    OUT.mkdir(exist_ok=True)
    cap, wanted, row = cv2.VideoCapture(str(clips.ROOT.parent / "video" / clips.FILM["ronaldo"])), {CONTACT + o: "%+d" % o for o in OFFSETS}, []
    for i in range(max(wanted) + 1):                      # read in order: seeking can land on another frame
        cap.grab()
        if i in wanted:
            f = cv2.resize(cap.retrieve()[1], (1280, 720), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / (wanted[i] + ".jpg")), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
            row.append(cv2.resize(f, (640, 360)))
    cv2.imwrite(str(OUT / "grey.jpg"), np.full((720, 1280, 3), 128, np.uint8))
    cv2.imwrite(str(OUT / "check.jpg"), np.vstack([np.hstack(row[:3]), np.hstack(row[3:])]))


def ask(question=QUESTION, names=NAMES, kept="sees.json"):
    spec = dict(version="1.0", inputs=[dict(type="WorkflowImage", name="picture")],
                steps=[dict(type="roboflow_core/decision_model@v1", name="ask", media="$inputs.picture", model_version="gemini-decision-2", question_type="predicate", question=question, api_key="rf_key:account")],
                outputs=[dict(type="JsonField", name="answer", selector="$steps.ask.*")])
    out = {}
    for name in names:
        status, _, data = hosted.client.request("POST", hosted.URL, {"Content-Type": "application/json"}, json.dumps(dict(specification=spec, inputs=dict(picture=hosted.image(OUT / (name + ".jpg"))))).encode(), 120)
        out[name] = dict(status=status, answer=json.loads(data)["outputs"][0]["answer"] if status == 200 else data.decode("utf8", "replace")[:1500])
        print(name, out[name], flush=True)
    (HERE / kept).write_text(json.dumps(dict(clip="ronaldo", contact=CONTACT, question=question, answers=out), indent=1) + "\n")


def goal():
    """Added after the first answers were seen: a question with a plain answer in the picture (yes at -60, no at +6 and on grey)."""
    ask("Is a goal frame with a net visible in this picture?", ["-60", "+6", "grey"], "sees_goal.json")


{"cut": cut, "ask": ask, "goal": goal}[sys.argv[1]]()
