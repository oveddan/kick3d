"""Does the hosted service accept a decision block with Gemini Decision 2? A few inline requests, nothing saved, nothing scored.
    KICK3D_KEYHELPER=http://127.0.0.1:8796 pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/contact_decision/probe.py"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hosted  # noqa: E402

SHEETS = HERE.parent / "out/sheets/ronaldo"
Q = "In tile 36, has the shot at goal (the main kick) already been struck (the kicker's foot has already hit the ball)?"
NEW = dict(type="roboflow_core/decision_model@v1", name="ask", media="$inputs.sheet", question_type="predicate", question=Q, api_key="rf_key:account")
OLD = dict(type="roboflow_core/open_ai_decisions@v1", name="ask", images="$inputs.sheet", task_type="questions", questions=[dict(type="predicate", name="tile_36", instructions=Q)], api_key="rf_key:account")
TRIES = [("decision_model, gemini-decision-2", dict(NEW, model_version="gemini-decision-2"), 1),
         ("decision_model, gpt-6-luna (control)", dict(NEW, model_version="gpt-6-luna"), 1),
         ("open_ai_decisions (control, the block of 12-24)", OLD, 1),
         ("decision_model, gemini-decision-2, two pictures in one request", dict(NEW, model_version="gemini-decision-2"), 2)]

out = []
for name, step, n in TRIES:
    spec = dict(version="1.0", inputs=[dict(type="WorkflowImage", name="sheet")], steps=[step], outputs=[dict(type="JsonField", name="answer", selector="$steps.ask.*")])
    inputs = {"sheet": [hosted.image(SHEETS / ("coarse_%d.jpg" % k)) for k in range(n)]}
    t = time.time()
    status, _, data = hosted.client.request("POST", hosted.URL, {"Content-Type": "application/json"}, json.dumps(dict(specification=spec, inputs=inputs)).encode(), 120)
    try:
        answer = json.loads(data)
    except ValueError:
        answer = data.decode("utf8", "replace")[:3000]
    out.append(dict(name=name, pictures=n, specification=spec, status=status, seconds=round(time.time() - t, 2), answer=answer))
    print(name, status, out[-1]["seconds"], json.dumps(answer)[:1500], flush=True)
(HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
