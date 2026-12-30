"""Where each step of a run ran, for the page. run.py puts it on every step event; for a folder written before that, a pass over what is stored (no calls):
    python3 -B pipeline/workflows_hosted/e2e/where.py DIR ...
"workflow" names the definition that gave the event its answer; "parts" says where the pieces of a split step ran."""
import json
import sys
from pathlib import Path

STEPS = {"pick": ("kick3d-pick", dict(sheets="laptop")),
         "contact": ("kick3d-contact-exact", dict(rough_frame="kick3d-contact", pictures="laptop")),
         "joints": ("kick3d-picture", dict(picture="laptop")),
         "body3d": ("kick3d-body", dict(joints="kick3d-picture", cameras="laptop")),
         "body3d_seq_started": ("kick3d-motion", None),
         "body3d_seq": ("kick3d-motion", dict(joints="kick3d-motion-joints", pictures="laptop", cameras_followed="laptop", clock="laptop")),
         "ball": ("kick3d-ball", dict(ball_in_pictures="kick3d-ball-pictures", streaks="kick3d-ball-streaks", pictures="laptop", cameras="laptop"))}


def where(step, event, sent):
    """The fields for one event. sent: names of the definitions sent so far in this run."""
    if step == "cuts":
        return dict(where="laptop")
    if step == "camera":
        return dict(where="laptop", **(dict(parts=dict(networks="laptop", solver="laptop")) if event.get("frame") is not None else {}))
    if step not in STEPS:
        return {}
    name, parts = STEPS[step]
    if step == "contact" and event.get("coarse") is None:       # no rough frame for this shot: the exact step was not asked, whatever other shots did
        name = "kick3d-contact"
    if name not in sent and step != "body3d_seq_started":       # never asked: the refusal was made here
        return dict(where="laptop")
    parts = {k: v for k, v in (parts or {}).items() if v == "laptop" or v in sent}
    return dict(where="workflow", workflow=name, **(dict(parts=parts) if parts else {}))


if __name__ == "__main__":
    for folder in map(Path, sys.argv[1:]):
        path, sent = folder / "events.jsonl", {json.loads(x)["workflow"] for x in (folder / "requests.jsonl").read_text().splitlines()}
        events = [json.loads(x) for x in path.read_text().splitlines()]
        path.write_text("".join(json.dumps(e if "where" in e else {**e, **where(e["step"], e, sent)}) + "\n" for e in events))
