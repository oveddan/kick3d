"""Level (d). Writes the Workflow `combine-scene.json`, gathers its inputs, runs it in the local Workflow engine (pipeline/workflows_local/engine.py) and, with
--hosted, once on Roboflow's service through the key helper. Writes out/scene.json and out/scene_facts.json."""
import json
import sys
import time

from shared import HERE, OUT, ROOT, events, np, cameras
from clocks import views

SPEC = HERE / "combine-scene.json"
INPUTS = ("clocks", "passer", "scorer", "ball_pass", "ball_shot", "cameras", "quality")


def definition():
    code = (HERE / "combine_block.py").read_text()
    code = code[code.index("def combine"):]
    one = {"type": "DynamicInputDefinition", "selector_types": ["input_parameter", "step_output"]}
    return dict(version="1.0", inputs=[dict(type="WorkflowParameter", name=n) for n in INPUTS],
                dynamic_blocks_definitions=[dict(type="DynamicBlockDefinition",
                                                 manifest=dict(type="ManifestDescription", block_type="CombineScene", description="Two players, the ball and three moments on one clock. Numbers only.",
                                                               inputs={n: one for n in INPUTS}, outputs=dict(scene=dict(type="DynamicOutputDefinition", kind=["dictionary"]))),
                                                 code=dict(type="PythonCode", run_function_code=code, run_function_name="combine", imports=["import numpy as np"]))],
                steps=[dict(type="CombineScene", name="combine", **{n: "$inputs." + n for n in INPUTS})],
                outputs=[dict(type="JsonField", name="scene", selector="$steps.combine.scene")])


def gather():
    ev = events()
    seq, shot = ([e for e in ev if e["step"] == s][0] for s in ("body3d_seq", "ball"))
    motion = json.loads((OUT / "motion.json").read_text())["ball clocks"]
    ball = json.loads((OUT / "ball3d.json").read_text())
    joint = json.loads((OUT / "joint.json").read_text())
    hips = {h["t"]: h["xyz"][:2] for h in motion["hips"]}
    hmiss = [m for h in motion["hips"] for m in h["miss_cm"].values()]
    f = ball["facts"]
    quality = dict(
        note="No reference 3D exists for this clip: every number says how well the views agree, not how right they are.",
        cameras="Passer and ball before the trap: refitted cameras (halfway line and centre circle added). Scorer and ball at the shot: the chain's stored cameras. Places differ by %s m." % {s: j["moved_m"] for s, j in joint.items()},
        passer_track=dict(what="ground position of the middle of the hips, met from all views at each instant, not smoothed", views=[0, 8, 6, 9], miss_cm_middle=motion["hips_miss_cm"], miss_cm_worst=max(hmiss)),
        passer_joints=dict(what="the chain's motion step with these cameras and clocks; it takes out far-off points and smooths lightly", verdict=motion["verdict"], why=motion["why"], miss_cm_middle={str(v["shot"]): v["miss_cm"] for v in motion["views"] if v["used"]}),
        ball_pass_to_trap=dict(what="measured: three or more views meet; a view's sighting is carried by under one picture of flight to the shared instant. fitted: the point of one fitted flight", measured=f["measured"], fitted=len(f["fitted_at"]), miss_cm=f["miss_cm"]),
        scorer=dict(what="stored run seriea-trap, unchanged", verdict=seq["verdict"], why=seq["why"]), ball_at_shot=dict(what="stored run seriea-trap, unchanged", verdict=shot["verdict"], why=shot["why"]))
    stored = cameras()
    fitted = json.loads((OUT / "people_cameras.json").read_text())
    return dict(clocks=dict(fps=50.0, views=views(), trap_frame=252, trap_shot_frame=282),
                passer=dict(names=motion["names"], times=motion["times"], joints=motion["joints"], track=[hips.get(round(t, 4)) for t in motion["times"]]),
                scorer=dict(times=seq["times"], joints=seq["joints"]),
                ball_pass=[dict(t=p["t"], xyz=p["xyz"], kind=p["kind"]) for p in ball["points"]],
                ball_shot=[dict(t=0.0, xyz=shot["contact"]["position"], kind="measured")] + [dict(t=p["t"], xyz=p["position"], kind="measured") for p in shot["track"]],
                cameras=dict(at_pass=fitted, at_shot=[dict(shot=s, frame=c["frame"], camera=c["camera"]) for s, c in stored.items() if s in (0, 2, 3, 9)]), quality=quality)


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


if __name__ == "__main__":
    import pickle
    win = pickle.load(open(OUT / "motion_in.pkl", "rb"))[0]
    from cameras import PASS
    (OUT / "people_cameras.json").write_text(json.dumps([dict(shot=s, frame=PASS[s], camera=c[0]) for s, c in win.items()]))
    spec, given = definition(), json.loads(json.dumps(gather()))
    SPEC.write_text(json.dumps(spec, indent=1) + "\n")
    sys.path.insert(0, str(ROOT / "workflows_local"))
    import engine
    rows, seconds, sent = engine.run(spec, given)
    scene = engine.plain(rows)[0]["scene"]
    (OUT / "scene.json").write_text(json.dumps(scene))
    ev = events()
    seq, shot = ([e for e in ev if e["step"] == s][0] for s in ("body3d_seq", "ball"))
    scorer = [p for p in scene["players"] if p["role"] == "scorer"][0]
    late = [b for b in scene["ball"] if b["t"] >= 0]
    D = lambda a, b: max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q))      # noqa: E731
    facts = dict(local=dict(seconds=seconds, requests=len(sent)), input_kb=round(len(json.dumps(given)) / 1000), scene_kb=round(len(json.dumps(scene)) / 1000), events=scene["events"], checks=scene["quality"]["scene"],
                 scorer_identical=same(scorer["joints"], seq["joints"]) and same(scorer["times"], seq["times"]),
                 ball_at_shot_identical=same([b["xyz"] for b in late], [shot["contact"]["position"]] + [p["position"] for p in shot["track"]]) and same([b["t"] for b in late], [0.0] + [p["t"] for p in shot["track"]]),
                 players=[dict(role=p["role"], first=p["times"][0], last=p["times"][-1], instants=len(p["times"]), joints_missing=sum(q is None for j in p["joints"] for q in j)) for p in scene["players"]],
                 ball=dict(points=len(scene["ball"]), fitted=[b["t"] for b in scene["ball"] if b["kind"] == "fitted"], first=scene["ball"][0]["t"], last=scene["ball"][-1]["t"]))
    if "--hosted" in sys.argv:
        import client
        body, t = json.dumps(dict(specification=spec, inputs=given)).encode(), time.time()
        try:
            status, _, data = client.request("POST", "https://serverless.roboflow.com/workflows/run", {"Content-Type": "application/json"}, body, 120)
            there = json.loads(data)["outputs"][0]["scene"] if status == 200 else None
            facts["hosted"] = dict(status=status, seconds=round(time.time() - t, 2), same_as_local=there is not None and same(there, scene), said=None if there else data[:400].decode("utf8", "replace"))
        except (OSError, KeyError, ValueError) as error:
            facts["hosted"] = dict(status=None, said=str(error)[:400])
    print(json.dumps(facts, indent=1))
    (OUT / "scene_facts.json").write_text(json.dumps(facts, indent=1))
