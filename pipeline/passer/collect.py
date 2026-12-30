"""Puts the numbers of all steps into results.json."""
import json

from shared import HERE, OUT
from cameras import PASS

SHOTS = {0: (0, 535, 282), 2: (1256, 1612, 1498), 3: (1613, 1896, 1792), 6: (2521, 3030, 2794), 8: (3274, 4037, 3604), 9: (4038, 4423, 4311)}
PLACE = {0: "A: high, level with the halfway line", 2: "B: high, level with the penalty area", 8: "B again (same recording as shot 2)", 9: "C: high, beyond the halfway line", 3: "D: high behind the goal", 6: "D again (same recording as shot 3)"}
TALL = {0: 93, 2: 74, 3: 74, 6: 76, 8: 74, 9: 129}      # head to boot, measured by eye on enlarged crops

read = lambda n: json.loads((OUT / (n + ".json")).read_text())      # noqa: E731
cam, joint, person, ball, body, flight, extra = (read(n) for n in ("cameras", "joint", "person", "ball_at_pass", "body", "flight", "extra"))
views = []
for s, f in PASS.items():
    a, b, c = SHOTS[s]
    k = str(s)
    j = joint[k]
    near = min(j["px"], key=lambda m: abs(int(m) - f))
    views.append(dict(shot=s, camera_place=PLACE[s], pass_frame=f, pass_frame_note="last picture with the ball at rest, by eye, within 1 picture", pictures_before=f - a, pictures_after=b - f, playing_speed=1.0,
                      seconds_from_pass_to_shot_on_goal=round((c - f) / 50, 2), passer_height_px=TALL[s], joints_height_px=person[k]["joints_height_px"], ball_px=ball["views"][k]["size_px"],
                      joints_over_half_sure=person[k]["n_over_half"], joints_score=person[k]["score"],
                      chain_camera=dict(accepted=False, followed_back_to_pass="at_pass" in cam[k], follow_stopped=cam[k]["stops"], check_at_pass=cam[k].get("at_pass"), fresh_learned=cam[k]["fresh_learned"]["why"], fresh_classical=dict(score=cam[k]["fresh_classical"]["score"], why=cam[k]["fresh_classical"]["why"])),
                      refitted_camera=dict(line_miss_px_near_pass=j["px"][near], position=j["position"], stored_position=j["stored_position"], moved_m=j["moved_m"]),
                      ball_on_grass=ball["views"][k]["on_grass"], ball_on_grass_with_chain_camera=ball["views"][k].get("on_grass_with_the_chains_own_followed_camera"),
                      foot_at_pass=[r for r in person[k]["track"] if r["k"] == 0][0]["foot"], track=person[k]["track"]))
json.dump(dict(views=views, not_used=dict(shot=11, why="shows the pass from pitch level on the other side (contact about 4713), but a defender hides half of him and the chain refused its camera"),
               ball_at_pass=ball["position"], body=body, track_all_views=extra["track"], feet_apart_m=extra["feet_apart_m"], ran_m=extra["path_m"], flight=flight, flight_with_clock_shifts=extra["flight_with_shifts"],
               flight_from_fewer_views_off_m=extra["off_m_middle_worst"], outside_calls=flight["calls"]["sam3"] + flight["calls"]["detector"] + ball["calls"]), open(HERE / "results.json", "w"), indent=1)
r = json.loads((HERE / "results.json").read_text())
m, b = read("motion"), read("ball3d")
r["built"] = dict(calls=305, a_track=dict(instants=len(m["ball clocks"]["hips"]), miss_cm_middle=m["ball clocks"]["hips_miss_cm"], miss_cm_worst=max(x for h in m["ball clocks"]["hips"] for x in h["miss_cm"].values()), without_one_view_cm_worst=max(h["without_one_view_cm"] or 0 for h in m["ball clocks"]["hips"])),
                  b_motion={k: dict(verdict=x["verdict"], why=x["why"], miss_cm={v["shot"]: v["miss_cm"] for v in x["views"]}, checks=x["checks"]) for k, x in m.items()}, b_clock_choice_moves_joints_cm=dict(middle=5.7, worst=24.6), c_ball=b["facts"], d_scene=read("scene_facts"))
(HERE / "results.json").write_text(json.dumps(r, indent=1))
