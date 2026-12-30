"""New file. Applies post.py's combined rule, writes ../../result.json and one picture per accepted camera (work/cameras/)."""
import json
from pathlib import Path
import cv2
from shots import HERE, ROOT, frame
from common import cam_of
from draw import draw
RUN = ROOT.parent; V = "7fq5-PfVlCg"; J = lambda p: json.loads((RUN / p).read_text())   # noqa: E731
R = sorted(J("work/autocam_work/all.json"), key=lambda r: (int(r["shot"][1:]), r["frame"])); (RUN / "work/cameras").mkdir(exist_ok=True); cams = []
for old in (RUN / "work/cameras").glob("*.jpg"): old.unlink()
for r in R:
    c = [(r[w]["score"]["S"], w) for w in ("classical", "learned_MV") if r[w]["accepted"]]; w = max(c)[1] if c else None
    o = dict(shot=int(r["shot"][1:]), frame=r["frame"], offset=r["off"], around_contact_frame=r["contact_frame"], contact_frame_is_the_chosen_one=r["chosen"],
             accepted=bool(c), method=w, score=max(c)[0] if c else None, camera=r[w]["camera"] if w else None)
    for m in ("classical", "learned_MV", "learned_SV"):
        if m in r: o[m] = dict(solved=r[m]["solved"], accepted=r[m]["accepted"], score=r[m].get("score"), check=r[m]["check"], seconds=r[m]["seconds"])
    o["errors"] = {k: v for k, v in r.items() if k.endswith(("error", "errors")) and v}; cams.append(o)
    if w:
        im = draw(frame("7fq5", r["frame"]).copy(), cam_of(r[w]["camera"]), (255, 255, 0), 2); p = f"work/cameras/s{o['shot']}_{r['frame']}_{w}.jpg"
        cv2.imwrite(str(RUN / p), im, [cv2.IMWRITE_JPEG_QUALITY, 90]); o["picture"] = p
short = J(f"step2_pick/{V}/shortlist.json"); shots = J(f"step2_pick/{V}/shots.json"); con = J("step3_contact/method_a_v2.json"); rk = {r["n"]: r for r in short["ranked"]}
picks = [dict(shot=s["n"], start=s["start"], end=s["end"], picked=rk[s["n"]]["in_shortlist"], rank_score=rk[s["n"]]["score"], kind=rk[s["n"]]["kind"], shows_main_action=rk[s["n"]]["shows_main_action"],
              description=rk[s["n"]]["description"], picker_contact_guess_not_used=rk[s["n"]]["contact_frame"], model=rk[s["n"]]["models"]) for s in shots["shots"]]
out = dict(video=V, frame_index="0-based, decode order", fps=shots["fps"], n_frames=shots["n_frames"], project_commit="bdffcee",
    step1=dict(ours=J(f"step1_cuts/ours/{V}.json"), transnetv2=J(f"step1_cuts/transnetv2/{V}.json"), shots_used=[dict(shot=s["n"], start=s["start"], end=s["end"], cut=s["cut"]) for s in shots["shots"]]),
    step2=dict(main_action=short["main_action"], shots=picks),
    step3=dict(rule="run 1's frame; no rule was fixed in contact/summary.md", shots=[dict(shot=int(k[1:]), chosen_frame=v[0]["frame"], runs=v) for k, v in con["shots"].items()]),
    step4=cams, cost=dict(step2_usd=round(sum(json.loads(x)["cost"] for x in (RUN / "step2_pick/cost.log").read_text().splitlines()), 4), step3_usd=round(sum(json.loads(x)["cost"] for x in (RUN / "step3_contact/cost.jsonl").read_text().splitlines()), 4), roboflow_calls=0))
(RUN / "result.json").write_text(json.dumps(out, indent=1))
for o in cams:
    print(o["shot"], o["frame"], o["offset"], "chosen" if o["contact_frame_is_the_chosen_one"] else "not chosen", "ACCEPTED" if o["accepted"] else "refused", o["method"], o["score"],
          *[f"| {m}: S={(o[m]['score'] or {}).get('S')} n={o[m]['check'].get('n')} loo={o[m]['check'].get('loo_median_px')} {o[m]['check']['why']}" for m in ("classical", "learned_MV")], o["errors"] or "")
print(out["cost"], sum(o["accepted"] for o in cams), "of", len(cams))
