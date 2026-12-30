"""Write marks_v2.json, cameras_v2.json (all of pipeline/ronaldo/cameras.json, pitch_level and tight replaced) and the two overlay figures."""
import json
from solve2 import *  # noqa: F401,F403
from flow2 import ROOT, Pngs
from paint import visible_path
import mark_pitch as MP, eye_tight
import lean  # noqa: F401  (documents LEAN_X)
CONTACT = 1736
P = json.loads((HERE / "work/pitch_final.json").read_text()); TI = json.loads((HERE / "work/tight_final.json").read_text()); R = json.loads((ROOT / "ronaldo/cameras.json").read_text())
A = next(r for r in P["runs"] if r["model"] == "lever" and r["left_out"] is None); LO = [r for r in P["runs"] if r["model"] == "lever" and r["left_out"]]
quad = lambda v: round(float(np.sqrt(np.mean(np.square(list(v))))), 3)   # noqa: E731


def spread(F):
    p = np.concatenate([np.array(v, np.float32) for v in F.values()]); return round(float(cv2.contourArea(cv2.convexHull(p.astype(np.float32))) / (SIZE[0] * SIZE[1])), 3) if len(p) > 2 else 0.


def pitch_entries():
    out = {}
    for k, c in sorted(A["cams"].items(), key=lambda q: int(q[0])):
        u = A["err"][k]; h = {r["left_out"]: r["err"][k][r["left_out"]] for r in LO if r["left_out"] in r["err"].get(k, {})}; q, m, s = quad(u.values()) if u else None, float(np.median(list(h.values()))) if h else None, spread(P["features"][k])
        v = "fail" if q is None or m is None or q > 3.5 or m > 5 else "good" if q <= 2 and len(u) >= 3 and m <= 3 and s >= .04 else "weak"      # no paint, or nothing to test it with: fail
        out[str(int(k) - 3160)] = dict(offset=int(k) - 3160, frame=int(k), camera=c, verdict=v, paint_rms_px=q, heldout_rms_px=None if m is None else round(m, 3), n_features=len(u), n_heldout=len(h), spread=s, per_feature={n: round(x, 2) for n, x in u.items()}, per_feature_left_out={n: round(x, 2) for n, x in h.items()}, source="cam2: snapped paint, lens offset")
    return out


FAIL_PCT = 6.0      # tri_fit.py allows a joint in a 'weak' picture 6 % of his height (1 sd); a camera whose left-out paint misses by more than that is not even weak


def tight_entries():
    out = {}
    for k, f in sorted(TI["frames"].items(), key=lambda q: int(q[0])):
        c = f["camera"]; u, h = f["used"], f["heldout"]; tall = c["focal"] * 1.87 / 75; q = quad(u.values()) if u else None; m = float(np.median(list(h.values()))) if h else None
        v = "fail" if q is None or m is None or 100 * m / tall > FAIL_PCT else "good" if q <= 2.5 and len(u) >= 3 and m / tall <= .02 else "weak"      # 75 m: his distance along the view, 75.4-75.9 m in every frame
        out[str(int(k) - CONTACT)] = dict(offset=int(k) - CONTACT, frame=int(k), camera=c, verdict=v, paint_rms_px=q, heldout_rms_px=None if m is None else round(m, 3), heldout_pct_of_his_height=None if m is None else round(100 * m / tall, 2), n_features=len(u), n_heldout=len(h), spread=spread(f["features"]) if u else 0.,
                                          per_feature={n: round(x, 2) for n, x in u.items()}, per_feature_left_out={n: round(x, 2) for n, x in h.items()}, source="cam2: snapped paint + tracked background to neighbouring frames")
    return out


def draw(im, cam, col, th=2):
    if cam is None: return
    for n in ("goal_line", "six_front", "six_right", "six_left", "box_front", "box_left", "box_right", "touch_left", "arc", "post_right", "post_left", "crossbar"):
        v = visible_path(cam, n)
        if v is not None: cv2.polylines(im, [np.round(v[0] * 8).astype(np.int32)], False, col, th, cv2.LINE_AA, 3)
    q = cam.project(points3("penalty_spot"))[0]
    if ((points3("penalty_spot")[0] - cam.position) @ cam.rotation.T)[2] > 1 and np.isfinite(q).all() and (np.abs(q) < 5000).all(): cv2.circle(im, tuple(np.round(q).astype(int)), 12, col, th, cv2.LINE_AA)


def figure(frames, old, new, dest, note, boxes=None):
    import paint; paint.LIMIT.update(dict(box_front=.5, arc=-1.) if boxes else dict(box_front=99., arc=None))      # the pitch-level view cannot show the rest
    V = Pngs(); t = []
    for k in frames:
        im = V.get(k).copy(); draw(im, old.get(k), (60, 60, 255)); draw(im, new.get(k), (255, 255, 0))
        x0, y0, x1, y1 = (boxes or {}).get(k, (0, 0, 1920, 1080)); im = cv2.resize(im[y0:y1, x0:x1], (1120, int(1120 * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (1120, 30), (0, 0, 0), -1); cv2.putText(im, f"{k}  {note}", (8, 21), 0, .6, (255, 255, 255), 1, cv2.LINE_AA); t.append(im)
    cv2.imwrite(str(HERE / dest), np.vstack([np.hstack(t[i:i + 2]) for i in range(0, len(t), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    old = {e["frame"]: UJ(e["camera"]) for e in R["views"]["pitch_level"]["frames"].values() if e["camera"]}; pe, te = pitch_entries(), tight_entries()
    R["views"]["pitch_level"] = dict(status="usable (cam2: re-marked on real paint, lens offset)", contact_frame=3160, model=dict(shot="pitch_level", model="lever", position=[round(float(v), 3) for v in np.median([e["camera"]["position"] for e in pe.values()], 0)], pivot=A["pivot"], lens_offset_m=A["lever"], kd=A["kd"], goal_frame_lean_deg=1.1), frames=pe)
    R["views"]["tight"] = dict(status="provisional (cam2): rated weak around contact", contact_frame=CONTACT, contact_note="from his pose laid over the body fitted to the other shots: 1735.7, taken as 1736 +-1 frame (a judgement, not an sd); the ball and most of his kicking leg are above the picture at contact", model=dict(shot="tight", model="fixed", position=np.round(TI["pivot"], 3).tolist(), kd=TI["kd"]), frames=te)
    R["note"] += " cam2: pitch_level and tight replaced; heldout_rms_px there is the MEDIAN over markings, each left out in turn, not a fixed held-out set. hip_at_contact and angles are copied from the earlier file."
    (HERE / "cameras_v2.json").write_text(json.dumps(R, allow_nan=False))
    (HERE / "marks_v2.json").write_text(json.dumps(dict(note="by_eye: pixels read off enlarged pictures by a model. snapped: centre of the paint found near the solved camera's prediction, grass on both sides (posts and bar: bright ridge only).",
        pitch_level=dict(by_eye={str(k): v for k, v in MP.EYE.items()}, snapped=P["features"]), tight=dict(by_eye={str(k): v for k, v in eye_tight.EYE.items()}, snapped={k: f["features"] for k, f in TI["frames"].items()}))))
    for nm, e in (("pitch_level", pe), ("tight", te)): v = [(x["frame"], x["verdict"]) for x in e.values()]; print(nm, {q: sum(b == q for _, b in v) for q in ("good", "weak", "fail")}, "not good:", [a for a, b in v if b != "good"])
    print("tight 1717-1759 px, % of height:", [(e["frame"], e["n_features"], round(e["paint_rms_px"] or 0, 1), e["heldout_pct_of_his_height"]) for e in te.values() if e["frame"] % 4 == 0 and e["frame"] >= 1717])
    new = {e["frame"]: UJ(e["camera"]) for e in pe.values()}; nt = {e["frame"]: UJ(e["camera"]) for e in te.values()}
    lo = (0, 560, 1920, 1080); figure([3123, 3135, 3147, 3160, 3175, 3192], old, new, "overlay_pitch_level.jpg", "red = stored camera, cyan = new", {k: lo for k in (3123, 3135, 3147, 3160, 3175, 3192)})
    figure([1584, 1670, 1688, 1728, 1736, 1744], {}, nt, "overlay_tight.jpg", "cyan = new camera (no earlier camera existed)")
