"""Compare SAM 3D Body (one image at a time) with our multi-camera reference body.

  uv run -q --with matplotlib python experiments/body/baseline/sam3d/compare.py [--out out] [--report report]
  uv run -q --with matplotlib python experiments/body/baseline/sam3d/compare.py --runs native=experiments/body/baseline/sam3d/out zoom4=experiments/body/baseline/sam3d/out_zoom4 full=experiments/body/baseline/sam3d/out_full
  (or --out DIR --out DIR ...: the run is named after its folder)

Reads <out>/index.json and <out>/raw/*.json (written by run_sam3d.py), scene/kick.json and experiments/ball/ball_track/cameras.json.
One run: writes report/summary.json, report/summary.md, report/compare.png.
Several runs: per run, compare/<name>/summary.json, summary.md, compare.png; and side by side, compare/side_by_side.json, .md and runs.png.
Nothing is ever written inside an out folder.

Pixel frames: keypoints_2d and focal_length are in pixels of the image that was SENT. That image is the crop [x0,y0,x1,y1] of the video frame
enlarged by the zoom factor (index.json entry "sent" = its size; --full: the whole 1920x1080 frame, crop = [0,0,1920,1080], zoom 1). So
  frame pixel = keypoint / scale + (x0, y0), scale = sent width / crop width;  focal in frame pixels = focal / scale;
  the model's principal point is the middle of the sent image.

Every assumption about the model's output is a switch, because fal's page does not state the frames or units (see README):
  --units auto|m|cm|mm   unit of keypoints_3d and pred_cam_t (auto: guessed from the size of the skeleton)
  --conv auto|...        axis convention of keypoints_3d and whether pred_cam_t must be added; auto picks, over all images, the
                         combination whose projection with focal_length best matches the model's own keypoints_2d
Image coordinates are taken as pixels of the image we sent, principal point at its centre.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CONVS = {"opencv+t": ((1, 1, 1), True), "flipyz+t": ((1, -1, -1), True), "opencv": ((1, 1, 1), False), "flipyz": ((1, -1, -1), False)}
UNIT = {"m": 1.0, "cm": 0.01, "mm": 0.001}


# ---------------------------------------------------------------- reading the answers
def find_key(o, key):
    if isinstance(o, dict):
        if key in o: return o[key]
        for v in o.values():
            r = find_key(v, key)
            if r is not None: return r
    elif isinstance(o, list):
        for v in o:
            r = find_key(v, key)
            if r is not None: return r
    return None


def arr(p, *keys, k=None):
    for key in keys:
        v = p.get(key)
        if v is not None:
            try:
                a = np.array(v, float)
                if a.ndim == 2 and (k is None or a.shape[1] >= k): return a[:, :k] if k else a
            except (TypeError, ValueError): pass
    return None


def scale_of(e):
    """Sent pixels per frame pixel (the zoom): sent width / crop width. 1 for native crops, full frame and older indexes."""
    sent = e.get("sent")
    return float(sent[0]) / (e["crop"][2] - e["crop"][0]) if sent else 1.0


def sent_centre(e):
    sent = e.get("sent") or [e["crop"][2] - e["crop"][0], e["crop"][3] - e["crop"][1]]
    return (sent[0] / 2, sent[1] / 2)


def to_frame(k2, e):
    """Pixels of the sent image -> pixels of the 1920x1080 video frame."""
    return np.asarray(k2, float) / scale_of(e) + np.array(e["crop"][:2], float)


def to_sent(px, e):
    return (np.asarray(px, float) - np.array(e["crop"][:2], float)) * scale_of(e)


def read_person(raw, ref2d_centre, off):
    """-> dict with names, kp2d (pixels of the SENT image), kp3, t, f, or (None, reason). ref2d_centre must be in the same sent-image pixels."""
    res = raw.get("result") or {}
    people = find_key(res, "people")
    if not people:
        return None, "no person in the answer"
    names = find_key(res, "keypoint_names") or find_key(raw, "keypoint_names")
    cands = []
    for p in people:
        k2 = arr(p, "keypoints_2d", k=2); k3 = arr(p, "keypoints_3d", "pred_keypoints_3d", k=3)
        if k2 is None or k3 is None: continue
        cands.append((float(np.linalg.norm(k2.mean(0) - ref2d_centre)), p, k2, k3))
    if not cands:
        return None, "person without keypoints_2d / keypoints_3d"
    _, p, k2, k3 = min(cands, key=lambda c: c[0])
    if not names or len(names) != len(k2):
        names = C.MHR70 if len(k2) == 70 else None
        if names is None: return None, f"{len(k2)} keypoints and no keypoint_names"
        names_src = "assumed MHR70 order"
    else:
        names_src = "from the answer"
    t = p.get("pred_cam_t"); f = p.get("focal_length")
    if t is None or f is None:
        return None, "no pred_cam_t or focal_length"
    return {"names": names, "names_src": names_src, "kp2": k2, "kp3": k3, "t": np.array(t, float)[:3], "f": float(np.ravel(f)[0]),
            "n_people": len(people)}, None


def cam_frame(m, conv, unit, sent_size):
    """Model joints (16,3) in the model's own camera frame (metres) and its 16 projected pixels in the sent image."""
    sgn, add_t = CONVS[conv]
    (k3,), used = C.map_model(m["names"], [m["kp3"] * unit * np.array(sgn)])
    t = m["t"] * unit
    P = k3 + t if add_t else k3
    return P, t


def reproj(P, f, centre):
    z = np.where(P[:, 2] > 1e-3, P[:, 2], np.nan)
    return np.stack([f * P[:, 0] / z + centre[0], f * P[:, 1] / z + centre[1]], 1)


# ---------------------------------------------------------------- geometry
def procrustes(A, B, scale=True):
    """Best similarity (no reflection) taking B onto A; both centred. -> aligned B."""
    A0, B0 = A - A.mean(0), B - B.mean(0)
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
    Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (B0 ** 2).sum() if scale else 1.0
    return s * B0 @ Rm + A.mean(0)


def mean_err(A, B):
    return float(np.linalg.norm(A - B, axis=1).mean())


def bone_len(J, pair):
    return float(np.linalg.norm(J[C.IDX[pair[0]]] - J[C.IDX[pair[1]]]))


def height_of(J):
    return float(np.linalg.norm(J[C.IDX["head"]] - (J[C.IDX["left_ankle"]] + J[C.IDX["right_ankle"]]) / 2))


def stats(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if not len(v): return {"n": 0}
    return {"n": int(len(v)), "mean": round(float(v.mean()), 3), "median": round(float(np.median(v)), 3),
            "p90": round(float(np.percentile(v, 90)), 3), "max": round(float(v.max()), 3)}


# ---------------------------------------------------------------- per image
def prepare(index, out, ref, views):
    items, skipped = [], []
    for e in index["entries"]:
        f = out / "raw" / f"{e['id']}.json"
        if not f.exists():
            continue
        raw = json.loads(f.read_text())
        if not raw.get("ok"):
            skipped.append({"id": e["id"], "why": "call failed"}); continue
        cam = views[e["view"]][str(e["offset"])]["camera"]
        J = np.array([ref[e["offset"]][n] for n in C.OURS])
        ref2 = np.array([C.project(cam, x) for x in J])
        m, why = read_person(raw, to_sent(ref2.mean(0), e), e["offset"])   # several people: nearest to our body, compared in sent-image pixels
        if m is None:
            skipped.append({"id": e["id"], "why": why}); continue
        items.append({"e": e, "cam": cam, "J": J, "ref2": ref2, "m": m, "ph": C.phase(ref[e["offset"]])})
    return items, skipped


def choose_convention(items, conv_arg, units_arg):
    # unit: from the 3D size of the skeleton (a person is ~1-2 m tall, or 100-200 cm, or 1000-2000 mm)
    spans = []
    for it in items:
        (k3,), _ = C.map_model(it["m"]["names"], [it["m"]["kp3"]])
        spans.append(np.nanmax(np.linalg.norm(k3[:, None] - k3[None], axis=2)))
    med = float(np.median(spans))
    unit_name = units_arg if units_arg != "auto" else ("m" if med < 10 else "cm" if med < 600 else "mm")
    unit = UNIT[unit_name]
    scores = {}
    for conv in CONVS:
        errs = []
        for it in items:
            m = it["m"]
            P, _ = cam_frame(m, conv, unit, None)
            (k2,), _ = C.map_model(m["names"], [m["kp2"]])
            errs.append(np.nanmedian(np.linalg.norm(reproj(P, m["f"], sent_centre(it["e"])) - k2, axis=1)))
        scores[conv] = float(np.nanmedian(errs))
    conv = conv_arg if conv_arg != "auto" else min(scores, key=lambda c: (np.nan_to_num(scores[c], nan=1e9)))
    return conv, unit_name, unit, scores, med


def per_image(it, conv, unit, href):
    e, cam, J, ref2, m = it["e"], it["cam"], it["J"], it["ref2"], it["m"]
    x0, y0, x1, y1 = e["crop"]; centre = sent_centre(e); sc = scale_of(e)
    f_frame = m["f"] / sc          # model focal in frame pixels (it is in sent-image pixels)
    R = np.array(cam["rotation"]); pos = np.array(cam["position"])
    hipJ = (J[C.IDX["left_hip"]] + J[C.IDX["right_hip"]]) / 2
    depth = C.cam_z(cam, hipJ); height_px = cam["focal"] * href / depth
    row = {"id": e["id"], "view": e["view"], "offset": e["offset"], "phase": it["ph"], "height_px": round(height_px, 1)}
    P, t = cam_frame(m, conv, unit, None)
    (k2,), used = C.map_model(m["names"], [m["kp2"]])
    if np.isnan(P).any() or np.isnan(k2).any():
        row["error"] = "some of our 16 joints have no model counterpart"; return row, None
    # (a) 2D, in full-frame pixels
    mod2 = to_frame(k2, e)
    d2 = np.linalg.norm(mod2 - ref2, axis=1)
    row["a_2d_px_mean"] = round(float(d2.mean()), 2); row["a_2d_pct_height"] = round(100 * float(d2.mean()) / height_px, 2)
    row["a_2d_px_per_joint"] = {n: round(float(d2[i]), 1) for i, n in enumerate(C.OURS)}
    # (b) pose in world axes, centred at the hip midpoint
    Pc = P - (P[C.IDX["left_hip"]] + P[C.IDX["right_hip"]]) / 2
    T = C.tilt(cam, ((x0 + x1) / 2, (y0 + y1) / 2))    # model camera axes -> ours (small: the crop centre is off our optical axis)
    Bw = Pc @ T.T @ R     # row-wise R.T @ T @ p: the model's camera-frame joints turned into world axes with OUR rotation (and the tilt)
    A = J - hipJ
    row["b_mpjpe_cm"] = round(100 * mean_err(A, Bw), 2)
    s = float((A * Bw).sum() / (Bw * Bw).sum())
    row["b_mpjpe_scaled_cm"] = round(100 * mean_err(A, s * Bw), 2); row["b_best_scale"] = round(s, 3)
    row["b_pa_mpjpe_cm"] = round(100 * mean_err(A - A.mean(0), procrustes(A - A.mean(0), Bw - Bw.mean(0))), 2)
    # (c) size
    for nm, prs in C.BONES.items():
        ours = np.mean([bone_len(J, p) for p in prs]); mod = np.mean([bone_len(P, p) for p in prs])
        row[f"c_{nm}_ratio"] = round(mod / ours, 3) if ours > 0.02 else None
    row["c_height_ours_m"] = round(height_of(J), 3); row["c_height_model_m"] = round(height_of(P), 3)
    row["c_height_ratio"] = round(height_of(P) / height_of(J), 3)
    # (d) placement: the model's hip pixel (full frame) -> ray through our camera; depth from the focal ratio (same pixel size)
    hip_model = (P[C.IDX["left_hip"]] + P[C.IDX["right_hip"]]) / 2
    hip_px = to_frame(reproj(hip_model[None], m["f"], centre)[0], e)
    d = C.unproject_dir(cam, hip_px)
    dist = float(np.linalg.norm(hip_model)) * cam["focal"] / f_frame      # same pixel size: range scales with the focal ratio
    place = pos + d * dist
    los = (hipJ - pos) / np.linalg.norm(hipJ - pos)
    delta = place - hipJ; along = float(delta @ los); across = float(np.linalg.norm(delta - along * los))
    row["d_along_m"] = round(along, 2); row["d_across_m"] = round(across, 2)
    row["d_hip_height_model_m"] = round(float(place[2]), 3); row["d_hip_height_ours_m"] = round(float(hipJ[2]), 3)
    # (e) left/right swaps, judged on the best-scaled pose
    def swapped(names):
        ii = [C.IDX[n] for n in names]; L, Rr = ii[0::2], ii[1::2]
        straight = sum(np.linalg.norm(A[a] - s * Bw[a]) + np.linalg.norm(A[b] - s * Bw[b]) for a, b in zip(L, Rr))
        cross = sum(np.linalg.norm(A[a] - s * Bw[b]) + np.linalg.norm(A[b] - s * Bw[a]) for a, b in zip(L, Rr))
        return bool(cross < straight)
    row["e_legs_swapped"] = swapped(C.LEGS); row["e_arms_swapped"] = swapped(C.ARMS)
    # for (f): kicking (right) toe in the world through the placement above
    toe = place + (P[C.IDX["right_toe"]] - hip_model) @ T.T @ R
    keep = {"A": A, "Bw": Bw, "mod2": mod2, "place": place, "toe_world": toe, "toe_ref": J[C.IDX["right_toe"]], "hip_ref": hipJ}
    return row, keep


def kick_speed(rows, keeps, lo=-6, hi=6):
    out = {}
    for view in sorted({r["view"] for r in rows}):
        ids = sorted((r["offset"], r["id"]) for r in rows if r["view"] == view and lo <= r["offset"] <= hi and r["id"] in keeps)
        sp_m, sp_o = [], []
        for (o1, i1), (o2, i2) in zip(ids, ids[1:]):
            dt = (o2 - o1) / C.FPS
            if o2 - o1 > 4: continue
            sp_m.append(float(np.linalg.norm(keeps[i2]["toe_world"] - keeps[i1]["toe_world"]) / dt))
            sp_o.append(float(np.linalg.norm(keeps[i2]["toe_ref"] - keeps[i1]["toe_ref"]) / dt))
        out[view] = {"window_offsets": [lo, hi], "pairs": len(sp_m), "model_peak_ms": round(max(sp_m), 1) if sp_m else None,
                     "ours_peak_ms": round(max(sp_o), 1) if sp_o else None,
                     "model_mean_ms": round(float(np.mean(sp_m)), 1) if sp_m else None,
                     "ours_mean_ms": round(float(np.mean(sp_o)), 1) if sp_o else None,
                     "note": "needs images at most 4 frames apart; the default 20-instant run has none, use --offsets -8:8 to get this" if not sp_m else ""}
    return out


# ---------------------------------------------------------------- report
KEYS = ["a_2d_px_mean", "a_2d_pct_height", "b_mpjpe_cm", "b_mpjpe_scaled_cm", "b_pa_mpjpe_cm", "c_height_ratio", "d_along_m", "d_across_m"]


def aggregate(rows):
    g = {}
    for label, sel in [("all", lambda r: True)] + [(p, (lambda p: lambda r: r["phase"] == p)(p)) for p in ("upright", "airborne_inverted", "ground")]:
        rs = [r for r in rows if "error" not in r and sel(r)]
        d = {"images": len(rs), "legs_swapped": sum(r["e_legs_swapped"] for r in rs), "arms_swapped": sum(r["e_arms_swapped"] for r in rs)}
        for k in KEYS:
            vals = [abs(r[k]) if k == "d_along_m" else r[k] for r in rs]
            d[k] = stats(vals)
        d["hip_height_abs_err_m"] = stats([abs(r["d_hip_height_model_m"] - r["d_hip_height_ours_m"]) for r in rs])
        d["best_scale"] = stats([r["b_best_scale"] for r in rs])
        d["bone_ratio_median"] = {nm: (round(float(np.median([r[f"c_{nm}_ratio"] for r in rs if r.get(f"c_{nm}_ratio")])), 3) if any(r.get(f"c_{nm}_ratio") for r in rs) else None) for nm in C.BONES}
        g[label] = d
    return g


def write_md(path, S):
    a = S["aggregate"]; L = []
    def line(k, unit, nm):
        return f"- {nm}: " + "; ".join(f"{ph.replace('_', ' ')} {a[ph][k].get('median', 'n/a')} {unit} (mean {a[ph][k].get('mean', 'n/a')}, n={a[ph][k].get('n', 0)})" for ph in ("all", "upright", "airborne_inverted", "ground"))
    L += ["# SAM 3D Body (one image) against our multi-camera body", "",
          f"{S['n_images']} images compared ({S['n_skipped']} skipped). Medians, with means in brackets, split by what he is doing. "
          f"Assumptions used: units {S['assumed']['units']}, axis convention {S['assumed']['convention']} (reprojection check scores: {S['assumed']['convention_scores']}).", "",
          "## 1. Where the joints land in the picture", line("a_2d_px_mean", "px", "mean joint distance"), line("a_2d_pct_height", "% of his height", "same, as a share of his height"), "",
          "## 2. The pose itself (turned into world axes with our camera, centred on the hips)", line("b_mpjpe_cm", "cm", "mean joint error"),
          line("b_mpjpe_scaled_cm", "cm", "after the best single scale factor"), line("b_pa_mpjpe_cm", "cm", "after full alignment (PA-MPJPE)"), "",
          "## 3. Size", f"- Overall height, model / ours: median {a['all']['c_height_ratio'].get('median', 'n/a')}. Median bone ratios (model / ours): "
          + ", ".join(f"{k} {v}" for k, v in a["all"]["bone_ratio_median"].items()), "",
          "## 4. Placement (the model's own camera translation and focal, put through our camera)",
          line("d_along_m", "m", "error along the line of sight (absolute)"), line("d_across_m", "m", "error across it"),
          f"- Hip height error: median {a['all']['hip_height_abs_err_m'].get('median', 'n/a')} m.", "",
          "## 5. Left and right",
          "- Frames where the model's legs are swapped relative to ours: " + ", ".join(f"{ph.replace('_', ' ')} {a[ph]['legs_swapped']}/{a[ph]['images']}" for ph in ("all", "upright", "airborne_inverted", "ground")),
          "- Arms: " + ", ".join(f"{ph.replace('_', ' ')} {a[ph]['arms_swapped']}/{a[ph]['images']}" for ph in ("all", "upright", "airborne_inverted", "ground")), "",
          "## 6. Numbers a user would care about"]
    for v, d in S["kick_foot_speed"].items():
        L.append(f"- Kicking-foot speed near contact, {v} view: " + (f"model peak {d['model_peak_ms']} m/s (mean {d['model_mean_ms']}), ours peak {d['ours_peak_ms']} m/s (mean {d['ours_mean_ms']}) over {d['pairs']} frame pairs." if d["pairs"] else d["note"]))
    L += [f"- Hip height over time: see the per-frame table in summary.json (d_hip_height_model_m against d_hip_height_ours_m); median absolute error {a['all']['hip_height_abs_err_m'].get('median', 'n/a')} m.", "",
          "## Reading this", "Our body is itself an estimate (sd values in scene/kick.json, a few cm to ~30 cm), so these are distances to a reference, not to the truth. "
          "Pose numbers use OUR camera rotation to orient the model's skeleton, after a small tilt that points the model's axis at the middle of the crop (no roll is assumed). "
          "Placement assumes pixel size matches, i.e. range = model range x our focal / model focal.", ""]
    path.write_text("\n".join(L))


def figure(path, rows, items_by_id, keeps, n_moments=8):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    ok = [r for r in rows if "error" not in r]
    if not ok: return
    first = ok[0]["view"]; cand = sorted([r for r in ok if r["view"] == first], key=lambda r: r["offset"])
    pick = [cand[int(round(i))] for i in np.linspace(0, len(cand) - 1, min(n_moments, len(cand)))]
    fig = plt.figure(figsize=(20, 13)); gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.7])
    for k, r in enumerate(pick):
        ax = fig.add_subplot(gs[k // 4, k % 4]); it = items_by_id[r["id"]]; e = it["e"]
        img = cv2.cvtColor(cv2.imread(str(Path(e["_out"]) / "crops" / f"{e['id']}.jpg")), cv2.COLOR_BGR2RGB)
        x0, y0 = e["crop"][:2]; ax.imshow(img, extent=(x0, e["crop"][2], e["crop"][3], y0))
        mod2 = keeps[r["id"]]["mod2"]
        for a, b in C.SKEL:
            ia, ib = C.IDX[a], C.IDX[b]
            ax.plot(*zip(it["ref2"][ia], it["ref2"][ib]), color="#2ecc71", lw=2)
            ax.plot(*zip(mod2[ia], mod2[ib]), color="#e74c3c", lw=2)
        lo, hi = it["ref2"].min(0), it["ref2"].max(0); c = (lo + hi) / 2; s = max(hi - lo) * 0.85 + 20
        ax.set_xlim(c[0] - s, c[0] + s); ax.set_ylim(c[1] + s, c[1] - s); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{r['view']} offset {r['offset']:+d} ({r['phase'].replace('_', ' ')})\n2D {r['a_2d_pct_height']}% of height, PA-MPJPE {r['b_pa_mpjpe_cm']} cm"
                     + ("  LEGS SWAPPED" if r["e_legs_swapped"] else ""), fontsize=10)
    ax = fig.add_subplot(gs[2, :2])
    for v, mk in zip(sorted({r["view"] for r in ok}), "os^"):
        rs = sorted([r for r in ok if r["view"] == v], key=lambda r: r["offset"])
        ax.plot([r["offset"] for r in rs], [r["b_pa_mpjpe_cm"] for r in rs], mk + "-", label=f"{v}: PA-MPJPE (cm)")
        ax.plot([r["offset"] for r in rs], [r["b_mpjpe_cm"] for r in rs], mk + ":", alpha=0.6, label=f"{v}: MPJPE (cm)")
    ax.set_xlabel("frames from ball contact"); ax.set_ylabel("cm"); ax.set_title("3D pose error by frame (green = ours, red = model, in the pictures)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    ax = fig.add_subplot(gs[2, 2:])
    for v, mk in zip(sorted({r["view"] for r in ok}), "os^"):
        rs = sorted([r for r in ok if r["view"] == v], key=lambda r: r["offset"])
        ax.plot([r["offset"] for r in rs], [r["a_2d_pct_height"] for r in rs], mk + "-", label=f"{v}: 2D error (% of height)")
        ax.plot([r["offset"] for r in rs], [abs(r["d_along_m"]) for r in rs], mk + ":", alpha=0.6, label=f"{v}: depth error (m)")
    ax.set_xlabel("frames from ball contact"); ax.set_title("2D error and placement error by frame"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def analyse(out, units="auto", conv_arg="auto"):
    """One out folder -> (summary S, rows, items by id, keeps)."""
    index = json.loads((out / "index.json").read_text())
    ref, views = C.load_reference(), C.load_views()
    items, skipped = prepare(index, out, ref, views)
    if not items:
        raise SystemExit("no usable answers in " + str(out / "raw"))
    # his standing height, from the upright reference frames: head to mid-ankle
    href = float(np.median([height_of(np.array([ref[o][n] for n in C.OURS])) for o in ref if C.phase(ref[o]) == "upright"]))
    conv, unit_name, unit, scores, span = choose_convention(items, conv_arg, units)
    rows, keeps, by_id = [], {}, {}
    for it in items:
        it["e"]["_out"] = str(out)
        row, keep = per_image(it, conv, unit, href)
        rows.append(row); by_id[row["id"]] = it
        if keep is not None: keeps[row["id"]] = keep
        if "error" in row: skipped.append({"id": row["id"], "why": row["error"]})
    S = {"out": str(out), "zoom": index.get("zoom", 1.0), "full": bool(index.get("full", False)),
         "n_images": len([r for r in rows if "error" not in r]), "n_skipped": len(skipped), "skipped": skipped,
         "assumed": {"units": unit_name, "convention": conv, "convention_scores": {k: round(v, 1) for k, v in scores.items()},
                     "skeleton_span": round(span, 2), "keypoint_names": sorted({it["m"]["names_src"] for it in items}),
                     "reference_height_m": round(href, 3)},
         "aggregate": aggregate(rows), "kick_foot_speed": kick_speed(rows, keeps), "frames": rows}
    return S, rows, by_id, keeps


def write_one(rep, S, rows, by_id, keeps, figure_on=True):
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "summary.json").write_text(json.dumps(S, indent=1))
    write_md(rep / "summary.md", S)
    if figure_on:
        figure(rep / "compare.png", rows, by_id, keeps)


# ---------------------------------------------------------------- several runs side by side
PHASES = ("all", "upright", "airborne_inverted", "ground")
HEAD = [("a_2d_pct_height", "2D error, % of height (median)", "med"), ("a_2d_px_mean", "2D error, px (median)", "med"),
        ("b_mpjpe_cm", "3D joint error, cm (median)", "med"), ("b_pa_mpjpe_cm", "3D joint error after full alignment, cm (median)", "med"),
        ("d_along_m", "depth error |along|, m (median)", "med"), ("d_across_m", "across-line error, m (median)", "med"),
        ("c_height_ratio", "height ratio model/ours (median)", "med")]


def headline(S):
    out = {}
    for ph in PHASES:
        g = S["aggregate"][ph]
        d = {"images": g["images"], "legs_swapped": g["legs_swapped"], "arms_swapped": g["arms_swapped"]}
        for k, _, _ in HEAD:
            d[k] = g[k].get("median")
        out[ph] = d
    return out


def side_by_side(summaries):
    """summaries: {name: S} -> {"runs": {name: info}, "table": {phase: {metric: {name: value}}}}"""
    runs = {n: {"out": S["out"], "zoom": S["zoom"], "full": S["full"], "images": S["n_images"], "skipped": S["n_skipped"],
                "units": S["assumed"]["units"], "convention": S["assumed"]["convention"]} for n, S in summaries.items()}
    H = {n: headline(S) for n, S in summaries.items()}
    table = {ph: {k: {n: H[n][ph][k] for n in H} for k in ["images"] + [k for k, _, _ in HEAD] + ["legs_swapped", "arms_swapped"]} for ph in PHASES}
    return {"runs": runs, "table": table}


def write_side_md(path, SB):
    names = list(SB["runs"]); L = ["# SAM 3D Body: runs side by side", "",
         "Each cell is the median over the images of that phase (counts for images and swaps). Same 40 frames, different way of sending them.", "",
         "| run | folder | zoom | full frame | images answered | skipped | units | axis convention |", "|---|---|---|---|---|---|---|---|"]
    for n, r in SB["runs"].items():
        L.append(f"| {n} | {r['out']} | {r['zoom']:g} | {'yes' if r['full'] else 'no'} | {r['images']} | {r['skipped']} | {r['units']} | {r['convention']} |")
    labels = {k: t for k, t, _ in HEAD}
    for ph in PHASES:
        L += ["", f"## {ph.replace('_', ' ')}", "", "| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        T = SB["table"][ph]
        L.append("| images | " + " | ".join(str(T["images"][n]) for n in names) + " |")
        for k, _, _ in HEAD:
            L.append(f"| {labels[k]} | " + " | ".join("n/a" if T[k][n] is None else f"{T[k][n]:g}" for n in names) + " |")
        n_img = T["images"]
        L.append("| legs swapped | " + " | ".join(f"{T['legs_swapped'][n]}/{n_img[n]}" for n in names) + " |")
        L.append("| arms swapped | " + " | ".join(f"{T['arms_swapped'][n]}/{n_img[n]}" for n in names) + " |")
    L += ["", "Reference = our multi-camera body (itself an estimate). See each run's own summary.md for the full breakdown.", ""]
    path.write_text("\n".join(L))


def figure_runs(path, SB, summaries):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(summaries); cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    metrics = [("a_2d_pct_height", "2D error (% of height)"), ("b_mpjpe_cm", "3D joint error (cm)"), ("b_pa_mpjpe_cm", "3D error after alignment (cm)"),
               ("d_along_m", "depth error |along| (m)"), ("d_across_m", "across-line error (m)")]
    fig, axs = plt.subplots(2, 3, figsize=(18, 9)); axs = axs.ravel()
    w = 0.8 / len(names)
    for ax, (k, title) in zip(axs, metrics):
        for i, n in enumerate(names):
            vals = [SB["table"][ph][k][n] or 0 for ph in PHASES]
            bars = ax.bar(np.arange(len(PHASES)) + i * w - 0.4 + w / 2, vals, w, label=n, color=cols[i % len(cols)])
            for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(PHASES))); ax.set_xticklabels([f"{ph.replace('_', ' ')}\n(n={SB['table'][ph]['images'][names[0]]})" for ph in PHASES], fontsize=8)
        ax.set_title(title + ", median"); ax.grid(alpha=.3, axis="y")
    axs[0].legend(fontsize=8)
    ax = axs[5]
    for i, n in enumerate(names):
        for v, mk in zip(sorted({r["view"] for r in summaries[n]["frames"]}), "os^"):
            rs = sorted([r for r in summaries[n]["frames"] if "error" not in r and r["view"] == v], key=lambda r: r["offset"])
            ax.plot([r["offset"] for r in rs], [r["a_2d_pct_height"] for r in rs], mk + "-", ms=4, color=cols[i % len(cols)], alpha=.8, label=f"{n} {v}")
    ax.set_xlabel("frames from ball contact"); ax.set_ylabel("2D error, % of height"); ax.set_title("2D error by frame"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
    fig.suptitle("SAM 3D Body against our multi-camera body: " + " vs ".join(names)); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def parse_runs(a):
    runs = []
    for spec in a.runs or []:
        name, _, d = spec.partition("=")
        if not d: name, d = Path(spec).name, spec
        runs.append((name, d))
    for d in a.out or []:
        runs.append((Path(d).name, d))
    if not runs:
        runs = [("out", str(C.HERE / "out"))]
    names = [n for n, _ in runs]
    if len(set(names)) != len(names):
        raise SystemExit(f"run names must differ: {names}")
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", action="append", help="an out folder (repeat for several runs; default experiments/body/baseline/sam3d/out)")
    ap.add_argument("--runs", nargs="+", metavar="NAME=DIR", help="named out folders")
    ap.add_argument("--report", default=None, help="one run: default experiments/body/baseline/sam3d/report; several: experiments/body/baseline/sam3d/compare")
    ap.add_argument("--units", default="auto", choices=["auto", "m", "cm", "mm"])
    ap.add_argument("--conv", default="auto", choices=["auto"] + list(CONVS))
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)
    runs = parse_runs(a)
    if len(runs) == 1:
        rep = Path(a.report or C.HERE / "report")
        S, rows, by_id, keeps = analyse(Path(runs[0][1]), a.units, a.conv)
        write_one(rep, S, rows, by_id, keeps, not a.no_figure)
        print(f"{S['n_images']} images compared, {S['n_skipped']} skipped; convention {S['assumed']['convention']}, units {S['assumed']['units']}; report in {rep}")
        return S
    rep = Path(a.report or C.HERE / "compare"); rep.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, d in runs:
        S, rows, by_id, keeps = analyse(Path(d), a.units, a.conv)
        write_one(rep / name, S, rows, by_id, keeps, not a.no_figure)
        summaries[name] = S
        print(f"[{name}] {S['n_images']} images compared, {S['n_skipped']} skipped; convention {S['assumed']['convention']}, units {S['assumed']['units']}")
    SB = side_by_side(summaries)
    (rep / "side_by_side.json").write_text(json.dumps(SB, indent=1)); write_side_md(rep / "side_by_side.md", SB)
    if not a.no_figure:
        figure_runs(rep / "runs.png", SB, summaries)
    print((rep / "side_by_side.md").read_text())
    print(f"side by side in {rep}")
    return {"runs": summaries, "side_by_side": SB}


if __name__ == "__main__":
    main()
