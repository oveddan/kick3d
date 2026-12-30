"""Which of the segmented players is Ronaldo? Follow him through each shot from one point at contact. Offline: reads seg/*.json and the video.

    uv run -q python pipeline/ronaldo/auto/track.py

Seed: his hip marked by eye at the contact frame (pipeline/ronaldo/marks.json), one point per shot. In live play a defender stands in front of that very
point, so among the outlines at or near it the one in Real's teal kit is taken. No 3D body is used anywhere.
Following, forwards and backwards from there: his last outline is moved by the camera's own turn and zoom plus his recent drift, and the outline
in the next frame that best matches it (overlap, distance, size, kit colour) is him. A frame is marked uncertain when
  runner_up      another outline matches almost as well          low_overlap   the best one overlaps the prediction poorly
  size_jump      his area changed by more than 1.8 times         kit           the outline is hardly teal (it may be, or include, an opponent)
  split          more teal outlines touch the prediction (he may be cut into pieces, or a team-mate overlaps)
  way_back       following back from the far end to contact picks somebody else in this frame
  after_gap      he was lost in the frame before
If nothing matches, the frame is "lost" and gets no crop.

Writes crops/<id>.jpg (native pixels, square, at least 256 px) and <id>_mask.png, index.json (the entry format of run_sam3d.py plus time and
flags), track_<shot>.jpg (crop | outline drawn on it) and track_report.json.
"""
import argparse
import json
import sys

import cv2
import numpy as np

import lib as L

PAD = 0.35


def teal(img):
    """Pixels of Real's teal kit. Limits measured on this clip: his shirt passes 90-100 % (about 40 % where blurred or half hidden), Juventus' black panels about 10 %."""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(h, (90, 110, 50), (120, 255, 255)) > 0


def read_instances(rec, img):
    """Cached outlines -> list of dicts in full-frame pixels; near-identical ones merged (highest confidence kept)."""
    out, tl = [], teal(img)
    for k, i in sorted(enumerate(rec["instances"]), key=lambda x: -x[1]["confidence"]):
        m = np.zeros((L.H, L.W), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(p, float) + rec["region"][:2]).astype(np.int32) for p in i["polygons"]], 1)
        m = m > 0; area = int(m.sum())
        if area < 60:
            continue
        if any((m & o["m"]).sum() / (m | o["m"]).sum() > 0.8 for o in out):
            continue
        ys, xs = np.nonzero(m)
        out.append({"k": k, "conf": i["confidence"], "m": m, "area": area, "c": np.array([xs.mean(), ys.mean()]), "teal": float(tl[m].mean()),
                    "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    return out


def dist_to(m, p):
    x, y = int(np.clip(p[0], 0, L.W - 1)), int(np.clip(p[1], 0, L.H - 1))
    return float(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)[y, x])


def pick_seed(inst, p):
    """Nearest teal outline within 60 px of the marked hip -> (index, note)."""
    c = [(dist_to(i["m"], p), n) for n, i in enumerate(inst)]
    on = [n for d, n in c if d == 0]
    kit = sorted((d, -inst[n]["conf"], n) for d, n in c if d <= 60 and inst[n]["teal"] >= 0.25)
    if not kit:
        return None, "no teal outline within 60 px of the marked hip"
    d, _, n = kit[0]
    note = f"teal outline {d:.0f} px from the marked hip"
    if on and n not in on:
        note += "; the point itself is on somebody else, who is in front of him"
    if len(kit) > 1:
        note += f"; {len(kit) - 1} more teal outline(s) within {kit[1][0]:.0f} px"
    return n, note


def warp(m, cam_a, cam_b, drift):
    """His outline as it would lie in frame b if he only drifted."""
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    src = np.array([[x0, y0], [x1 + 1, y0], [x1 + 1, y1 + 1], [x0, y1 + 1]], np.float32)
    A = cv2.getPerspectiveTransform(src, (L.carry(cam_a, cam_b, src) + drift).astype(np.float32))
    return cv2.warpPerspective(m.astype(np.uint8), A, (L.W, L.H), flags=cv2.INTER_NEAREST) > 0


def follow(frames, inst, cams, start, first):
    """From outline `first` in frames[0] along frames -> {frame: (index or None, cost margin, flags)}."""
    out = {start: (first, None, [])}
    cur, f0, drift, lost, ref_teal = inst[start][first], start, np.zeros(2), 0, inst[start][first]["teal"]
    for f in frames[1:]:
        ca, cb = (cams.get(x, {}).get("camera") for x in (f0, f))
        steps = abs(f - f0); pred = warp(cur["m"], ca, cb, drift * steps)
        if not pred.any():
            out[f] = (None, None, ["lost"]); continue
        pc = L.carry(ca, cb, cur["c"])[0] + drift * steps
        size, parea = np.sqrt(pred.sum()), pred.sum()
        cost = []
        for n, i in enumerate(inst[f]):
            iou = (pred & i["m"]).sum() / (pred | i["m"]).sum()
            d = np.linalg.norm(i["c"] - pc) / size
            if d > 1.0 + 0.3 * lost and iou < 0.05:
                continue
            cost.append((float((1 - iou) + 0.7 * min(d, 2) + 0.4 * abs(np.log(i["area"] / parea)) + 1.5 * abs(i["teal"] - ref_teal)), n, float(iou)))
        cost.sort()
        if not cost or cost[0][0] > 3.0:
            out[f] = (None, None, ["lost"]); lost += 1; continue
        c, n, iou = cost[0]; new = inst[f][n]; flags = []
        margin = cost[1][0] - c if len(cost) > 1 else None
        if margin is not None and margin < 0.35: flags.append("runner_up")
        if iou < 0.35: flags.append("low_overlap")
        if abs(np.log(new["area"] / parea)) > np.log(1.8): flags.append("size_jump")
        if new["teal"] < 0.25: flags.append("kit")
        near = cv2.dilate(pred.astype(np.uint8), np.ones((9, 9))) > 0
        if any(j != n and i["teal"] >= 0.25 and (i["m"] & near).sum() > 0.15 * i["area"] for j, i in enumerate(inst[f])): flags.append("split")
        if lost: flags.append("after_gap")
        out[f] = (n, margin, flags)
        step = (new["c"] - L.carry(ca, cb, cur["c"])[0]) / steps
        drift = 0.5 * drift + 0.5 * step
        ref_teal = 0.8 * ref_teal + 0.2 * new["teal"]
        cur, f0, lost = new, f, 0
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=str(L.HERE), help=argparse.SUPPRESS)
    root = L.Path(p.parse_args(argv).root)
    plan, cams, marks, vid = L.load(root / "plan.json"), L.cameras(), L.marks(), L.Video()
    (root / "crops").mkdir(exist_ok=True)
    entries, report, bad = [], {}, 0
    for s in L.SHOTS:
        rows, inst, seen = {}, {}, 0
        for e in (e for e in plan["frames"] if e["shot"] == s):
            f = root / "seg" / f"{e['id']}.json"
            rec = L.load(f) if f.exists() else {}
            rows[e["frame"]] = e; seen += bool(rec.get("ok"))
            inst[e["frame"]] = read_instances(rec, vid.get(e["frame"])) if rec.get("ok") else []
        c0, hip = marks[s]
        if not seen:
            print(f"{s}: no segmentation cached, skipped"); report[s] = {"skipped": "no segmentation"}; bad += 1; continue
        n0, note = pick_seed(inst.get(c0, []), hip)
        if n0 is None:
            print(f"{s}: NO SEED ({note}); shot skipped"); report[s] = {"skipped": note}; bad += 1; continue
        fs = sorted(rows); i0 = fs.index(c0); got = {}
        for part in (fs[i0:], fs[:i0 + 1][::-1]):
            fwd = follow(part, inst, cams[s], c0, n0); got.update(fwd)
            end = next((f for f in reversed(part) if fwd.get(f, (None,))[0] is not None), None)
            if end is not None and end != c0:     # the way back: does he lead to the same outlines, and to the same seed?
                back = follow(part[:part.index(end) + 1][::-1], inst, cams[s], end, fwd[end][0])
                for f in part[1:part.index(end)]:
                    if back.get(f, (None,))[0] is not None and fwd[f][0] is not None and back[f][0] != fwd[f][0]: fwd[f][2].append("way_back")
                if back.get(c0, (None,))[0] != n0: note += f"; following back from {end} does NOT return to him"
        tiles, unc, lost = [], [], []
        for f in fs:
            n, margin, flags = got[f]; e = rows[f]
            for x in (".jpg", "_mask.png"):
                (root / "crops" / f"{e['id']}{x}").unlink(missing_ok=True)       # never leave a crop from an earlier choice behind
            if n is None:
                lost.append(f); continue
            i = inst[f][n]; x0, y0, x1, y1 = i["box"]
            box = L.square((x0 + x1) / 2, (y0 + y1) / 2, int(round(min(L.H, max(256, max(x1 - x0, y1 - y0) * (1 + 2 * PAD))))))
            im = vid.get(f)[box[1]:box[3], box[0]:box[2]]; m = i["m"][box[1]:box[3], box[0]:box[2]].astype(np.uint8) * 255
            cv2.imwrite(str(root / "crops" / f"{e['id']}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92]); cv2.imwrite(str(root / "crops" / f"{e['id']}_mask.png"), m)
            side = box[2] - box[0]
            entries.append({"id": e["id"], "view": s, "shot": s, "offset": e["offset"], "frame": f, "t": e["t"], "crop": box, "person_box": [float(v) for v in i["box"]],
                            "mask_centroid": np.round(i["c"], 1).tolist(), "full": False, "zoom": 1.0, "sent": [side, side], "verdict": e["camera_verdict"],
                            "seg_conf": i["conf"], "area_px": i["area"], "teal": round(i["teal"], 3), "margin": None if margin is None else round(margin, 3),
                            "uncertain": bool(flags), "flags": flags})
            if flags: unc.append(f)
            a = cv2.resize(im, (200, 200), interpolation=cv2.INTER_AREA); b = a.copy()
            mm = cv2.resize(m, (200, 200), interpolation=cv2.INTER_NEAREST)
            cv2.drawContours(b, cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255) if flags else (0, 255, 0), 2)
            L.label(a, f"{f}"); L.label(b, f"{i['conf']:.2f}"); L.label(b, " ".join(flags), 192, (80, 160, 255)); tiles.append(np.hstack([a, b]))
        L.sheet(tiles, root / f"track_{s}.jpg", 5)
        report[s] = {"seed": note, "seed_frame": c0, "frames": len(fs), "followed": len(fs) - len(lost), "lost": lost,
                     "uncertain": {str(f): got[f][2] for f in unc}, "no_segmentation": len(fs) - seen}
        print(f"{s}: seed {note}\n    {len(fs) - len(lost)}/{len(fs)} followed; lost {lost or 'none'}; {len(unc)} uncertain" + (f": {', '.join(f'{f} ({chr(43).join(got[f][2])})' for f in unc)}" if unc else ""))
    entries.sort(key=lambda e: (L.SHOTS.index(e["shot"]), e["frame"]))
    (root / "index.json").write_text(json.dumps({"model": "fal-ai/sam-3/3d-body", "full": False, "zoom": 1.0, "pad": PAD, "entries": entries}, indent=1))
    (root / "track_report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(entries)} crops with masks; look at track_<shot>.jpg before sending them (red outline = uncertain)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
