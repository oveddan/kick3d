"""Player boxes for the late batch. live/side/front: the hand-set +12 box followed forward by template matching (camera motion removed with the per-frame cameras of
experiments/ball/ball_track/cameras.json). Because other dark-kit players run in to celebrate, the result MUST be checked by eye on late/boxes_sheet.jpg and corrected in
late/players_late_manual.json {view: {moment: [x, y, side]}} (a manual box wins). low: no tracker (he is large and partly out of shot), manual boxes only.
Writes late/players_late.json and late/boxes_sheet.jpg (live, side, front crops; low full frames)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[3] / "pipeline"))
from seqcommon import load_players
import cameras as C
from pitchcam.ptz import transfer
HALF = {"live": 40, "side": 40, "front": 70, "low": 90}; SEARCH = {"live": 70, "side": 70, "front": 110, "low": 130}; SIDE = {"live": 300, "side": 280, "front": 340, "low": 600}


def main():
    mom = json.load(open(HERE / "moments.json")); bc = json.load(open(HERE.parents[3] / "experiments/ball/ball_track/cameras.json"))["views"]; base = load_players()
    manual = json.load(open(HERE / "players_late_manual.json")) if (HERE / "players_late_manual.json").exists() else {}
    out = {}; rows = []
    for v in ("live", "side", "front", "low"):
        out[v] = {}; ws = sorted(int(w) for w in mom[v])
        if True:
            x, y, s = base[v]["12"]; c = np.array([x + s / 2, y + s / 2], float)
            if v == "low":   # the +12 box of low is a whole-frame square: start from where the fitted skeleton (scene/kick.json, read only) is at +12 in the low picture
                kj = json.load(open(HERE.parents[3] / "scene/kick.json")); f12 = [f for f in kj["frames"] if f["offset"] == 12][0]
                pts = np.array([j["xyz"] for j in f12["joints"].values() if j]); c = C.cam_from_json(bc["low"]["12"]["camera"]).project(pts).mean(0)
                print("low +12 centre from the fitted skeleton:", c.round(0))
            h = HALF[v]; img = cv2.imread(str(HERE.parent / "frames" / f"{v}_+12.png"))
            tpl = img[int(c[1]) - h:int(c[1]) + h, int(c[0]) - h:int(c[0]) + h].copy(); prev = C.cam_from_json(bc[v]["12"]["camera"])
            for w in ws:
                cur = C.cam_from_json(bc[v][str(mom[v][str(w)]["view_frame_offset"])]["camera"]); pred = transfer(prev, cur, c[None])[0]; im = cv2.imread(str(HERE / "frames" / f"{v}_{w:+d}.png")); r = SEARCH[v]
                x0, y0 = max(int(pred[0]) - h - r, 0), max(int(pred[1]) - h - r, 0); win = im[y0:y0 + 2 * h + 2 * r, x0:x0 + 2 * h + 2 * r]
                if win.shape[0] < 2 * h + 1 or win.shape[1] < 2 * h + 1: c = pred; sc = -1.0
                else:
                    res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED); _, sc, _, loc = cv2.minMaxLoc(res); c = np.array([x0 + loc[0] + h, y0 + loc[1] + h], float)
                    cx, cy = int(np.clip(c[0], h, 1920 - h)), int(np.clip(c[1], h, 1080 - h)); tpl = im[cy - h:cy + h, cx - h:cx + h].copy()
                prev = cur; sd = SIDE[v]; out[v][str(w)] = [int(np.clip(c[0] - sd / 2, 0, 1920 - sd)), int(np.clip(c[1] - sd / 2, 0, 1080 - sd)), sd]; print(v, w, "match", round(float(sc), 2))
        for w, b in manual.get(v, {}).items(): out[v][w] = b
        row = []
        for w in ws:
            im = cv2.imread(str(HERE / "frames" / f"{v}_{w:+d}.png"))
            if str(w) in out[v]: x, y, sd = out[v][str(w)]; t = cv2.resize(im[y:y + sd, x:x + sd], (150, 150))
            else: t = cv2.resize(im, (150 * 16 // 9, 150))[:, :150 * 16 // 9]; t = cv2.resize(im, (267, 150))
            cv2.putText(t, f"{v}{w:+d}", (3, 12), 0, 0.4, (0, 255, 255), 1); row.append(t)
        rows.append(np.hstack(row))
    # sheet 2 (the one to look at): every second moment, crops for live, side, front (while in shot) and low
    sel = lambda v, ws: [w for w in ws if str(w) in out[v]][:9]; r2 = []
    for v, ws in (("live", [15, 21, 27, 33, 45, 57, 69, 81, 93]), ("side", [15, 21, 27, 33, 45, 57, 69, 81, 93]), ("front", [15, 21, 27, 33, 39, 45, 51, 57, 63]), ("low", [15, 21, 27, 33, 45, 57, 69, 81, 93])):
        row = []
        for w in ws:
            if str(w) not in out[v]: row.append(np.zeros((200, 200, 3), np.uint8)); continue
            x, y, sd = out[v][str(w)]; t = cv2.resize(cv2.imread(str(HERE / "frames" / f"{v}_{w:+d}.png"))[y:y + sd, x:x + sd], (200, 200)); cv2.putText(t, f"{v}{w:+d}", (3, 12), 0, 0.4, (0, 255, 255), 1); row.append(t)
        r2.append(np.hstack(row))
    cv2.imwrite(str(HERE / "boxes_sheet2.jpg"), np.vstack(r2), [cv2.IMWRITE_JPEG_QUALITY, 85])
    W = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rows]
    (HERE / "players_late.json").write_text(json.dumps(out, indent=1)); cv2.imwrite(str(HERE / "boxes_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
