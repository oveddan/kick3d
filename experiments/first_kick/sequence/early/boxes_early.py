"""Player boxes for the early batch (-90 .. -40, every 5 frames; live, side, front): the hand-set -36 box, followed backwards by template matching (camera motion
removed with the per-frame cameras; the template is the player's patch, refreshed every step). Writes early/players_early.json and early/boxes_sheet.jpg to LOOK at.
Manual corrections go in early/players_early_manual.json {view: {offset: [x, y, side]}} and win over the tracker."""
import json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[3] / "pipeline"))
from seqcommon import load_players
import cameras as C
from pitchcam.ptz import transfer
EARLY = tuple(range(-90, -39, 5)); HALF = {"live": 40, "side": 40, "front": 70}; SEARCH = {"live": 60, "side": 60, "front": 90}; GROW = 1.15


def main():
    base = load_players(); cam = json.load(open(HERE / "cameras_early.json"))["views"]; basecam = json.load(open(HERE.parent / "cameras.json"))["views"]
    manual = json.load(open(HERE / "players_early_manual.json")) if (HERE / "players_early_manual.json").exists() else {}
    out, rows = {}, []
    for v in ("live", "side", "front"):
        x, y, s = base[v]["-36"]; c = np.array([x + s / 2, y + s / 2], float); h = HALF[v]; img = cv2.imread(str(HERE.parent / "frames" / f"{v}_-36.png"))
        tpl = img[int(c[1]) - h:int(c[1]) + h, int(c[0]) - h:int(c[0]) + h].copy(); prev_cam = C.cam_from_json(basecam[v]["-36"]["camera"]); out[v] = {}
        for k in sorted(EARLY, reverse=True):
            cur_cam = C.cam_from_json(cam[v][str(k)]["camera"]); pred = transfer(prev_cam, cur_cam, c[None])[0]; im = cv2.imread(str(HERE / "frames" / f"{v}_{k:+d}.png"))
            r = SEARCH[v]; x0, y0 = int(pred[0]) - h - r, int(pred[1]) - h - r; x0, y0 = max(x0, 0), max(y0, 0); win = im[y0:y0 + 2 * h + 2 * r, x0:x0 + 2 * h + 2 * r]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED); _, score, _, loc = cv2.minMaxLoc(res); c = np.array([x0 + loc[0] + h, y0 + loc[1] + h], float)
            tpl = im[int(c[1]) - h:int(c[1]) + h, int(c[0]) - h:int(c[0]) + h].copy(); prev_cam = cur_cam; sd = int(round(s * GROW))
            out[v][str(k)] = [int(np.clip(c[0] - sd / 2, 0, 1920 - sd)), int(np.clip(c[1] - sd / 2, 0, 1080 - sd)), sd]; print(v, k, "match", round(float(score), 2), out[v][str(k)])
        for k, b in manual.get(v, {}).items(): out[v][k] = b
        row = []
        for k in sorted(EARLY):
            x, y, sd = out[v][str(k)]; t = cv2.resize(cv2.imread(str(HERE / "frames" / f"{v}_{k:+d}.png"))[y:y + sd, x:x + sd], (190, 190)); cv2.putText(t, f"{v}{k:+d}", (3, 12), 0, 0.4, (0, 255, 255), 1); row.append(t)
        rows.append(np.hstack(row))
    (HERE / "players_early.json").write_text(json.dumps(out, indent=1)); cv2.imwrite(str(HERE / "boxes_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])


if __name__ == "__main__":
    main()
