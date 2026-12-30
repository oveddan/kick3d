"""The two pictures. uv run python experiments/camera/autocam_rf/figs.py"""
import json
import cv2, numpy as np
import schema as S
from raw import best, seen
from rf import W, HERE
from shots import hand, frame
from draw import draw
from common import cam_of
SF, FF = "soccer-field-localization:9", "football-field-detection-f07vi:15"; R = json.loads((W / "final_solve.json").read_text())
def bar(im, t): cv2.rectangle(im, (0, 1000), (1920, 1080), (0, 0, 0), -1); cv2.putText(im, t, (20, 1056), 0, 1.35, (255, 255, 255), 3, cv2.LINE_AA); return im   # noqa: E704
def pts(clip, shot, n, mv, side="near"):
    im = frame(clip, n).copy(); m, v = mv.split(":"); P, ok = seen(hand(clip, shot)[0], S.points() if side == "near" else S.turn(S.points())); q = [x for x in best(json.loads((W / f"{m}_{v}.json").read_text())[f"{clip}_{n}"]) if x["confidence"] >= .05]
    for i in np.nonzero(ok)[0]: cv2.circle(im, tuple(P[i].astype(int).tolist()), 16, (60, 60, 255), 4)
    for x in q:
        p = (int(x["x"]), int(x["y"])); i = x["class_id"]
        if ok[i]: cv2.line(im, p, tuple(P[i].astype(int).tolist()), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(im, p, 9, (255, 255, 0), -1); t = f"{i} {S.NAME[i]} {x['confidence']:.2f}"; o = (min(max(p[0] + 12, 0), 1450), p[1] - 12); cv2.putText(im, t, o, 0, 1, (0, 0, 0), 7, cv2.LINE_AA); cv2.putText(im, t, o, 0, 1, (255, 255, 0), 2, cv2.LINE_AA)
    return bar(im, f"{clip} {shot} contact, {m} v{v}. cyan: detected, red: hand camera")
def cam(clip, shot, n, mv):
    im = frame(clip, n).copy(); draw(im, hand(clip, shot)[0], (60, 60, 255), 6); r = next(r for r in R if r["model"] == mv and r["contact"] and (r["clip"], r["shot"]) == (clip, shot))
    if r["solved"]: draw(im, cam_of(r["camera"]), (255, 255, 0), 2)
    return bar(im, f"{clip} {shot}, {mv.replace(':', ' v')}: {'accepted' if r['accepted'] else 'REFUSED'}, mean {r['vs_hand']['mean_px']:.1f} px")
(HERE / "figs").mkdir(exist_ok=True); Q = [cv2.IMWRITE_JPEG_QUALITY, 88]
cv2.imwrite(str(HERE / "figs/keypoints_ronaldo_live.jpg"), pts("ronaldo", "live", 431, SF), Q)
G = [cam("pulisic", "live", 273, SF), cam("ronaldo", "live", 431, SF), cam("pulisic", "live", 273, FF), cam("ronaldo", "high_wide", 1176, SF)]
G = [cv2.resize(g, (960, 540), interpolation=cv2.INTER_AREA) for g in G]; cv2.imwrite(str(HERE / "figs/hand_vs_roboflow.jpg"), np.vstack([np.hstack(G[:2]), np.hstack(G[2:])]), Q)
if __name__ == "__main__": cv2.imwrite(str(W / "look2.jpg"), np.vstack([cv2.resize(pts("ronaldo", "high_wide", 1176, SF, s), (1280, 720)) for s in ("near", "far")]))
