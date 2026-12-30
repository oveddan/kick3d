"""Questions 2, 4 and 5. The passer's joints in every view for 1.5 s before the pass (local ViTPose service), his feet put on the grass through
the cameras of joint.py, and one body from all camera places at the pass. Writes out/person.json and out/window.pkl {shot: {frame: camera}}."""
import json
import pickle

from shared import OUT, np, video, cv2
import body3d
import joints as pose
import ptz_track as track
import sequence
from cameras import PASS

# round him in the pass picture, by eye
BOX = {0: (1515, 500, 1590, 618), 2: (1516, 266, 1568, 352), 3: (1045, 266, 1106, 342), 6: (1046, 265, 1109, 343), 8: (1516, 276, 1571, 354), 9: (1038, 543, 1133, 678)}
START = {0: 0, 2: 1256, 3: 1613, 6: 2521, 8: 3274, 9: 4038}


def window_cameras(v, fitted, s, f, back=76, ahead=12):
    """A camera for every picture: followed from the fitted picture nearest the pass, corrected at every fitted picture."""
    fitted = {k: track.from_json(c) for k, c in fitted[s].items()}
    near = min(fitted, key=lambda k: abs(k - f))
    cams = {near: fitted[near]}
    pics = {k: cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for k, p in v.grab(range(max(START[s], f - back), max(near, f + ahead) + 1)).items()}
    for ks in (range(near, min(pics) - 1, -1), range(near, max(pics) + 1)):
        got, _, why = track.follow([pics[k] for k in ks], fitted[near], None, agree=3.0, worst=6.0, share=0.2)
        cams.update(dict(zip(ks, got)))
        if why:
            print(s, "follow:", why)
    return track.correct(cams, {k: c for k, c in fitted.items() if k in cams})


if __name__ == "__main__":
    v, fitted, out, windows, people = video(), pickle.load(open(OUT / "joint.pkl", "rb")), {}, {}, []
    for s, f in PASS.items():
        cams = window_cameras(v, fitted, s, f)
        windows[s] = {k: track.to_json(c) for k, c in cams.items()}
        pics = v.grab(sorted(cams))
        if s in (0, 2, 3, 6, 8, 9):
            first = pose.look_vitpose(pics[f], BOX[s])["people"]
        back = [k - f for k in sorted(cams, reverse=True) if k <= f and ((f - k) % 3 == 0 or f - k < 6)]
        here = {k - f: p for k, p in pics.items()}
        got, why = sequence.follow(here, back, np.array(BOX[s], float))
        more, _ = sequence.follow(here, [k for k in range(0, 9) if k in here], np.array(BOX[s], float))
        got.update(more)
        J, conf = got.get(0, (first[0]["xy"], first[0]["conf"]))
        rows = []
        for k, (q, c) in sorted(got.items()):
            cam = cams[f + k]
            feet = cam.on_ground(q[[15, 16]], 0.09)[:, :2]
            low = int(np.argmax(q[[15, 16], 1]))
            rows.append(dict(k=k, foot=np.round(feet[low], 2).tolist(), hips=np.round(cam.on_ground(q[[11, 12]].mean(0)[None], 0.92)[0, :2], 2).tolist(), conf=round(float(c[5:].mean()), 2)))
        out[s] = dict(pass_frame=f, joints=np.round(J, 1).tolist(), conf=np.round(conf, 2).tolist(), score=round(first[0]["score"], 2), n_over_half=int((conf > 0.5).sum()),
                      joints_height_px=round(float(np.ptp(J[:, 1])), 1), stopped=why, track=rows)
        people.append(dict(shot=s, camera=track.to_json(cams[f]), score=first[0]["score"], people=first))
        r0 = [r for r in rows if r["k"] == 0]
        print(s, "score", out[s]["score"], "min conf", out[s]["conf"], "h", out[s]["joints_height_px"], r0, rows[0], why, flush=True)
        im = pics[f].copy()
        x0, y0, x1, y1 = (int(a) for a in BOX[s])
        big = cv2.resize(im[y0 - 20:y1 + 20, x0 - 20:x1 + 20], None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
        for a, b in [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)]:
            p, q = (tuple(int(6 * z) for z in J[i] - [x0 - 20, y0 - 20]) for i in (a, b))
            cv2.line(big, p, q, (0, 255, 0) if a % 2 else (0, 0, 255), 2)
        cv2.imwrite(str(OUT / f"joints_{s}.jpg"), cv2.resize(big, (480, round(480 * big.shape[0] / big.shape[1]))))
    pickle.dump(windows, open(OUT / "window.pkl", "wb"))
    pickle.dump(people, open(OUT / "people.pkl", "wb"))
    (OUT / "person.json").write_text(json.dumps(out, indent=1))
