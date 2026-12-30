"""foot/masks.jpg: every picture plain, then with the mask outlines (A white, B green, C blue, D orange, E magenta) and the by-eye marks (yellow = ankle, red = toe)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from prep import *
JM = {"kick_knee": "right_knee", "kick_ank": "right_ankle", "kick_toe": "right_toe"}
marks = {(m["view"], m["offset"], JM[m["joint"]]): np.array(m["xy"]) for m in C.load_json("experiments/first_kick/marks/bicycle/foot_dense.json")["marks"]}
COL = {"A": (255, 255, 255), "B": (80, 220, 80), "C": (255, 120, 40), "D": (0, 150, 255), "E": (255, 0, 255)}
def main():
    _, es = entries(); Z = 420
    for view in VIEWS:
        rows = [[], []]
        for e in [x for x in es if x["view"] == view]:
            H = hpx(e); P = hand2d(e); c = (P.min(0) + P.max(0)) / 2 - e["crop"][:2]; h = 0.75 * H; a = c - h; z = Z / (2 * h)
            im = cv2.imread(str(SRC / "crops" / f"{e['id']}.jpg")); T = np.array([[z, 0, -a[0] * z], [0, z, -a[1] * z]])
            t = cv2.warpAffine(im, T, (Z, Z), flags=cv2.INTER_CUBIC); u = t.copy()
            for v, col in COL.items():
                m = mask_of(e, SRC if v == "A" else HERE / v); w = cv2.warpAffine(m.astype(np.uint8) * 255, T, (Z, Z)) > 127
                cv2.drawContours(u, cv2.findContours(w.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, col, 2 if v == "A" else 1)
            for j, col in (("right_ankle", (0, 255, 255)), ("right_toe", (0, 0, 255))):
                p = (marks[(view, e["offset"], j)] - e["crop"][:2] - a) * z; cv2.circle(u, tuple(int(x) for x in p), 5, col, -1); cv2.circle(u, tuple(int(x) for x in p), 6, (0, 0, 0), 1)
            cv2.putText(t, e["id"], (6, 20), 0, .6, (0, 255, 255), 2); rows[0].append(t); rows[1].append(u)
        cv2.imwrite(str(HERE / f"masks_{view}.jpg"), np.vstack([np.hstack(r) for r in rows]))
if __name__ == "__main__": main()
