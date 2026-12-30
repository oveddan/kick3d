"""Raw automatic foot joints 4 and 2 frames before contact (Pulisic). Writes near_contact.md.   pipeline/workflow/.venv/bin/python experiments/body/bodyfit/harness/near_contact.py"""
import harness as H
import numpy as np

c = H.load_clip()
o = list(c["offsets"])
a, b = o.index(-4), o.index(-2)
xy, C = c["xy"], H.C
name = {"left_ankle": "left ankle", "left_toe": "left toe", "right_ankle": "right (kicking) ankle", "right_toe": "right (kicking) toe"}
gap = lambda p, q: float(np.linalg.norm(p - q))
mark = {(m["t"], m["v"], m["joint"]): np.array(m["xy"]) for m in c["marks"]}
L = ["# Automatic foot joints 4 and 2 frames before contact (Pulisic)", "",
     "Pixels. \"Other two\" = how far the joint is from where the other two angles place it, at -4 / -2.", "",
     "| angle | joint | there? | moves -6 to -4 | -4 to -2 | -2 to 0 | other two, -4 / -2 | from hand mark at -2 |", "|---|---|---|---|---|---|---|---|"]
swap = {}
for v, n in enumerate(H.VIEWS):
    ab = {}
    for j in ("left_ankle", "left_toe", "right_ankle", "right_toe"):
        i = C.IDX[j]
        k = C.IDX[j.replace("left", "right") if j.startswith("left") else j.replace("right", "left")]
        ab[j] = (gap(xy[a, v, i], xy[b, v, i]), gap(xy[a, v, i], xy[b, v, k]))
        held = []
        for t in (a, b):
            w = [q for q in range(3) if q != v]
            held.append(gap(C.project(c["cams"][t][v], H.triangulate([c["cams"][t][q] for q in w], [xy[t, q, i] for q in w])), xy[t, v, i]))
        m = mark.get((b, v, j))
        p = xy[b, v, i] + (H.PUSH * (xy[b, v, i] - xy[b, v, C.IDX[j.replace("toe", "ankle")]]) if "toe" in j else 0)
        hand = f"{gap(p, m):.0f}" if m is not None else "can't tell" if (b, v) in c["pictures"] else "no picture"
        L.append(f"| {n} | {name[j]} | {'yes' if np.isfinite(xy[[a, b], v, i]).all() else 'NO'} | {gap(xy[a - 1, v, i], xy[a, v, i]):.0f} | {ab[j][0]:.0f} | {gap(xy[b, v, i], xy[b + 1, v, i]):.0f} | {held[0]:.0f} / {held[1]:.0f} | {hand} |")
    swap[n] = (sum(q[0] for q in ab.values()), sum(q[1] for q in ab.values()))
L += ["", "Every foot joint is there in every angle, so nothing in the data says \"missing\". In front the kicking foot jumps between -6 and -4, then hardly moves from -4 to -2, then jumps again by contact: "
      "it looks stuck in a wrong place, and at -4 it is far from where live and side put it. Left and right do not swap between -4 and -2: keeping the names moves the four joints by "
      + ", ".join(f"{p:.0f} px in {n}" for n, (p, _) in swap.items()) + ", exchanging them would need " + ", ".join(f"{q:.0f}" for _, q in swap.values()) + ".", "",
      "The only hand-marked picture here is side -2, and there the person could not tell the kicking foot; no picture at -4 was marked. So these two moments can be compared between angles but not checked for the kicking foot. "
      "Toe distances to the mark use the toe pushed 15% to the boot tip."]
(H.HERE / "near_contact.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
