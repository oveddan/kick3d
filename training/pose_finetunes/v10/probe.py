"""Two probes of the hosted service with c. Answers kept in work/r2, never asked twice.
    export KICK3D_KEYHELPER=http://127.0.0.1:8796 ; PY="training/exp_unlabelled/.venv/bin/python -B"
    $PY training/pose_finetunes/v10/probe.py twice     the 25 checked Lamine Yamal pictures a second time -> twice.json
    $PY training/pose_finetunes/v10/probe.py mirror [RUN ...]    60 of c's training pictures and the 44 Yamal ones, as they are, mirrored, turned 30 degrees and stretched to 576 x 576 as the dataset version does, c and stock -> mirror_probe.json
Mirror: if the training had shown mirrored or turned copies, c would know those of its own training pictures as well as the originals; stock is beside it as the control."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; what = sys.argv[1]; RUNS = sys.argv[2:]; sys.argv = ["checked.py", "score", "his", "c"]
g = dict(__file__=str(HERE / "checked.py"), __name__="chk"); exec(compile((HERE / "checked.py").read_text().split("\nif __name__ ==")[0], "checked.py", "exec"), g)
E, np, cv2, load, P, Q, J, COCO, W, ROOT, other = (g[k] for k in ("E", "np", "cv2", "load", "P", "Q", "J", "COCO", "W", "ROOT", "other")); R2 = HERE / "work/r2"; E.CALLS = HERE / "work/calls.json"; _ask = []; _make = E.asker; E.asker = lambda: _ask[0] if _ask else (_ask.append(_make()) or _ask[0]); clean = lambda f: [{k: v for k, v in p.items() if k != "detection_id"} for p in load(f)["predictions"]]; MODEL = load(HERE / "epochs_c.json")["parent"]["models"][0]["modelId"]


def twice():
    ids = [i for i in g["DONE"] if P[i]["clip"] == "yamal"]; new = R2 / "twice"; E.run("twice_c", MODEL, [(E.enc(g["crop"](i)), new / (i + ".json")) for i in ids]); rows = []; one, two = {}, {}
    for i in ids:
        H = Q[i]["tall"] * P[i]["scale"]; c = g["COR"][i]["joints"]; a, b = (g["answer"]("c", f / (i + ".json"), g["box"](i)) for f in (W / "c", new)); t = {n: (np.array(c[n]["xy"]) - P[i]["crop"][:2] + .5) * P[i]["scale"] for n in J if c[n]["state"] == "seen"}
        d = {n: float(np.linalg.norm(a[n] - b[n])) for n in COCO}; rows.append(dict(id=i, identical=clean(W / "c" / (i + ".json")) == clean(new / (i + ".json")), max_px=round(max(d.values()), 2), max_joint=max(d, key=d.get), max_percent=round(max(d.values()) / H * 100, 2), median_px=round(float(np.median(list(d.values()))), 2)))
        for k, o in ((a, one), (b, two)): o[i] = dict(swapped=bool(g["swapped"](k, t, H)), over10=sorted(n for n in t if np.linalg.norm(k[n] - t[n]) / H * 100 > 10))
    out = dict(pictures=len(ids), identical=sum(r["identical"] for r in rows), any_joint_over_1_px=sum(r["max_px"] > 1 for r in rows), largest_px=max(r["max_px"] for r in rows), largest_percent=max(r["max_percent"] for r in rows), swaps=[sum(v["swapped"] for v in o.values()) for o in (one, two)], over10=[sum(len(v["over10"]) for v in o.values()) for o in (one, two)], pictures_where_a_swap_or_big_miss_changed=[i for i in ids if one[i] != two[i]], rows=rows); E.dump(HERE / "twice.json", out); print({k: v for k, v in out.items() if k != "rows"})


def mirror(runs):      # stretched: errors are measured back in the picture's own shape
    d = load(HERE / "work/c/data/train/_annotations.coco.json"); an = {a["image_id"]: a for a in d["annotations"]}; ims = sorted(d["images"], key=lambda i: i["file_name"]); ims = [ims[int(k)] for k in np.linspace(0, len(ims) - 1, 60)]; jobs = []
    for i in ims: k = np.array(an[i["id"]]["keypoints"], float).reshape(-1, 3); x, y, w, h = an[i["id"]]["bbox"]; jobs.append(("training", i["file_name"][:-4], cv2.imread(str(HERE / "work/c/data/train" / i["file_name"])), {n: k[t, :2] for t, n in enumerate(COCO) if k[t, 2] and n in J}, np.array([x, y, x + w, y + h])))
    for i, p in P.items():
        if p["clip"] == "yamal" and p["split"] == "test": q = Q[i]["joints"]; jobs.append(("yamal", i, g["crop"](i), {n: (np.array(q[n]["xy"]) - p["crop"][:2] + .5) * p["scale"] for n in J if q[n]["conf"] >= .5}, g["box"](i)))
    print({s: sum(j[0] == s for j in jobs) for s in ("training", "yamal")}); out = {}
    def turned(im, t, b, v):
        h, w = im.shape[:2]
        if v == "as_is": return im, t, b
        if v == "stretched_576": z = np.array([576 / w, 576 / h]); return cv2.resize(im, (576, 576), interpolation=cv2.INTER_AREA if w > 576 else cv2.INTER_LINEAR), {n: q * z for n, q in t.items()}, b * np.tile(z, 2)
        c = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
        if v == "mirrored": f = lambda q: np.array([w - q[0], q[1]]); im2 = cv2.flip(im, 1); t = {other(n): f(q) for n, q in t.items()}
        else: M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1); W2, H2 = int(w * .866 + h * .5) + 1, int(w * .5 + h * .866) + 1; M[:, 2] += (W2 - w) / 2, (H2 - h) / 2; f = lambda q: M @ [q[0], q[1], 1]; im2 = cv2.warpAffine(im, M, (W2, H2)); t = {n: f(q) for n, q in t.items()}
        c = np.array([f(q) for q in c]); return im2, t, np.array([*c.min(0), *c.max(0)])
    for m, model, only in [(m.split(":")[0], load(HERE / ("epochs_%s.json" % m.split(":")[0]))["parent"]["models"][0]["modelId"], ":" in m) for m in runs] + [("c", MODEL, False), ("stock", E.STOCK, False)]:      # RUN:yamal asks the 44 unseen pictures only, not stretched
        A = {}
        for v in ("as_is", "mirrored", "turned_30", "stretched_576")[:3 if only else 4]: A[v] = [(j, *turned(*j[2:], v), R2 / "mirror" / m / v / (j[1] + ".json")) for j in jobs if j[0] == "yamal" or not only]; E.run("mirror_%s_%s" % (m, v), model, [(E.enc(x[1]), x[4]) for x in A[v]])
        for s in ("yamal",) if only else ("training", "yamal"):
            for v, xs in A.items():
                e, sw, lost = [], [], 0; ankles = []
                for j, im, t, b, f in xs:
                    if j[0] != s: continue
                    k = E.pick(load(f), b)
                    if k is None: lost += 1; continue
                    p = np.array(list(j[3].values())); H = float(j[4][3] - j[4][1]); z = [j[2].shape[1] / 576, j[2].shape[0] / 576] if v == "stretched_576" else 1; r = {n: float(np.linalg.norm((k[1][n] - t[n]) * z)) / H * 100 for n in t}; e += r.values(); ankles += [z for n, z in r.items() if n.endswith("ankle")]
                    if g["swapped"](k[1], t, H): sw.append(j[1])
                out["%s, %s, %s" % (m, s, v)] = dict(shoulders_to_ankles=E.stats(e), ankles=E.stats(ankles), swapped=sw, not_found=lost)
    E.dump(HERE / "mirror_probe.json", dict(units="% of the height of his box in the upright picture; training: against the labels c was trained on; yamal: against ViTPose", results=out)); [print(k, v["shoulders_to_ankles"], v["ankles"].get("median"), len(v["swapped"]), v["not_found"]) for k, v in out.items()]


twice() if what == "twice" else mirror(RUNS)
