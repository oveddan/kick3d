"""Would PnLCalib's two networks run in the hosted sandbox? Their public code with RANDOM weights: speed only, no answer of any use.
No weights are sent, fetched or loaded. Also: how fast the sandbox reads a public file (a Python source archive, thrown away)."""
import json
from send import HERE, ROOT, post, spec

D = ROOT / "autocam/downloads/pnlcalib_code"
TEXT = {n: (D / n).read_text() for n in ("model/cls_hrnet.py", "model/cls_hrnet_l.py", "config/hrnetv2_w48.yaml", "config/hrnetv2_w48_l.yaml")}
CODE = "TEXT = " + repr(TEXT) + '''
NETS = []

def run(self, threads):
    import time, types, yaml, torch, urllib.request
    out = {"loaded_before": bool(NETS), "threads_offered": torch.get_num_threads()}
    t = time.time()
    if not NETS:
        for n in ("", "_l"):
            m = types.ModuleType("kick3d_hrnet" + n); exec(TEXT["model/cls_hrnet%s.py" % n], m.__dict__)
            NETS.append(m.get_cls_net(yaml.safe_load(TEXT["config/hrnetv2_w48%s.yaml" % n])).eval())
    out["build_s"] = round(time.time() - t, 2)
    out["weights_mb"] = [round(sum(p.numel() * 4 for p in n.parameters()) / 1e6) for n in NETS]
    torch.set_num_threads(int(threads)); x = torch.rand(1, 3, 540, 960); out["seconds"] = []
    with torch.no_grad():
        for i in range(3):
            row = []
            for n in NETS:
                t = time.time(); y = n(x); row.append(round(time.time() - t, 2))
            out["seconds"].append(row)
    out["answer_shape"] = list(y.shape)
    t = time.time()
    try:
        r = urllib.request.urlopen("https://www.python.org/ftp/python/3.11.9/Python-3.11.9.tgz", timeout=30); k = 0
        while True:
            b = r.read(1 << 20)
            if not b: break
            k += len(b)
        out["read_mb"], out["read_s"] = round(k / 1e6, 1), round(time.time() - t, 2)
    except Exception as e:
        out["read_mb"] = repr(e)[:200]
    return {"found": out}
'''
got = []
for n in (4, 4, 8, 16):
    got.append((n,) + post("net speed, %d threads" % n, spec(CODE, ["threads"], ["found"]), {"threads": n}))
    print(got[-1], flush=True)
    (HERE / "out/net_speed.json").write_text(json.dumps(got, indent=1))
    if got[-1][1] != 200: break
