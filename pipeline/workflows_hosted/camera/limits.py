"""How large a definition, how large an input, how long and how much memory.   python -B limits.py size|input|time|memory|state"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from send import HERE, post, spec

which = sys.argv[1]
out = {}
if which == "size":           # the code itself is padded with a comment that does not compress to nothing on the way (JSON is sent plain)
    for kb in (100, 1000, 5000, 15000, 30000, 60000):
        pad = "\n".join("# " + ("%08d" % i) * 12 for i in range(kb * 1000 // 99))
        s, a, t = post("size %d kB" % kb, spec("def run(self, n):\n    return {'n': n}\n" + pad, ["n"], ["n"]), {"n": 1})
        out[kb] = [s, a if s == 200 else a[:400], t]; print(kb, out[kb], flush=True)
        if s != 200: break
if which == "input":          # a text input, handed to the block
    for mb in (1, 5, 15, 30, 60, 90):
        s, a, t = post("input %d MB" % mb, spec("def run(self, n):\n    return {'n': len(n)}\n", ["n"], ["n"]), {"n": "a" * mb * 1000000})
        out[mb] = [s, a if s == 200 else a[:400], t]; print(mb, out[mb], flush=True)
        if s != 200: break
if which == "time":
    def one(sec):
        s, a, t = post("sleep %d s" % sec, spec("def run(self, n):\n    import time\n    time.sleep(n)\n    return {'n': n}\n", ["n"], ["n"]), {"n": sec})
        return sec, [s, a if s == 200 else a[:400], t]
    with ThreadPoolExecutor(5) as pool:
        for k, v in pool.map(one, (30, 90, 200, 320, 560)):
            out[k] = v; print(k, v, flush=True)
if which == "memory":         # stops at 4 GB: other work of the workspace may share the container
    for gb in (1, 2, 4):
        s, a, t = post("memory %d GB" % gb, spec("def run(self, n):\n    import numpy as np\n    a = np.ones(int(n * 1e9 / 8)); v = float(a.sum()); del a\n    return {'n': v}\n", ["n"], ["n"]), {"n": gb})
        out[gb] = [s, a if s == 200 else a[:400], t]; print(gb, out[gb], flush=True)
        if s != 200: break
if which == "state":          # is anything kept between two requests: on self, in a module, on disk
    code = """def run(self, n):
    import sys, os
    s = sys.modules.setdefault("kick3d_state", type(sys)("kick3d_state")); s.k = getattr(s, "k", 0) + 1
    self.k = getattr(self, "k", 0) + 1
    p = "/tmp/kick3d_state"; d = int(open(p).read()) if os.path.exists(p) else 0; open(p, "w").write(str(d + 1))
    return {"n": {"on_self": self.k, "in_a_module": s.k, "on_disk": d + 1}}
"""
    out = [post("state %d" % i, spec(code, ["n"], ["n"]), {"n": i}) for i in range(6)]; print(json.dumps(out, indent=1))
(HERE / ("out/limits_%s.json" % which)).write_text(json.dumps(out, indent=1))
