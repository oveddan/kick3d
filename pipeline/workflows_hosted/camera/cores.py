"""How much work can the hosted Python sandbox really do at once? The same loop on 1, 2, 4, 8 and 16 workers, there and on the laptop.
    KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/camera/cores.py      -> out/cores.json"""
import json
import sys

from send import HERE, post, spec

CODE = '''
import json, os, subprocess, sys, tempfile

RUN = r"""
import json, os, platform, sys, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

def small(n):       # like the solver: many short numpy calls on small arrays
    r = np.random.default_rng(0); a = r.random((60, 3)); R = r.random((9, 3, 3)); t = time.perf_counter()
    for _ in range(n):
        c = a @ R; q = c[..., :2] / (c[..., 2:] + 1); np.nan_to_num(np.linalg.norm(q, axis=2)).sum()
    return time.perf_counter() - t

def plain(n):       # no numpy at all
    t = time.perf_counter(); x = 0
    for i in range(n): x += i * i % 7
    return time.perf_counter() - t

def read(p):
    try: return open(p).read().strip()[:400]
    except Exception as e: return repr(e)[:80]

def main():
    out = dict(python=sys.version.split()[0], machine=platform.machine(), cpu_count=os.cpu_count(), affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
               cpu_max=read("/sys/fs/cgroup/cpu.max"), quota=read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), load=os.getloadavg(), start_methods=mp.get_all_start_methods(), shm=os.path.isdir("/dev/shm"))
    out["model"] = [l for l in read("/proc/cpuinfo").splitlines() if "model name" in l][:1]
    try:
        from threadpoolctl import threadpool_info
        out["blas"] = [{k: b.get(k) for k in ("internal_api", "num_threads", "version")} for b in threadpool_info()]
    except Exception as e:
        out["blas"] = repr(e)
    N = 40000
    out["one core, numpy loop, s"] = round(small(N), 3); out["one core, plain python, s"] = round(plain(4000000), 3)
    for kind, n, pool in (("processes", N, lambda k: ProcessPoolExecutor(k, mp_context=mp.get_context("spawn" if sys.platform == "darwin" else "fork"))), ("threads", N // 10, ThreadPoolExecutor)):
        for k in (1, 2, 4, 8, 16) if kind == "processes" else (1, 4):       # threads wait for each other: 16 of them took minutes on the laptop
            try:
                with pool(k) as p:
                    list(p.map(small, [50] * k)); t = time.perf_counter(); each = list(p.map(small, [n] * k)); w = time.perf_counter() - t
                out["%s %d" % (kind, k)] = dict(wall=round(w, 3), slowest=round(max(each), 3), speed_up=round(k * n / N * out["one core, numpy loop, s"] / w, 2))
            except Exception as e:
                out["%s %d" % (kind, k)] = repr(e)[:200]
    big = np.random.default_rng(0).random((1500, 1500)); t = time.perf_counter(); c = time.process_time(); big @ big; big @ big
    out["matrix product, s"] = round(time.perf_counter() - t, 3); out["matrix product, cores busy"] = round((time.process_time() - c) / (time.perf_counter() - t), 1)
    print("ANSWER" + json.dumps(out))

if __name__ == "__main__":
    main()
"""

def run(self, n):
    with tempfile.TemporaryDirectory() as w:
        open(w + "/bench.py", "w").write(RUN)
        r = subprocess.run([sys.executable, "-B", w + "/bench.py"], capture_output=True, text=True, timeout=110, cwd=w)
    found = [l for l in r.stdout.splitlines() if l.startswith("ANSWER")]
    return {"found": json.loads(found[0][6:]) if found else r.stderr[-1500:]}
'''

here = {}
exec(CODE, here)
out = {"laptop": here["run"](None, 1)["found"]}
for i in range(int(sys.argv[1]) if sys.argv[1:] else 3):
    s, a, t = post("cores %d" % i, spec(CODE, ["n"], ["found"]), {"n": i})
    out["hosted %d" % (i + 1)] = a["found"] if s == 200 else [s, a]
(HERE / "out/cores.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, json.dumps(v), "\n")
