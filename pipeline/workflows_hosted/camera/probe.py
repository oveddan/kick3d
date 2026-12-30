"""What the hosted Python sandbox has.   KICK3D_KEYHELPER=... pipeline/workflow/.venv/bin/python -B pipeline/workflows_hosted/camera/probe.py"""
import json
from send import HERE, post, spec

LOOK = '''
def run(self, n):
    import sys, os, time, platform, shutil, importlib, importlib.metadata as md
    out = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(), "pid": os.getpid()}
    for m in ("numpy", "scipy", "cv2", "torch", "torchvision", "onnxruntime", "onnx", "supervision", "sklearn", "shapely", "transformers", "inference", "roboflow_workflows", "yaml", "requests", "numba"):
        t = time.time()
        try:
            x = importlib.import_module(m)
            out[m] = [str(getattr(x, "__version__", "?")), round(time.time() - t, 2)]
        except Exception as e:
            out[m] = "no: " + repr(e)[:150]
    try:
        import torch
        out["cuda"] = bool(torch.cuda.is_available())
    except Exception as e:
        out["cuda"] = "no torch"
    try:
        import onnxruntime
        out["onnx_providers"] = onnxruntime.get_available_providers()
    except Exception as e:
        out["onnx_providers"] = "none"
    out["nvidia_smi"] = shutil.which("nvidia-smi"); out["ffmpeg"] = shutil.which("ffmpeg")
    for f in ("/proc/meminfo",):
        try: out[f] = open(f).read().split("\\n")[:3]
        except Exception as e: out[f] = repr(e)[:80]
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/cpu.max"):
        try: out[f] = open(f).read().strip()
        except Exception as e: out[f] = repr(e)[:80]
    try:
        d = shutil.disk_usage("/tmp"); out["tmp_free_gb"] = round(d.free / 1e9, 1)
        open("/tmp/kick3d_try", "w").write("x"); os.remove("/tmp/kick3d_try"); out["tmp_writable"] = True
    except Exception as e:
        out["tmp_writable"] = repr(e)[:100]
    import urllib.request
    out["network"] = {}
    for u in ("https://pypi.org/simple/pip/", "https://raw.githubusercontent.com/roboflow/inference/main/README.md"):
        t = time.time()
        try:
            r = urllib.request.urlopen(u, timeout=15); out["network"][u] = [r.status, len(r.read(2000)), round(time.time() - t, 2)]
        except Exception as e:
            out["network"][u] = repr(e)[:150]
    import numpy as np
    t = time.time(); a = np.random.default_rng(0).random((1500, 1500)); (a @ a).sum(); out["matmul_1500_s"] = round(time.time() - t, 3)
    t = time.time(); k = 0
    for i in range(5000000): k += i
    out["loop_5M_s"] = round(time.time() - t, 3)
    return {"found": out}
'''
got = [post("probe", spec(LOOK, ["n"], ["found"]), {"n": i}) for i in range(2)]
(HERE / "out/probe.json").write_text(json.dumps(got, indent=1))
print(json.dumps(got, indent=1))
