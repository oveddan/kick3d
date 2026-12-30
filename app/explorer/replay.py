"""python3 app/explorer/replay.py FILE.events.jsonl [--speed 1]   prints the stored events with their stored timing"""
import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--speed", type=float, default=1.0)
a = ap.parse_args()
t0 = time.monotonic()
for line in open(a.file):
    if line.strip():
        time.sleep(max(0, json.loads(line)["t"] / a.speed - (time.monotonic() - t0)))
        print(line.strip(), flush=True)
