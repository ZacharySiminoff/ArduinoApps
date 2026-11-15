"""Runs ON THE BOARD inside the app's container (pushed and started by run_board_bench.py).

Prints one JSON object: network timings with 1/2/4 threads, the Python <->
microcontroller Bridge round trip, and the network's outputs for the images in
images.npz (so they can be compared with the laptop's).
"""
import json
import sys
import time

import numpy as np
import torch

HERE = sys.argv[1]
sys.path.insert(0, "/app/python")
import finger_net  # noqa: E402
from arduino.app_utils import Bridge  # noqa: E402


def stats(ts):
    a = np.array(ts)
    return {"n": len(a), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}


def bench(fn, n=40):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return stats(ts)


out = {}
c = finger_net.FingerCounter("/app/python/finger_model.pt")
imgs = np.load(f"{HERE}/images.npz")["x"]

# Bridge round trip: Python -> router -> microcontroller loop() -> back. ping does nothing.
rtts = []
for _ in range(60):
    t0 = time.perf_counter()
    Bridge.call("ping")
    rtts.append((time.perf_counter() - t0) * 1000)
    time.sleep(0.02)
out["bridge_ping_ms"] = stats(rtts)

for threads in (1, 2, 4):
    torch.set_num_threads(threads)
    out[f"threads_{threads}"] = {
        "predict": bench(lambda: c.predict(imgs[0])),
        "heatmap_coarse": bench(lambda: c.explain(imgs[0], "coarse")),
        "heatmap_fine": bench(lambda: c.explain(imgs[0], "fine")),
    }

torch.set_num_threads(2)
t0 = time.perf_counter()
probs = [c.predict(im).tolist() for im in imgs]
out["outputs_seconds"] = round(time.perf_counter() - t0, 2)
out["probs"] = probs
out["torch"] = torch.__version__
print("BENCH_JSON" + json.dumps(out))
