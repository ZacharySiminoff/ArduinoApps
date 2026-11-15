#!/usr/bin/env python3
"""Measure the live system's delays, and what inference on this laptop would cost.

Usage (from the ArduinoApps folder, with the app running on the board):
    finger-lock/training/.venv/bin/python finger-lock/analysis/measure_pipeline.py

Writes analysis/results/pipeline.json. Measures:
- Wi-Fi: ping round trip and jitter, HTTP bandwidth to the board.
- Clock offset between laptop and board (so one-way delays can be measured).
- Every video frame the board streams: capture -> arrival on this laptop.
- "Inference on the laptop": each streamed frame is decoded, shrunk to 160x120
  and run through the same network on this laptop's CPU and GPU (MPS).
- The board's own per-stage timings from GET /api/timing, with the heatmap off and on.
"""
import io
import json
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import socketio
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
import finger_net  # noqa: E402

BOARD = sys.argv[1] if len(sys.argv) > 1 else "192.168.0.86"
BASE = f"http://{BOARD}:7000"
PHASE_SECONDS = 20


def stats(values):
    a = np.array(values, dtype=float)
    if len(a) == 0:
        return None
    return {"n": int(len(a)), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "min": round(float(a.min()), 2),
            "max": round(float(a.max()), 2)}


def get_json(path):
    return json.load(urllib.request.urlopen(BASE + path, timeout=5))


def clock_offset():
    """board_clock - laptop_clock, from the request with the smallest round trip."""
    best = None
    for _ in range(25):
        t0 = time.time()
        now = get_json("/api/timing")["now"]
        t1 = time.time()
        rtt = t1 - t0
        if best is None or rtt < best[0]:
            best = (rtt, now - (t0 + t1) / 2)
        time.sleep(0.05)
    return best[1], best[0] * 1000


def ping():
    out = subprocess.run(["ping", "-c", "40", "-i", "0.2", BOARD], capture_output=True, text=True).stdout
    times = [float(x) for x in re.findall(r"time=([\d.]+) ms", out)]
    loss = re.search(r"([\d.]+)% packet loss", out)
    return {"rtt_ms": stats(times), "jitter_ms": round(statistics.pstdev(times), 2) if times else None,
            "loss_pct": float(loss.group(1)) if loss else None}


def bandwidth():
    speeds = []
    for _ in range(8):
        t0 = time.time()
        n = len(urllib.request.urlopen(BASE + "/libs/socket.io.min.js", timeout=5).read())
        speeds.append(n * 8 / (time.time() - t0) / 1e6)
    return {"file_kb": round(n / 1024, 1), "mbit_s": stats(speeds)}


def collect(sio, ticks, seconds, heat):
    ticks.clear()
    end = time.time() + seconds
    while time.time() < end:
        if heat:
            sio.emit("heatmap", {"layer": "coarse", "target": None})
        time.sleep(2)
    if heat:
        sio.emit("heatmap", {"off": True})
    return list(ticks)


def main():
    out = {"board": BOARD}
    print("Wi-Fi ping ...", flush=True)
    out["ping"] = ping()
    print("  ", out["ping"])
    out["bandwidth"] = bandwidth()
    print("bandwidth:", out["bandwidth"])
    offset, rtt = clock_offset()
    out["clock"] = {"board_minus_laptop_s": round(offset, 4), "sync_rtt_ms": round(rtt, 1),
                    "uncertainty_ms": round(rtt / 2, 1)}
    print("clock:", out["clock"])

    # ---- the network on this laptop ----
    model_path = HERE.parent / "python" / "finger_model.pt"
    cpu = finger_net.FingerCounter(model_path)
    mps = None
    if torch.backends.mps.is_available():
        mps = finger_net.FingerCounter(model_path)
        mps.model.to("mps")

    def predict_mps(rgb):
        x = finger_net.to_tensor(rgb, mps.mean, mps.std).to("mps")
        with torch.no_grad():
            p = torch.softmax(mps.model(x), 1)[0].cpu().numpy()   # .cpu() waits for the GPU
        return p

    ticks, work = [], queue.Queue()
    sio = socketio.Client()

    @sio.on("tick")
    def on_tick(t):
        recv = time.time()
        ticks.append({"recv": recv, "t_cap": t.get("t_cap"), "kb": len(t.get("jpg") or "") / 1024,
                      "has_cam": bool(t.get("cams")), "board_probs": t.get("probs")})
        if t.get("jpg"):
            work.put((recv, t["jpg"], t.get("t_cap")))

    sio.connect(BASE, socketio_path="/socket.io", transports=["websocket"])
    time.sleep(1.5)

    # Laptop inference runs in its own thread so it never delays receiving frames.
    laptop = {"decode_resize": [], "cpu_predict": [], "mps_predict": [], "capture_to_result_cpu": [],
              "capture_to_result_mps": []}
    stop = threading.Event()

    def worker():
        import base64
        while not stop.is_set():
            try:
                recv, jpg, t_cap = work.get(timeout=0.5)
            except queue.Empty:
                continue
            if work.qsize() > 2:          # fell behind: skip old frames like a live system would
                continue
            t0 = time.perf_counter()
            img = Image.open(io.BytesIO(base64.b64decode(jpg))).convert("RGB").resize((160, 120), Image.BILINEAR)
            rgb = np.asarray(img)
            t1 = time.perf_counter()
            cpu.predict(rgb)
            t2 = time.perf_counter()
            laptop["decode_resize"].append((t1 - t0) * 1000)
            laptop["cpu_predict"].append((t2 - t1) * 1000)
            if t_cap:
                laptop["capture_to_result_cpu"].append((time.time() - (t_cap - offset)) * 1000)
            if mps is not None:
                t3 = time.perf_counter()
                predict_mps(rgb)
                laptop["mps_predict"].append((time.perf_counter() - t3) * 1000)
                if t_cap:
                    laptop["capture_to_result_mps"].append(
                        (time.time() - (t_cap - offset)) * 1000 - laptop["cpu_predict"][-1])

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    for name, heat in [("heatmap_off", False), ("heatmap_on", True)]:
        print(f"\nPhase {name}: {PHASE_SECONDS} s ...", flush=True)
        if name == "heatmap_on":
            stop.set()                    # laptop inference only during the first phase
        got = collect(sio, ticks, PHASE_SECONDS, heat)
        recv = [t["recv"] for t in got]
        lat = [(t["recv"] - (t["t_cap"] - offset)) * 1000 for t in got if t["t_cap"]]
        out[name] = {
            "video_fps_received": round(len(got) / (recv[-1] - recv[0]), 2) if len(got) > 1 else 0,
            "frame_interarrival_ms": stats(np.diff(recv) * 1000),
            "capture_to_laptop_ms": stats(lat),
            "frame_kb_base64": stats([t["kb"] for t in got]),
            "frames_with_heatmap": sum(t["has_cam"] for t in got),
            "board_stages_ms": get_json("/api/timing"),
        }
        print(json.dumps({k: v for k, v in out[name].items() if k != "board_stages_ms"}, indent=1))
    out["laptop_inference"] = {k: stats(v) for k, v in laptop.items()}
    print("\nlaptop inference:", json.dumps(out["laptop_inference"], indent=1))
    sio.disconnect()

    # isolated laptop network timings (no other work running)
    rgb = (np.random.rand(120, 160, 3) * 255).astype(np.uint8)
    iso = {}
    for label, fn in [("cpu_predict", lambda: cpu.predict(rgb)), ("cpu_heatmap", lambda: cpu.explain(rgb))] + \
            ([("mps_predict", lambda: predict_mps(rgb))] if mps else []):
        for _ in range(10):
            fn()
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000)
        iso[label] = stats(ts)
    out["laptop_isolated_ms"] = iso
    out["laptop_torch_threads"] = torch.get_num_threads()
    print("laptop isolated:", json.dumps(iso, indent=1))

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "pipeline.json").write_text(json.dumps(out, indent=1))
    print(f"\nSaved {HERE / 'results' / 'pipeline.json'}")


if __name__ == "__main__":
    main()
