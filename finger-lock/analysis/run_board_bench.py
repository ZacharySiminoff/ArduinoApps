#!/usr/bin/env python3
"""Benchmark the network on the board vs this laptop, and check they agree.

Usage (from the ArduinoApps folder, with the app running on the board):
    finger-lock/training/.venv/bin/python finger-lock/analysis/run_board_bench.py

Takes 300 photos (decoded here, so both sides see identical pixels), runs
board_bench.py inside the app's container on the board (the app keeps running,
so the board numbers include the app's own load), runs the same photos here on
CPU and GPU, and writes analysis/results/board_vs_laptop.json. The temporary
files on the board are removed afterwards.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path[:0] = [str(APP / "python"), str(APP / "training"), str(APP.parent / "tools")]
import finger_net  # noqa: E402
import train  # noqa: E402
from deploy import find_board, push, remote  # noqa: E402

REMOTE = "/home/arduino/ArduinoApps/finger-lock/data/bench"   # /app/data/bench inside the container
N = 300


def main():
    items = train.load_images(APP / "training" / "data" / "images")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(items), size=min(N, len(items)), replace=False)
    imgs = np.stack([items[i][0] for i in pick])
    labels = np.array([items[i][1] for i in pick])
    tmp = HERE / "results" / "images.npz"
    np.savez_compressed(tmp, x=imgs)

    board = find_board()
    remote(board, f"mkdir -p {REMOTE}", quiet=True)
    push(board, [str(tmp), str(HERE / "board_bench.py")], REMOTE)
    tmp.unlink()
    print("running on the board (about a minute) ...", flush=True)
    r = remote(board, f"docker exec finger-lock-main-1 /app/.cache/.venv/bin/python /app/data/bench/board_bench.py "
                      f"/app/data/bench; rm -rf {REMOTE}", check=False, quiet=True, timeout=600)
    text = r.stdout.decode()
    if "BENCH_JSON" not in text:
        sys.exit("board benchmark failed:\n" + text[-2000:] + r.stderr.decode()[-2000:])
    b = json.loads(text.split("BENCH_JSON", 1)[1])
    board_probs = np.array(b.pop("probs"))

    # same photos on this laptop
    c = finger_net.FingerCounter(APP / "python" / "finger_model.pt")
    cpu_probs = np.stack([c.predict(im) for im in imgs])
    res = {"board": b, "n_images": int(len(imgs))}
    comps = {"laptop_cpu": cpu_probs}
    if torch.backends.mps.is_available():
        c.model.to("mps")
        with torch.no_grad():
            x = finger_net.to_tensor(imgs, c.mean, c.std).to("mps")
            comps["laptop_mps"] = torch.softmax(c.model(x), 1).cpu().numpy()
    for name, p in comps.items():
        res[f"board_vs_{name}"] = {
            "same_answer_pct": round(float((p.argmax(1) == board_probs.argmax(1)).mean() * 100), 3),
            "max_prob_difference": float(np.abs(p - board_probs).max()),
            "mean_prob_difference": float(np.abs(p - board_probs).mean()),
        }
    res["accuracy_note"] = ("photos include ones the deployed model trained on, so this checks agreement, "
                            "not accuracy")
    res["board_accuracy_pct"] = round(float((board_probs.argmax(1) == labels).mean() * 100), 2)
    res["laptop_cpu_accuracy_pct"] = round(float((cpu_probs.argmax(1) == labels).mean() * 100), 2)
    print(json.dumps({k: v for k, v in res.items()}, indent=1))
    (HERE / "results" / "board_vs_laptop.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
