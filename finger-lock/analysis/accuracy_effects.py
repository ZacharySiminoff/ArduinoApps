#!/usr/bin/env python3
"""How much would sending frames to the laptop (JPEG over Wi-Fi) change accuracy,
and how does the 1.5 s hold rule turn per-frame accuracy into per-digit accuracy?

Usage (from the ArduinoApps folder):
    finger-lock/training/.venv/bin/python finger-lock/analysis/accuracy_effects.py

Uses photos the network never trained on: one whole hold of each count is held
out (same split as train.py step 1) and a model is trained on the rest here on
the laptop (~20 s, cached in results/holdout_model.pt).
Writes analysis/results/accuracy.json.
"""
import io
import json
import sys
import types
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path[:0] = [str(APP / "python"), str(APP / "training")]
import finger_net  # noqa: E402
import train  # noqa: E402

device = "mps" if torch.backends.mps.is_available() else "cpu"


def holdout_model(trainset):
    path = HERE / "results" / "holdout_model.pt"
    if path.exists():
        return finger_net.FingerCounter(path)
    args = Namespace(epochs=100, batch=64, lr=3e-3, no_augment=False, mirror=False, seed=0)
    x = torch.from_numpy(np.stack([it[0] for it in trainset])).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor([it[1] for it in trainset])
    model, _, _, mean_l, std_l = train.train_model(x, y, args, device, label="holdout")
    finger_net.save(path, model.cpu(), mean_l, std_l, {"note": "trained without the held-out holds"})
    return finger_net.FingerCounter(path)


def jpeg_roundtrip(img: np.ndarray, quality: int, size=None):
    """What the laptop would receive: (optionally resized) JPEG, decoded, back at 160x120."""
    im = Image.fromarray(img)
    if size:
        im = im.resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    n = buf.tell()
    out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if out.size != (160, 120):
        out = out.resize((160, 120), Image.BILINEAR)
    return np.asarray(out), n


def import_main():
    """Import the real main.py with the board-only parts stubbed, to reuse update_entry."""
    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m

    class Any:
        def __init__(self, *a, **k): pass
        def __getattr__(self, n): return lambda *a, **k: None

    def no_camera(*a, **k):
        raise RuntimeError("no camera here")

    for n in ["cv2", "arduino", "arduino.app_bricks", "arduino.app_peripherals"]:
        mod(n)
    mod("arduino.app_bricks.web_ui", WebUI=Any)
    mod("arduino.app_peripherals.camera", Camera=no_camera)
    mod("arduino.app_utils", App=types.SimpleNamespace(run=lambda **k: None),
        Bridge=types.SimpleNamespace(provide=lambda *a: None, call=lambda *a: None), Logger=Any)
    import main
    main.save_lock_state = lambda: None
    main.counter = types.SimpleNamespace(info={})
    return main


def run_hold(main, probs_seq, period):
    """Press the button, then feed one hold's predictions in real-time order."""
    main.lock.update(locked=True, code="999")       # never matches, so entry runs to 3 digits
    main.last_button = -1e9
    main.press_button()
    recent = []
    t0 = 1000.0
    accepted = []
    for k, p in enumerate(probs_seq):
        recent = (recent + [p])[-main.SMOOTH_FRAMES:]
        before = list(main.entry.get("digits", []))
        main.update_entry(np.mean(recent, axis=0), t0 + k * period)
        after = main.entry.get("digits", before) if main.entry.get("active") else main.entry.get("digits", before)
        if after and len(after) > len(before):
            accepted.append((after[-1], round(k * period, 2)))
        if not main.entry.get("active"):
            break
    return accepted


def main_():
    items = train.load_images(APP / "training" / "data" / "images")
    trainset, test = train.split_by_hold(items, seed=0)
    c = holdout_model(trainset)
    labels = np.array([it[1] for it in test])
    res = {"held_out_photos": len(test), "held_out_holds": len({it[2] for it in test})}

    # ---- 1. JPEG compression on the way to the laptop ----
    def acc(images):
        p = np.stack([c.predict(im) for im in images])
        return float((p.argmax(1) == labels).mean() * 100), p

    base_acc, base_p = acc([it[0] for it in test])
    res["frame_accuracy_pct"] = {"as_stored (board path)": round(base_acc, 2)}
    sizes = {}
    for size, name in [(None, "160x120"), ((320, 240), "320x240")]:
        for q in (90, 70, 50, 30, 15):
            rt = [jpeg_roundtrip(it[0], q, size) for it in test]
            a, p = acc([r[0] for r in rt])
            key = f"jpeg {name} q{q}"
            res["frame_accuracy_pct"][key] = round(a, 2)
            res.setdefault("answer_changed_vs_board_pct", {})[key] = round(
                float((p.argmax(1) != base_p.argmax(1)).mean() * 100), 2)
            sizes[key] = round(float(np.mean([r[1] for r in rt])) / 1024, 2)
    res["jpeg_kb"] = sizes
    print(json.dumps(res, indent=1))

    # ---- 2. per-frame accuracy -> per-digit accuracy through the real code-entry rule ----
    main = import_main()
    by_hold = {}
    for it, p in zip(test, base_p):
        by_hold.setdefault(it[2], []).append((it[3].name, it[1], p))
    holds = []
    for hold, rows in sorted(by_hold.items()):
        rows.sort()
        label = rows[0][1]
        seq = [r[2] for r in rows]
        acc_frames = float(np.mean([s.argmax() == label for s in seq]) * 100)
        got = run_hold(main, seq, period=0.25)       # photos in a hold are 0.25 s apart
        holds.append({"hold": hold, "true": label, "frames": len(seq), "frame_acc_pct": round(acc_frames, 1),
                      "digits_accepted": got,
                      "first_digit_correct": bool(got) and got[0][0] == label,
                      "wrong_digits": sum(d != label for d, _ in got),
                      "seconds_to_first_digit": got[0][1] if got else None})
    res["holds"] = holds
    res["digit_summary"] = {
        "holds": len(holds),
        "first_digit_correct": sum(h["first_digit_correct"] for h in holds),
        "wrong_digits_accepted": sum(h["wrong_digits"] for h in holds),
        "seconds_of_video": round(sum(h["frames"] for h in holds) * 0.25, 1),
    }
    for h in holds:
        print(f"  hold {h['hold']:24s} true {h['true']}  frame acc {h['frame_acc_pct']:5.1f}%  accepted {h['digits_accepted']}")
    print(res["digit_summary"])
    (HERE / "results" / "accuracy.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main_()
