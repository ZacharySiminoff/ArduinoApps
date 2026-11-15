#!/usr/bin/env python3
"""Train the finger-counting network on this laptop, then deploy it to the board.

Usage (from the ArduinoApps folder):
    finger-lock/training/.venv/bin/python finger-lock/training/train.py
    finger-lock/training/.venv/bin/python finger-lock/training/train.py --no-augment   # compare
    python3 tools/deploy.py finger-lock

Reads finger-lock/training/data/images/<fingers>/*.jpg (from get_data.py) and
writes finger-lock/python/finger_model.pt, which deploy.py copies to the board.

It runs in two steps:
1. Test: train on most of your holds and test on the rest. Photos from one
   hold are near-copies of each other, so a whole hold goes either into
   training or into testing, never split. One hold of each finger count is
   held out. This tells you how well it does on photos it has never seen.
2. Final: train again, with the same settings, on every photo. This is the
   model that gets deployed (more variety = better), and step 1's score is
   the honest estimate of how it will do.

Data augmentation: every time a photo is used for training it is randomly
rotated, shifted, zoomed and given different brightness/contrast, so the
network sees many more variations than you photographed.

Also written: training/last_training.txt (this output) and
training/mistakes.jpg (test photos it got wrong, each with a Grad-CAM heatmap of
what made it guess wrong, to spot bad photos).
"""
import argparse
import copy
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
import finger_net  # noqa: E402
from finger_net import CLASSES, HEIGHT, WIDTH, FingerNet  # noqa: E402


class Tee:
    """Print to the screen and to last_training.txt at the same time."""

    def __init__(self, path):
        self.file = open(path, "w")
        self.screen = sys.stdout

    def write(self, text):
        self.screen.write(text)
        self.file.write(text)

    def flush(self):
        self.screen.flush()
        self.file.flush()


def load_images(root: Path):
    """-> list of (uint8 HxWx3 RGB image, label, hold id, path)."""
    items = []
    for label in range(CLASSES):
        for path in sorted((root / str(label)).glob("*.jpg")):
            img = Image.open(path).convert("RGB")
            if img.size != (WIDTH, HEIGHT):
                img = img.resize((WIDTH, HEIGHT), Image.BILINEAR)
            burst = path.stem.split("_")[1] if path.stem.count("_") == 2 else path.stem
            items.append((np.asarray(img), label, f"{label}_{burst}", path))
    return items


def split_by_hold(items, seed=0):
    """Hold out one whole hold of each finger count (two if it has 8 or more)."""
    rng = random.Random(seed)
    test_holds = set()
    for label in range(CLASSES):
        holds = sorted({h for _, l, h, _ in items if l == label})
        if len(holds) < 2:
            print(f"  note: only {len(holds)} hold(s) of {label} fingers, so none can be held out for testing")
            continue
        rng.shuffle(holds)
        test_holds.update(holds[:1 if len(holds) < 8 else 2])
    train = [it for it in items if it[2] not in test_holds]
    test = [it for it in items if it[2] in test_holds]
    return train, test


def augment(x: torch.Tensor, mirror: bool = False) -> torch.Tensor:
    """Random rotate / shift / zoom (+ optional mirror) + lighting. x: Nx3xHxW in [0, 1]."""
    n, dev = x.shape[0], x.device
    u = lambda: torch.rand(n, device=dev) * 2 - 1              # uniform in [-1, 1]
    angle = u() * math.radians(20)                              # +-20 degrees
    scale = 1 + u() * 0.15                                      # 85% - 115% zoom
    tx, ty = u() * 0.25, u() * 0.25                             # shift up to 12.5% of the frame
    # Mirroring is off by default: in this box the hand always comes in from the
    # right, and mirrored photos (hand from the left) scored worse in testing.
    flip = (torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0) if mirror
            else torch.ones(n, device=dev))
    c, s = torch.cos(angle) / scale, torch.sin(angle) / scale
    aspect = WIDTH / HEIGHT                                     # keep rotation undistorted on a 4:3 frame
    theta = torch.stack([
        torch.stack([c * flip, -s / aspect, tx], 1),
        torch.stack([s * aspect * flip, c, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    brightness = 1 + u() * 0.3
    contrast = 1 + u() * 0.3
    tint = 1 + (torch.rand(n, 3, device=dev) * 2 - 1) * 0.08    # slight colour cast
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * contrast.view(n, 1, 1, 1) + mean
    x = x * brightness.view(n, 1, 1, 1) * tint.view(n, 3, 1, 1)
    return x.clamp(0, 1)


def evaluate(model, x_u8, y, mean, std, device, batch=256):
    model.eval()
    preds, loss = [], 0.0
    with torch.no_grad():
        for i in range(0, len(y), batch):
            xb = (x_u8[i:i + batch].to(device).float() / 255 - mean) / std
            out = model(xb)
            loss += F.cross_entropy(out, y[i:i + batch].to(device), reduction="sum").item()
            preds.append(out.argmax(1).cpu())
    preds = torch.cat(preds)
    return (preds == y).float().mean().item(), loss / len(y), preds


def train_model(x_train, y_train, args, device, test=None, label=""):
    """Train a fresh network. test = (x, y) to print test accuracy as it goes."""
    torch.manual_seed(args.seed)
    xf = x_train.float() / 255                         # normalise with the training photos' colours
    mean_l = xf.mean(dim=(0, 2, 3)).tolist()
    std_l = xf.std(dim=(0, 2, 3)).tolist()
    mean = torch.tensor(mean_l, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_l, device=device).view(1, 3, 1, 1)

    # weight rarer finger counts up so an uneven dataset doesn't bias the answers
    counts = torch.bincount(y_train, minlength=CLASSES).float().clamp(min=1)
    class_weight = (counts.sum() / (CLASSES * counts)).to(device)
    # label smoothing: aim for 90%-ish confidence instead of 100%, so the
    # network doesn't become overconfident on the training photos
    loss_fn = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=0.1)

    model = FingerNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps_per_epoch = math.ceil(len(y_train) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    report_every = max(1, args.epochs // 10)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        correct, total, loss_sum = 0, 0, 0.0
        for idx in torch.randperm(len(y_train)).split(args.batch):
            xb = x_train[idx].to(device).float() / 255
            yb = y_train[idx].to(device)
            if not args.no_augment:
                xb = augment(xb, mirror=args.mirror)
            out = model((xb - mean) / std)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(idx)
        if epoch % report_every == 0 or epoch == args.epochs:
            line = f"  {label} epoch {epoch:3d}  train loss {loss_sum / total:.3f}  train acc {correct / total:6.1%}"
            if test is not None:
                acc, tloss, _ = evaluate(model, *test, mean, std, device)
                line += f"   test loss {tloss:.3f}  test acc {acc:6.1%}"
            print(line, flush=True)
    print(f"  ({time.time() - t0:.0f} s)")
    return model, mean, std, mean_l, std_l


def confusion(y, preds):
    m = np.zeros((CLASSES, CLASSES), dtype=int)
    for t, p in zip(y.tolist(), preds.tolist()):
        m[t, p] += 1
    lines = ["          predicted", "         " + "".join(f"{d:>5}" for d in range(CLASSES)) + "   correct"]
    for t in range(CLASSES):
        total = m[t].sum()
        acc = f"{m[t, t] / total * 100:5.0f}%" if total else "    -"
        lines.append(f"  true {t} " + "".join(f"{v:>5}" for v in m[t]) + f"   {acc}")
    return "\n".join(lines)


HEAT_STOPS = [(0, (20, 0, 90)), (0.35, (140, 0, 160)), (0.6, (235, 50, 40)), (0.8, (255, 165, 0)), (1, (255, 255, 140))]


def heat_overlay(img: np.ndarray, cam: np.ndarray) -> Image.Image:
    """Stretch a Grad-CAM grid over a photo with the same colours as the web page."""
    h = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((WIDTH, HEIGHT), Image.BILINEAR),
                   dtype=np.float32) / 255
    stops = np.array([v for v, _ in HEAT_STOPS])
    colours = np.array([c for _, c in HEAT_STOPS], dtype=np.float32)
    v = np.clip((h - 0.4) / 0.6, 0, 1)                 # hide weak spots, like the web page
    rgb = np.stack([np.interp(v, stops, colours[:, j]) for j in range(3)], -1)
    alpha = (0.75 * np.sqrt(v))[..., None]
    return Image.fromarray((img * (1 - alpha) + rgb * alpha).clip(0, 255).astype(np.uint8))


def save_mistakes(test, preds, path, model, mean_l, std_l, limit=30):
    """Each wrong test photo, next to its Grad-CAM heatmap for the wrong guess:
    the bright parts are what talked the network into it."""
    wrong = [(it, int(p)) for it, p in zip(test, preds.tolist()) if it[1] != p]
    if not wrong:
        return 0
    step = max(1, len(wrong) // limit)                 # spread the sample over all holds
    wrong = wrong[::step][:limit]
    cpu_model = copy.deepcopy(model).cpu().eval()
    pairs = 3                                          # photo + heatmap, three pairs per row
    rows = math.ceil(len(wrong) / pairs)
    sheet = Image.new("RGB", (pairs * 2 * WIDTH, rows * (HEIGHT + 16)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, ((img, label, _, p_path), pred) in enumerate(wrong):
        _, cam, _ = finger_net.grad_cam(cpu_model, finger_net.to_tensor(img, mean_l, std_l), "coarse", pred)
        x, y = (i % pairs) * 2 * WIDTH, (i // pairs) * (HEIGHT + 16)
        sheet.paste(Image.fromarray(img), (x, y + 16))
        sheet.paste(heat_overlay(img, cam), (x + WIDTH, y + 16))
        hold, num = (p_path.stem.split("_") + ["", ""])[1:3]
        draw.text((x + 3, y + 2), f"is {label}, guessed {pred}   hold {hold} #{num}", fill="black")
    sheet.save(path, quality=85)
    return len(wrong)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--no-augment", action="store_true", help="train without data augmentation (to compare)")
    ap.add_argument("--mirror", action="store_true", help="also mirror photos left/right while augmenting")
    ap.add_argument("--test-only", action="store_true", help="skip the final train on all photos")
    ap.add_argument("--data", type=Path, default=HERE / "data" / "images")
    ap.add_argument("--out", type=Path, default=HERE.parent / "python" / "finger_model.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout = Tee(HERE / "last_training.txt")
    print(f"Training started {datetime.now():%Y-%m-%d %H:%M}  ({' '.join(sys.argv[1:]) or 'default settings'})")

    device = ("mps" if torch.backends.mps.is_available() else
              "cuda" if torch.cuda.is_available() else "cpu")
    items = load_images(args.data)
    if not items:
        sys.exit(f"No photos in {args.data}. Run get_data.py first.")
    counts = np.bincount([it[1] for it in items], minlength=CLASSES)
    holds = [len({it[2] for it in items if it[1] == d}) for d in range(CLASSES)]
    print(f"{len(items)} photos:")
    for d in range(CLASSES):
        print(f"  {d} fingers: {counts[d]:4d} photos in {holds[d]:2d} holds")
    missing = [d for d in range(CLASSES) if counts[d] == 0]
    if missing:
        sys.exit(f"No photos of {missing} fingers yet. Collect every count 0-5 before training.")
    if min(holds) < 6:
        print("  tip: more separate holds (8+ per count, each in a new position) help far more\n"
              "       than more photos per hold. Each hold adds new variety.")

    to_x = lambda its: torch.from_numpy(np.stack([it[0] for it in its])).permute(0, 3, 1, 2).contiguous()
    to_y = lambda its: torch.tensor([it[1] for it in its])
    model = FingerNet()
    print(f"network: {sum(p.numel() for p in model.parameters()):,} weights, device: {device}")

    # ---- step 1: test on holds it has never seen ----
    train, test = split_by_hold(items, args.seed)
    if not test:
        sys.exit("Need at least 2 holds of some finger count so there is something to test on.")
    print(f"\nStep 1 of 2: train on {len(train)} photos, test on {len(test)} photos from "
          f"{len({it[2] for it in test})} held-out holds")
    x_test, y_test = to_x(test), to_y(test)
    model, mean, std, mean_l, std_l = train_model(to_x(train), to_y(train), args, device,
                                                  test=(x_test, y_test), label="test run ")
    test_acc, _, preds = evaluate(model, x_test, y_test, mean, std, device)
    print(f"\nTest accuracy on unseen holds: {test_acc:.1%}")
    print(confusion(y_test, preds))
    n_wrong = save_mistakes(test, preds, HERE / "mistakes.jpg", model, mean_l, std_l)
    if n_wrong:
        print(f"Some of the photos it got wrong are in {HERE / 'mistakes.jpg'}, each next to a heatmap of\n"
              "what made it guess wrong. If a label is wrong (hand half out of view), delete that hold on the web page.")

    # ---- step 2: final model on every photo ----
    if not args.test_only:
        print(f"\nStep 2 of 2: train the final model on all {len(items)} photos")
        model, mean, std, mean_l, std_l = train_model(to_x(items), to_y(items), args, device, label="final")

    model.cpu()
    info = {"trained": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "train_images": len(train) if args.test_only else len(items),
            "val_images": len(test), "val_accuracy": round(test_acc, 4),
            "epochs": args.epochs, "augment": not args.no_augment}
    finger_net.save(args.out, model, mean_l, std_l, info)
    print(f"\nSaved {args.out}\nNow deploy it:  python3 tools/deploy.py finger-lock")


if __name__ == "__main__":
    main()
