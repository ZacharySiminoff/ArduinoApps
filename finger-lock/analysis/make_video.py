#!/usr/bin/env python3
"""Render a silent, stop-motion style explainer of the finger-counting network,
plus a timed voice-over script to record over it.

Usage (from the ArduinoApps folder):
    finger-lock/training/.venv/bin/python finger-lock/analysis/make_video.py

Writes media/finger-lock-how-it-works.mp4 and media/finger-lock-voiceover.md.
Needs pillow, torch and imageio-ffmpeg (all in the training venv). Everything
shown comes from the real system: a real training photo, the trained network's
own filters, feature maps, output and Grad-CAM map, real augmented copies, and
the real training log (training/last_training.txt).

Stop-motion look: the picture changes 8 times a second (each "shot" is held for
3 frames at 24 fps), every paper cut-out shifts by a pixel or two between shots
as if placed by hand, and the exposure flickers slightly.
"""
import re
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
APP = HERE.parent
ROOT = APP.parent
OUT = ROOT / "media" / "finger-lock-how-it-works.mp4"
SCRIPT_OUT = ROOT / "media" / "finger-lock-voiceover.md"
WORK = ROOT / "media" / ".video_work" / "finger-lock"
sys.path[:0] = [str(APP / "python"), str(APP / "training")]

W, H, FPS, HOLD = 1920, 1080, 24, 3          # 8 shots per second, "on threes"
SHOTS_PER_S = FPS / HOLD
MAIN_PHOTO = "3/3_20261115-022834379_014.jpg"
CODE = [2, 0, 4]                              # digits shown being entered in the lock scene

INK = (43, 41, 38)
INK2 = (96, 92, 86)
PAPER = (241, 234, 219)
CARD = (252, 250, 244)
BLUE, ORANGE, AQUA, YELLOW, RED = (42, 120, 214), (235, 104, 52), (27, 175, 122), (237, 161, 0), (214, 69, 65)
STRIP_COLORS = {"yellow": (250, 226, 140), "blue": (190, 214, 245), "pink": (247, 200, 210), "green": (196, 232, 205),
                "white": CARD}


def find_font(name):
    for d in ["/System/Library/Fonts/Supplemental", "/Library/Fonts", "/System/Library/Fonts"]:
        p = Path(d) / name
        if p.exists():
            return str(p)
    return None


F_TITLE = find_font("MarkerFelt.ttc")
F_TEXT = find_font("ChalkboardSE.ttc")
_fonts = {}


def font(kind, size):
    key = (kind, size)
    if key not in _fonts:
        path = F_TITLE if kind == "title" else F_TEXT
        _fonts[key] = ImageFont.truetype(path, size, index=1 if kind == "title" else 0) if path else \
            ImageFont.load_default(size)
    return _fonts[key]


# =====================================================================
# Real data from the network
# =====================================================================

def prepare():
    import torch
    import finger_net
    import train

    torch.manual_seed(0)
    c = finger_net.FingerCounter(APP / "python" / "finger_model.pt")
    img = np.asarray(Image.open(APP / "training" / "data" / "images" / MAIN_PHOTO).convert("RGB"))
    x = finger_net.to_tensor(img, c.mean, c.std)
    acts = {}
    with torch.no_grad():
        h = x
        for i, m in enumerate(c.model.features):
            h = m(h)
            acts[i] = h[0].numpy().copy()
        feats = h.mean(dim=(2, 3))[0].numpy()
        probs = torch.softmax(c.model.classify(h), 1)[0].numpy()
    half = np.asarray(Image.fromarray(img).resize((80, 60), Image.BOX))

    # Which first-layer maps respond to edges / skin / background (measured, not guessed)
    l1 = acts[3]                                           # 32 x 60 x 80, after ReLU
    hf = half.astype(float)
    r, g, b = hf[..., 0], hf[..., 1], hf[..., 2]
    skin = ((r - b) > 28) & (r > 90)
    gray = hf.mean(2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge = gx + gy

    def corr(a, m):
        a, m = a.ravel(), m.ravel().astype(float)
        if a.std() == 0:
            return -1
        return float(np.corrcoef(a, m)[0, 1])

    picks = {}
    used = set()
    for name, target in [("skin", skin), ("edges", edge), ("background", ~skin)]:
        best = max((k for k in range(32) if k not in used), key=lambda k: corr(l1[k], target))
        picks[name] = best
        used.add(best)
    others = sorted((k for k in range(32) if k not in used), key=lambda k: -l1[k].std())[:5]
    map_order = [picks["edges"], picks["skin"], picks["background"]] + others

    # pooling example: a 4x4 patch of the skin map with a good spread of values
    sm = l1[picks["skin"]]
    best_patch, best_score = (0, 0), -1
    for yy in range(0, 56, 2):
        for xx in range(0, 76, 2):
            p = sm[yy:yy + 4, xx:xx + 4]
            score = p.std() * (p.max() > 0.5 * sm.max())
            if score > best_score:
                best_patch, best_score = (yy, xx), score

    # untrained network's guess, for the training scene
    torch.manual_seed(3)
    fresh = finger_net.FingerNet().eval()
    with torch.no_grad():
        p0 = torch.softmax(fresh(x), 1)[0].numpy()

    # real augmented copies
    torch.manual_seed(7)
    xa = torch.from_numpy(np.stack([img] * 6)).permute(0, 3, 1, 2).float() / 255
    aug = (train.augment(xa) * 255).byte().permute(0, 2, 3, 1).numpy()

    # Grad-CAM (the app's default "Smooth" layer)
    _, cam, _ = finger_net.grad_cam(c.model, x, "coarse")

    # lock scene photos: confident examples of each code digit
    lock = []
    for d in CODE:
        ps = sorted((APP / "training" / "data" / "images" / str(d)).glob("*.jpg"))
        rng = np.random.default_rng(d)
        best = None
        for p in rng.choice(ps, min(80, len(ps)), replace=False):
            a = np.asarray(Image.open(p).convert("RGB"))
            pr = c.predict(a)
            if best is None or pr[d] > best[0]:
                best = (pr[d], a)
        lock.append(best[1])

    # real training log
    log = (APP / "training" / "last_training.txt").read_text()
    curve = [(int(e), float(tl), float(ta)) for e, tl, ta in
             re.findall(r"test run\s+epoch\s+(\d+)\s+train loss ([\d.]+).*?test acc\s+([\d.]+)%", log)]
    w1 = c.model.features[1].weight.detach().numpy()      # 32 x 3 x 5 x 5

    ys, xs = np.nonzero(skin)
    hand = (float(xs.mean()) / 80, float(ys.mean()) / 60) if len(xs) else (0.6, 0.5)

    return {"hand": hand, "img": img, "half": half, "acts": acts, "feats": feats, "probs": probs, "p0": p0, "aug": aug,
            "cam": cam, "lock": lock, "curve": curve, "w1": w1, "map_order": map_order, "picks": picks,
            "patch": best_patch}


# =====================================================================
# Stop-motion drawing kit
# =====================================================================

def rng_for(key, shot):
    return np.random.default_rng(zlib.crc32(f"{key}|{shot}".encode()))


def jitter(key, shot, amp=1.6, rot=0.45):
    r = rng_for(key, shot)
    return r.uniform(-amp, amp), r.uniform(-amp, amp), r.uniform(-rot, rot)


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def prog(t, start, dur):
    return smooth((t - start) / dur) if dur > 0 else float(t >= start)


def lerp(a, b, k):
    return a + (b - a) * k


def make_paper(w, h, base, seed, strength=1.0):
    rng = np.random.default_rng(seed)
    coarse = np.asarray(Image.fromarray(rng.normal(0, 1, (h // 16 + 1, w // 16 + 1)).astype(np.float32), "F")
                        .resize((w, h), Image.BICUBIC))
    fine = rng.normal(0, 1, (h, w))
    arr = np.array(base, float)[None, None, :] + (coarse * 3.2 + fine * 2.2)[..., None] * strength
    return arr


_bg = None


def background(shot):
    global _bg
    if _bg is None:
        arr = make_paper(W, H, PAPER, 1)
        yy, xx = np.mgrid[0:H, 0:W]
        vig = 1 - 0.10 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        _bg = np.clip(arr * vig[..., None], 0, 255)
    flicker = 1 + rng_for("flicker", shot).normal(0, 0.011)
    return Image.fromarray(np.clip(_bg * flicker, 0, 255).astype(np.uint8)).convert("RGBA")


_sprites = {}


def card(key, content=None, size=None, fill=CARD, pad=12, shadow=True, rough=True):
    """A paper cut-out holding `content` (PIL image), with a soft shadow. Cached by key."""
    if key in _sprites:
        return _sprites[key]
    if content is not None:
        cw, ch = content.size
    else:
        cw, ch = size
    w, h = cw + 2 * pad, ch + 2 * pad
    seed = zlib.crc32(key.encode())
    paper = make_paper(w, h, fill, seed, strength=0.8)
    face = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8)).convert("RGBA")
    if content is not None:
        face.alpha_composite(content.convert("RGBA"), (pad, pad))
    # slightly irregular, hand-cut outline
    rng = np.random.default_rng(seed)
    pts = []
    n = max(4, int((w + h) / 40))
    for i in range(n):
        pts.append((i / n * w, rng.uniform(0, 2.2) if rough else 0))
    for i in range(n):
        pts.append((w - (rng.uniform(0, 2.2) if rough else 0), i / n * h))
    for i in range(n):
        pts.append((w - i / n * w, h - (rng.uniform(0, 2.2) if rough else 0)))
    for i in range(n):
        pts.append(((rng.uniform(0, 2.2) if rough else 0), h - i / n * h))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    face.putalpha(Image.fromarray(np.minimum(np.asarray(face)[..., 3], np.asarray(mask))))
    m = 22
    sprite = Image.new("RGBA", (w + 2 * m, h + 2 * m), (0, 0, 0, 0))
    if shadow:
        sh = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
        a = Image.new("L", sprite.size, 0)
        a.paste(mask, (m + 5, m + 8))
        a = a.filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.42))
        sh.putalpha(a)
        sprite.alpha_composite(sh)
    sprite.alpha_composite(face, (m, m))
    _sprites[key] = sprite
    return sprite


def cutout(key, im):
    """A paper cut-out that follows the image's own shape (its alpha), with a soft shadow."""
    if key in _sprites:
        return _sprites[key]
    m = 22
    sprite = Image.new("RGBA", (im.width + 2 * m, im.height + 2 * m), (0, 0, 0, 0))
    a = Image.new("L", sprite.size, 0)
    a.paste(im.getchannel("A"), (m + 5, m + 8))
    sh = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    sh.putalpha(a.filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.42)))
    sprite.alpha_composite(sh)
    sprite.alpha_composite(im, (m, m))
    _sprites[key] = sprite
    return sprite


def text_img(text, size, kind="text", color=INK, align="center", spacing=6):
    f = font(kind, size)
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = [int(np.floor(v)) if i < 2 else int(np.ceil(v)) for i, v in
           enumerate(tmp.multiline_textbbox((0, 0), text, font=f, align=align, spacing=spacing))]
    im = Image.new("RGBA", (box[2] - box[0] + 4, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(im).multiline_text((2 - box[0], 2 - box[1]), text, font=f, fill=color, align=align,
                                      spacing=spacing)
    return im


def strip(key, text, size=40, color="yellow", kind="text", ink=INK, pad=14):
    return card(f"strip:{key}:{text}:{size}:{color}", text_img(text, size, kind, ink), fill=STRIP_COLORS[color],
                pad=pad)


def place(canvas, sprite, cx, cy, key, shot, scale=1.0, rot=0.0, amp=1.6, rot_amp=0.45):
    """Paste a sprite centred at (cx, cy) with hand-placed jitter."""
    if scale <= 0.01:
        return
    jx, jy, jr = jitter(key, shot, amp, rot_amp)
    s = sprite
    if abs(scale - 1) > 1e-3:
        s = s.resize((max(1, int(s.width * scale)), max(1, int(s.height * scale))), Image.LANCZOS)
    angle = rot + jr
    if abs(angle) > 0.05:
        s = s.rotate(angle, resample=Image.BICUBIC, expand=True)
    x0, y0 = int(round(cx + jx - s.width / 2)), int(round(cy + jy - s.height / 2))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(s.width, W - x0), min(s.height, H - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    canvas.alpha_composite(s.crop((sx0, sy0, sx1, sy1)), (x0 + sx0, y0 + sy0))


def wobbly_line(draw, pts, key, shot, color=INK, width=6, head=True, amp=1.4):
    r = rng_for(key, shot)
    out = []
    for i in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / 30))
        for k in range(n):
            t = k / n
            out.append((x0 + (x1 - x0) * t + r.uniform(-amp, amp), y0 + (y1 - y0) * t + r.uniform(-amp, amp)))
    out.append(pts[-1])
    draw.line(out, fill=color, width=width, joint="curve")
    if head:
        (x0, y0), (x1, y1) = out[-2], out[-1]
        ang = np.arctan2(y1 - y0, x1 - x0)
        L = 22
        draw.polygon([(x1, y1), (x1 - L * np.cos(ang - 0.45), y1 - L * np.sin(ang - 0.45)),
                      (x1 - L * np.cos(ang + 0.45), y1 - L * np.sin(ang + 0.45))], fill=color)


def frame_box(draw, x0, y0, x1, y1, key, shot, color=ORANGE, width=7):
    wobbly_line(draw, [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], key, shot, color, width, head=False,
                amp=1.0)


def big(arr, scale, resample=Image.NEAREST):
    im = Image.fromarray(arr)
    return im.resize((im.width * scale, im.height * scale), resample)


FM_STOPS = [(0.0, (247, 242, 230)), (0.45, (109, 167, 236)), (1.0, (16, 66, 129))]


def fmap_rgb(m, vmax=None):
    v = m / (vmax if vmax else (np.percentile(m, 99.5) + 1e-6))
    v = np.clip(v, 0, 1)
    stops = np.array([s for s, _ in FM_STOPS])
    cols = np.array([c for _, c in FM_STOPS], float)
    return np.stack([np.interp(v, stops, cols[:, j]) for j in range(3)], -1).astype(np.uint8)


def heat_overlay(img, cam, alpha_scale=1.0):
    """Same look as the web page: weak spots hidden, smooth glow."""
    h = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((img.shape[1], img.shape[0]),
                                                                          Image.BILINEAR), float) / 255
    v = np.clip((h - 0.4) / 0.6, 0, 1)
    stops = np.array([0, .35, .6, .8, 1])
    cols = np.array([(20, 0, 90), (140, 0, 160), (235, 50, 40), (255, 165, 0), (255, 255, 140)], float)
    rgb = np.stack([np.interp(v, stops, cols[:, j]) for j in range(3)], -1)
    a = (0.75 * np.sqrt(v) * alpha_scale)[..., None]
    return (img * (1 - a) + rgb * a).clip(0, 255).astype(np.uint8)


def photo_card(key, arr, width):
    im = Image.fromarray(arr).resize((width, int(width * arr.shape[0] / arr.shape[1])), Image.LANCZOS)
    return card(key, im, pad=10)


# =====================================================================
# Scenes: (name, seconds, draw function, voice-over)
# =====================================================================

D = None


def s_title(cv, t, shot):
    words = ["How", "the", "Finger", "Lock", "counts", "fingers"]
    sps = [strip(f"title{i}", wd, 84, "white", kind="title") for i, wd in enumerate(words)]
    x = (W - sum(sp.width - 6 for sp in sps)) / 2
    for i, sp in enumerate(sps):
        k = prog(t, 0.15 * i, 0.5)
        place(cv, sp, x + sp.width / 2, lerp(-120, 230, k), f"t{i}", shot, rot=(-2 + 4 * (i % 2)))
        x += sp.width - 6
    k = prog(t, 1.6, 0.8)
    place(cv, photo_card("title_photo", D["img"], 620), lerp(2400, 960, k), 640, "tp", shot, rot=-2.5)
    k = prog(t, 3.0, 0.5)
    if k > 0:
        place(cv, strip("sub", "a neural network, built from scratch in PyTorch", 40, "blue"), 960, 975, "sub",
              shot, scale=k)


def s_pixels(cv, t, shot):
    img = D["img"]
    y0, x0, ph, pw = 30, 58, 6, 8                            # the patch we zoom into (around a fingertip)
    pc = photo_card("px_photo", img, 640)
    place(cv, pc, 480, 560, "pxp", shot)
    d = ImageDraw.Draw(cv)
    if t > 1.0:
        sx, sy = 480 - 320 + x0 * 4, 560 - 240 + y0 * 4
        frame_box(d, sx, sy, sx + pw * 4, sy + ph * 4, "pxbox", shot, ORANGE, 5)
        if t > 2.0:
            wobbly_line(d, [(sx + pw * 4 + 10, sy + 10), (1000, 300)], "pxl", shot, ORANGE, 4, head=True)
    tile = 104
    gx0, gy0 = 1010, 250
    patch = img[y0:y0 + ph, x0:x0 + pw]
    n_tiles = int(np.clip((t - 2.2) * 14, 0, ph * pw))
    show_nums = t > 6.0
    for i in range(n_tiles):
        r, c = divmod(i, pw)
        col = tuple(int(v) for v in patch[r, c])
        key = f"tile{r}{c}{show_nums and t > 6 + 0.06 * i}"
        if show_nums and t > 6 + 0.06 * i:
            ink = (255, 255, 255) if sum(col) < 380 else INK
            content = Image.new("RGBA", (tile - 14, tile - 14), col + (255,))
            content.alpha_composite(text_img(f"{col[0]}\n{col[1]}\n{col[2]}", 21, color=ink, spacing=1), (24, 6))
            sp = card(key, content, pad=3, rough=False, shadow=True)
        else:
            sp = card(key, Image.new("RGBA", (tile - 14, tile - 14), col + (255,)), pad=3, rough=False)
        place(cv, sp, gx0 + c * tile + tile / 2, gy0 + r * tile + tile / 2, f"tl{i}", shot, amp=0.8, rot_amp=0.3)
    k = prog(t, 9.6, 0.5)
    if k > 0:
        place(cv, strip("pxn", "160 x 120 pixels x 3 colours = 57,600 numbers", 46, "yellow"), 960, 975, "pxn",
              shot, scale=lerp(1.4, 1.0, k), rot=-1)


def s_neuron(cv, t, shot):
    d = ImageDraw.Draw(cv)
    ex2 = t > 8.6                                              # second example: negative total -> 0
    xs = [0.82, 0.71, 0.64] if not ex2 else [0.20, 0.75, 0.31]
    ws = [1.2, -0.8, 0.5]
    b = -0.15
    total = sum(x * w for x, w in zip(xs, ws)) + b
    out = max(0.0, total)
    ys = [330, 540, 750]
    for i, (x, w, y) in enumerate(zip(xs, ws, ys)):
        k = prog(t, 0.3 + 0.3 * i, 0.4)
        if k > 0:
            place(cv, strip(f"in{i}{ex2}", f"{x:.2f}", 50, "white"), lerp(-100, 300, k), y, f"in{i}", shot)
        if t > 1.6 + 0.4 * i:
            wobbly_line(d, [(390, y), (840, 540)], f"ar{i}", shot, INK2, 5)
            place(cv, strip(f"w{i}", f"x {w:+.1f}", 38, "blue"), 610, lerp(y, 540, 0.45) - 34, f"w{i}", shot)
    if t > 0.5:
        place(cv, strip("inlab", "inputs\n(pixel values)", 30, "white"), 300, 175, "inlab", shot)
    if t > 3.2:
        circ = Image.new("RGBA", (190, 190), (0, 0, 0, 0))
        ImageDraw.Draw(circ).ellipse((4, 4, 186, 186), fill=STRIP_COLORS["yellow"] + (255,), outline=INK, width=4)
        circ.alpha_composite(text_img("Σ", 80, "title"), (62, 32))
        place(cv, cutout("sumc", circ), 930, 540, "sum", shot)
        place(cv, strip("bias", f"+ bias {b:+.2f}", 30, "white"), 930, 690, "bias", shot)
    if t > 4.6:
        place(cv, strip(f"tot{ex2}", f"= {total:+.2f}", 46, "white"), 930, 395, "tot", shot)
    if t > 5.6:
        wobbly_line(d, [(1035, 540), (1250, 540)], "ar_relu", shot, INK2, 5)
        g = Image.new("RGBA", (260, 200), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g)
        gd.line([(20, 150), (240, 150)], fill=INK2, width=3)
        gd.line([(130, 20), (130, 185)], fill=INK2, width=3)
        gd.line([(20, 150), (130, 150), (230, 40)], fill=BLUE, width=8)
        g.alpha_composite(text_img("ReLU", 34), (16, 10))
        place(cv, card("relu", g, fill=CARD), 1400, 540, "relu", shot, rot=1)
    if t > 6.8:
        wobbly_line(d, [(1550, 540), (1690, 540)], "ar_out", shot, INK2, 5)
        k = prog(t, 6.8, 0.4) if not ex2 else prog(t, 10.2, 0.4)
        if not ex2 or t > 10.2:
            place(cv, strip(f"out{ex2}", f"{out:.2f}", 56, "green" if out > 0 else "pink"), 1780, 540, "out",
                  shot, scale=lerp(1.5, 1, k))
    if ex2 and t > 10.4:
        place(cv, strip("neg", "negative becomes 0", 40, "pink"), 1640, 700, "neg", shot, rot=-3)


def s_conv(cv, t, shot):
    half, acts, ch = D["half"], D["acts"], D["picks"]["skin"]
    fm = acts[3][ch]
    S = 8
    left = card("cv_in", big(half, S), pad=10)
    place(cv, left, 470, 600, "cvin", shot)
    place(cv, strip("cv_inl", "input (shrunk to 80 x 60)", 32, "white"), 470, 300, "cvinl", shot)
    # filter tile from the real learned weights
    w = D["w1"][ch].transpose(1, 2, 0)
    wv = ((w - w.min()) / (w.max() - w.min() + 1e-9) * 255).astype(np.uint8)
    k = prog(t, 0.4, 0.5)
    place(cv, card("cv_filt", big(wv, 26), pad=8), 960, lerp(-150, 330, k), "cvf", shot, rot=2)
    if t > 1.0:
        place(cv, strip("cv_fl", "5 x 5 filter\n(learned)", 30, "blue"), 960, 500, "cvfl", shot)
    # scan position: first a few single steps, then sweeping faster row by row
    total = 60 * 80
    if t < 1.5:
        pos = 0
    elif t < 5.5:
        pos = int((t - 1.5) * SHOTS_PER_S) * 1                 # one step per shot along the first row
    else:
        pos = int(32 + (total - 32) * smooth((t - 5.5) / 9.5))
    pos = min(pos, total - 1)
    py, px = divmod(pos, 80)
    rev = np.zeros_like(fm)
    flat = rev.reshape(-1)
    flat[:pos + 1] = fm.reshape(-1)[:pos + 1]
    vmax = np.percentile(fm, 99.5) + 1e-6
    out = fmap_rgb(rev, vmax)
    out[rev.reshape(fm.shape) == 0] = (233, 226, 210)
    out.reshape(-1, 3)[pos + 1:] = (233, 226, 210)
    right = card(f"cv_out{shot}", big(out, S), pad=10)
    _sprites.pop(f"cv_out{shot - 1}", None)
    place(cv, right, 1450, 600, "cvout", shot)
    place(cv, strip("cv_outl", "feature map", 32, "white"), 1450, 300, "cvoutl", shot)
    d = ImageDraw.Draw(cv)
    if t < 15.2:
        bx = 470 - 320 + (px - 2) * S
        by = 600 - 240 + (py - 2) * S
        frame_box(d, bx, by, bx + 5 * S, by + 5 * S, "cvbox", shot, ORANGE, 5)
        ox = 1450 - 320 + px * S
        oy = 600 - 240 + py * S
        frame_box(d, ox - 2, oy - 2, ox + S + 2, oy + S + 2, "cvobox", shot, ORANGE, 4)
    k = prog(t, 2.2, 0.5)
    if k > 0:
        place(cv, strip("cv_ma", "multiply & add = one number", 34, "yellow"), 960, 1000, "cvma", shot, scale=k)


def s_filters(cv, t, shot):
    w1, acts = D["w1"], D["acts"]
    n = int(np.clip(t * 18, 0, 32))
    for i in range(n):
        w = w1[i].transpose(1, 2, 0)
        wv = ((w - w.min()) / (w.max() - w.min() + 1e-9) * 255).astype(np.uint8)
        r, c = divmod(i, 4)
        place(cv, card(f"fl{i}", big(wv, 11), pad=4, rough=False), 120 + c * 78, 165 + r * 104, f"fl{i}", shot,
              amp=0.8)
    if t > 0.3:
        place(cv, strip("fl_l", "32 filters", 34, "blue"), 237, 1010, "fll", shot)
    names = {D["picks"]["edges"]: "edges", D["picks"]["skin"]: "skin", D["picks"]["background"]: "background"}
    for j, ch in enumerate(D["map_order"]):
        k = prog(t, 2.0 + 0.45 * j, 0.35)
        if k <= 0:
            continue
        r, c = divmod(j, 4)
        cx, cy = 790 + c * 300, 330 + r * 340
        place(cv, card(f"fm{ch}", big(fmap_rgb(acts[3][ch]), 3), pad=8), cx, cy, f"fm{j}", shot,
              scale=lerp(0.4, 1.0, k), rot=(-1.5 + 3 * ((j * 7) % 3) / 2))
        if ch in names and t > 6.4 + 0.5 * list(names).index(ch):
            place(cv, strip(f"fmn{ch}", names[ch], 36, "yellow"), cx, cy + 128, f"fmn{j}", shot, rot=-3)


def s_pool(cv, t, shot):
    acts, ch = D["acts"], D["picks"]["skin"]
    fm = acts[3][ch]
    yy, xx = D["patch"]
    p = fm[yy:yy + 4, xx:xx + 4]
    vals = np.round(p / (fm.max() + 1e-9) * 99).astype(int)
    cell = 120
    gx, gy = 330, 300
    show_grid = t < 8.3
    block_colors = [ORANGE, AQUA, YELLOW, BLUE]
    d = ImageDraw.Draw(cv)
    if show_grid:
        for r in range(4):
            for c in range(4):
                col = tuple(int(v) for v in fmap_rgb(np.array([[vals[r, c]]]), 99)[0, 0])
                ink = (255, 255, 255) if sum(col) < 400 else INK
                content = Image.new("RGBA", (cell - 16, cell - 16), col + (255,))
                ti = text_img(str(vals[r, c]), 40, color=ink)
                content.alpha_composite(ti, ((cell - 16 - ti.width) // 2, (cell - 16 - ti.height) // 2))
                place(cv, card(f"pc{r}{c}{vals[r, c]}", content, pad=4, rough=False), gx + c * cell + cell / 2,
                      gy + r * cell + cell / 2, f"pc{r}{c}", shot, amp=0.7)
        place(cv, strip("pl_in", "a 4 x 4 piece of a feature map", 30, "white"), gx + 2 * cell, gy - 70, "plin", shot)
        place(cv, strip("pl_out", "after pooling", 30, "white"), 1490, gy - 70, "plout", shot)
        for bi in range(4):
            start = 1.0 + 1.6 * bi
            if t < start:
                continue
            br, bc = divmod(bi, 2)
            x0, y0 = gx + bc * 2 * cell, gy + br * 2 * cell
            frame_box(d, x0 + 4, y0 + 4, x0 + 2 * cell - 4, y0 + 2 * cell - 4, f"pb{bi}", shot, block_colors[bi], 7)
            blk = vals[br * 2:br * 2 + 2, bc * 2:bc * 2 + 2]
            mr, mc = np.unravel_index(blk.argmax(), blk.shape)
            mx = blk.max()
            sx, sy = x0 + mc * cell + cell / 2, y0 + mr * cell + cell / 2
            tx, ty = 1370 + bc * cell + cell / 2, gy + 60 + br * cell + cell / 2
            k = prog(t, start + 0.4, 0.8)
            col = tuple(int(v) for v in fmap_rgb(np.array([[mx]]), 99)[0, 0])
            ink = (255, 255, 255) if sum(col) < 400 else INK
            content = Image.new("RGBA", (cell - 16, cell - 16), col + (255,))
            ti = text_img(str(mx), 40, color=ink)
            content.alpha_composite(ti, ((cell - 16 - ti.width) // 2, (cell - 16 - ti.height) // 2))
            place(cv, card(f"pm{bi}{mx}", content, pad=4, rough=False), lerp(sx, tx, k), lerp(sy, ty, k) -
                  60 * np.sin(np.pi * k), f"pm{bi}", shot, amp=0.7)
        if t > 7.0:
            place(cv, strip("pl_max", "keep the biggest of each 2 x 2", 36, "yellow"), 960, 920, "plmax", shot)
    else:
        k = prog(t, 8.6, 1.6)
        sw = int(lerp(640, 320, k))
        full = fmap_rgb(fm)
        im = Image.fromarray(full).resize((sw, int(sw * 0.75)), Image.NEAREST)
        if k >= 1:
            pooled = fmap_rgb(acts[4][ch])
            im = Image.fromarray(pooled).resize((320, 240), Image.NEAREST)
        place(cv, card(f"plshrink{sw}{k >= 1}", im, pad=10), 960, 520, "plshrink", shot)
        place(cv, strip(f"pl_size{k >= 1}", "60 x 80" if k < 1 else "30 x 40", 40, "white"), 960, 840, "plsize",
              shot)
        if t > 10.4:
            place(cv, strip("pl_4x", "4x fewer numbers, strong responses kept", 36, "yellow"), 960, 960, "pl4x",
                  shot)


LAYERS = [(4, 32, "30 x 40"), (8, 48, "15 x 20"), (12, 64, "7 x 10"), (16, 96, "3 x 5"), (20, 128, "1 x 2")]
RF = [12, 24, 48, 96, 160]


def s_stack(cv, t, shot):
    acts = D["acts"]
    d = ImageDraw.Draw(cv)
    PW, PX, PY = 360, 220, 520                              # input photo card width and centre
    place(cv, photo_card("st_in", D["img"], PW), PX, PY, "stin", shot)
    place(cv, strip("st_inl", "photo\n120 x 160", 32, "white"), PX, PY + 230, "stinl", shot)
    xs = [600, 940, 1240, 1510, 1760]
    disp = [290, 240, 200, 160, 120]
    shown = 0
    for i, ((idx, n, size), x, dw) in enumerate(zip(LAYERS, xs, disp)):
        start = 1.0 + 2.4 * i
        k = prog(t, start, 0.6)
        if k <= 0:
            continue
        shown = i + 1
        a = acts[idx]
        ch = int(np.argmax(a.reshape(a.shape[0], -1).std(1)))
        m = fmap_rgb(a[ch])
        im = Image.fromarray(m).resize((dw, max(8, int(dw * a.shape[1] / a.shape[2]))), Image.NEAREST)
        for back in (2, 1):
            bm = fmap_rgb(a[(ch + 7 * back) % a.shape[0]])
            bim = Image.fromarray(bm).resize(im.size, Image.NEAREST)
            place(cv, card(f"stb{i}{back}", bim, pad=6), x + 16 * back, PY - 16 * back, f"stb{i}{back}", shot,
                  scale=k)
        place(cv, card(f"st{i}", im, pad=6), x, PY, f"st{i}", shot, scale=k)
        place(cv, strip(f"stl{i}", f"{n} maps\n{size}", 32, "white"), x, PY + 230, f"stl{i}", shot, scale=k)
        px = xs[i - 1] + disp[i - 1] / 2 + 40 if i else PX + PW / 2 + 20
        wobbly_line(d, [(px, PY), (x - dw / 2 - 26, PY)], f"sta{i}", shot, INK2, 5)
    if shown:
        place(cv, strip("st_c", "each step: convolution, ReLU, pooling", 38, "blue"), 1180, 230, "stc", shot)
        rf = RF[shown - 1]
        s = PW / 160                                        # photo card shows the 160 x 120 image PW wide
        PH = PW * 0.75
        left, top = PX - PW / 2, PY - PH / 2
        hb = min(rf, 160) * s / 2
        vb = min(hb, PH / 2)
        cx = np.clip(left + D["hand"][0] * PW, left + hb, left + PW - hb) if hb < PW / 2 else PX
        cy = np.clip(top + D["hand"][1] * PH, top + vb, top + PH - vb)
        frame_box(d, cx - hb, cy - vb, cx + hb, cy + vb, "strf", shot, ORANGE, 6)
        place(cv, strip(f"st_rf{shown}", f"layer {shown} sees ~{min(rf, 160)} px", 32, "yellow"), PX, PY - 210,
              "strf", shot, rot=-2)
    if t > 13.6:
        place(cv, strip("st_whole", "by the last layer, each feature sees the whole hand", 40, "yellow"), 960, 930,
              "stwhole", shot, rot=-1)


def s_output(cv, t, shot):
    feats, probs = D["feats"], D["probs"]
    d = ImageDraw.Draw(cv)
    fv = feats / (feats.max() + 1e-9)
    n = int(np.clip((t - 0.4) * 50, 0, 128))
    for i in range(n):
        r, c = divmod(i, 8)
        col = tuple(int(v) for v in fmap_rgb(np.array([[fv[i]]]), 1.0)[0, 0])
        place(cv, card(f"ft{i}", Image.new("RGBA", (34, 34), col + (255,)), pad=2, rough=False, shadow=False),
              150 + c * 44, 160 + r * 46, f"ft{i}", shot, amp=0.6, rot_amp=0.2)
    if t > 0.5:
        place(cv, strip("o_feat", "128 features\n(each averaged\nover the image)", 28, "white"), 300, 950, "ofeat",
              shot)
    if t > 3.4:
        wobbly_line(d, [(560, 520), (860, 520)], "o_lin", shot, INK2, 6)
        place(cv, strip("o_linl", "linear layer", 32, "blue"), 710, 450, "olinl", shot)
    base_y, bw, gap, maxh = 860, 110, 42, 560
    for j in range(6):
        k = prog(t, 4.6 + 0.35 * j, 0.9)
        x = 930 + j * (bw + gap)
        hgt = max(6, probs[j] * maxh * k)
        col = BLUE if j == int(probs.argmax()) else (170, 190, 215)
        place(cv, card(f"ob{j}{int(hgt)}", Image.new("RGBA", (bw, int(hgt)), col + (255,)), pad=3, rough=False),
              x + bw / 2, base_y - hgt / 2, f"ob{j}", shot, amp=0.6, rot_amp=0.2)
        place(cv, strip(f"obl{j}", str(j), 40, "white"), x + bw / 2, base_y + 55, f"obl{j}", shot)
        if t > 7.0:
            place(cv, strip(f"obp{j}", f"{probs[j] * 100:.0f}%", 28, "white"), x + bw / 2, base_y - hgt - 40,
                  f"obp{j}", shot, scale=0.9)
    if t > 6.0:
        place(cv, strip("o_soft", "softmax: scores become probabilities", 34, "yellow"), 1360, 150, "osoft", shot)
    if t > 9.6:
        top = int(probs.argmax())
        place(cv, strip("o_ans", f"{top} fingers · {probs[top] * 100:.0f}%", 54, "green", kind="title"), 1360, 1000,
              "oans", shot, scale=lerp(1.4, 1, prog(t, 9.6, 0.4)), rot=-2)


def bars_card(key, probs, width=420, height=240, highlight=None):
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    bw = width // 6 - 14
    for j in range(6):
        x = j * (width // 6) + 7
        h = max(3, int(probs[j] * (height - 50)))
        col = BLUE if j == highlight else (170, 190, 215)
        dr.rectangle([x, height - 36 - h, x + bw, height - 36], fill=col)
        im.alpha_composite(text_img(str(j), 26), (x + bw // 2 - 8, height - 34))
    return card(key, im, pad=10)


def s_train(cv, t, shot):
    d = ImageDraw.Draw(cv)
    p0, probs = D["p0"], D["probs"]
    loss0, loss1 = -np.log(p0[3] + 1e-9), -np.log(probs[3] + 1e-9)
    if t < 8.0:
        place(cv, photo_card("tr_photo", D["img"], 420), 330, 470, "trp", shot)
        place(cv, strip("tr_true", "label: 3 fingers", 32, "white"), 330, 720, "trt", shot)
        trained = t > 5.8
        k = prog(t, 5.8, 1.2)
        mix = p0 * (1 - k) + probs * k if trained else p0
        place(cv, bars_card(f"tr_b{int(k * 8)}", mix, highlight=int(mix.argmax())), 1450, 430, "trb", shot)
        place(cv, strip(f"tr_g{trained}", "untrained guess" if not trained else "after training", 32,
                        "white"), 1450, 650, "trg", shot)
        if t > 1.6:
            place(cv, strip(f"tr_loss{trained and k >= 1}",
                            f"cross-entropy loss = {loss0 if not (trained and k >= 1) else loss1:.2f}", 40,
                            "pink" if not (trained and k >= 1) else "green"), 960, 860, "trl", shot)
        if 3.0 < t < 6.4:
            # backpropagation: a red "error" arrow sweeps back through the layers, step by step
            kk = prog(t, 3.0, 2.6)
            xs = [1200, 1050, 900, 750, 600]
            for i, x in enumerate(xs):
                place(cv, card(f"tr_layer{i}", Image.new("RGBA", (40, 150 - i * 12), (205, 216, 232, 255)),
                               pad=4), x, 230, f"trl{i}", shot)
            hx = lerp(1260, 560, kk)
            wobbly_line(d, [(1260, 330), (hx, 330)], "tr_bp", shot, RED, 7)
            place(cv, strip("tr_bpl", "backpropagation: nudge every weight", 32, "pink"), 900, 110, "trbpl", shot)
    elif t < 13.8:
        place(cv, photo_card("tr_photo2", D["img"], 380), 960, 540, "trp2", shot)
        spots = [(380, 280, -8), (960, 175, 4), (1540, 280, 9), (380, 800, 6), (960, 905, -5), (1540, 800, -9)]
        for i, (x, y, r) in enumerate(spots):
            k = prog(t, 8.3 + 0.5 * i, 0.4)
            if k > 0:
                place(cv, photo_card(f"tr_aug{i}", D["aug"][i], 300), x, y, f"tra{i}", shot, scale=k, rot=r)
        if t > 11.6:
            place(cv, strip("tr_augl", "rotated · shifted · zoomed · re-lit", 36, "yellow"), 960, 1020, "traugl",
                  shot)
    else:
        curve = D["curve"]
        gx0, gy0, gw, gh = 360, 220, 1200, 600
        axes = Image.new("RGBA", (gw + 120, gh + 120), (0, 0, 0, 0))
        ad = ImageDraw.Draw(axes)
        ad.line([(80, 20), (80, gh + 40), (gw + 100, gh + 40)], fill=INK2, width=4)
        for pct in (0, 50, 100):
            yy = 40 + gh - pct / 100 * gh
            ad.line([(72, yy), (gw + 100, yy)], fill=(225, 218, 200), width=2)
            axes.alpha_composite(text_img(f"{pct}%", 24, color=INK2), (6, int(yy) - 14))
        axes.alpha_composite(text_img("training passes (epochs)", 26, color=INK2), (gw // 2 - 120, gh + 60))
        place(cv, card("tr_axes", axes, pad=10), gx0 + gw / 2 + 40, gy0 + gh / 2 + 40, "trax", shot, amp=0.8)
        n = int(np.clip((t - 14.2) * 2.4, 0, len(curve)))
        pts = []
        for e, _, acc in curve[:n]:
            x = gx0 - 60 + 80 + 10 + (e / curve[-1][0]) * (gw - 10)
            y = gy0 - 60 + 40 + gh - acc / 100 * gh + 10
            pts.append((x, y))
        if len(pts) > 1:
            wobbly_line(d, pts, "tr_curve", shot, BLUE, 6, head=False, amp=0.8)
        for i, (x, y) in enumerate(pts):
            d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=BLUE, outline=CARD, width=3)
        place(cv, strip("tr_cl", "accuracy on holds it never trained on", 32, "white"), 960, 150, "trcl", shot)
        if n == len(curve) and t > 19.0:
            place(cv, strip("tr_final", f"{curve[-1][2]:.0f}% right", 56, "green", kind="title"), 1330, 640,
                  "trfin", shot, scale=lerp(1.4, 1, prog(t, 19.0, 0.4)), rot=-3)


def s_gradcam(cv, t, shot):
    k = np.floor(prog(t, 1.4, 3.2) * 8) / 8                  # heat fades in, one notch per shot
    arr = heat_overlay(D["img"].astype(float), D["cam"], k) if k > 0 else D["img"]
    place(cv, photo_card(f"gc{k}", arr, 900), 960, 500, "gc", shot)
    if t > 5.0:
        place(cv, strip("gc_l", "where it looked: Grad-CAM", 44, "yellow"), 960, 980, "gcl", shot, rot=-1)


def lock_icon(opened):
    im = Image.new("RGBA", (260, 330), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    lift = 55 * opened
    steel = (120, 120, 128)
    dr.arc((55, 40 - lift, 205, 190 - lift), 180, 360, fill=steel, width=26)
    dr.line([(68, 115 - lift), (68, 165)], fill=steel, width=26)            # left leg stays in the body
    dr.line([(192, 115 - lift), (192, 165 - lift)], fill=steel, width=26)   # right leg comes out
    dr.rounded_rectangle((20, 150, 240, 320), 22, fill=(240, 186, 60), outline=INK, width=5)
    dr.ellipse((112, 205, 148, 241), fill=INK)
    dr.rectangle((124, 230, 136, 280), fill=INK)
    return im


def s_lock(cv, t, shot):
    d = ImageDraw.Draw(cv)
    boxes_x = [760, 960, 1160]
    for i in range(3):
        accepted = t > 1.0 + 3.0 * i + 2.0
        content = Image.new("RGBA", (130, 160), (0, 0, 0, 0))
        if accepted:
            ti = text_img(str(CODE[i]), 110, "title")
            content.alpha_composite(ti, ((130 - ti.width) // 2, (160 - ti.height) // 2))
        place(cv, card(f"lk_box{i}{accepted}", content, fill=CARD if not accepted else STRIP_COLORS["green"]),
              boxes_x[i], 170, f"lkb{i}", shot)
    cur = int(np.clip((t - 1.0) // 3.0, 0, 2))
    if t < 10.0:
        k = prog(t, 1.0 + 3.0 * cur, 0.5)
        place(cv, photo_card(f"lk_ph{cur}", D["lock"][cur], 560), lerp(-400, 600, k), 600, f"lkp{cur}", shot,
              rot=-2)
        hold = np.clip((t - (1.5 + 3.0 * cur)) / 1.5, 0, 1)
        bar = Image.new("RGBA", (520, 46), (226, 220, 205, 255))
        ImageDraw.Draw(bar).rectangle((0, 0, int(520 * hold), 46), fill=AQUA)
        place(cv, card(f"lk_bar{int(hold * 12)}", bar, pad=6), 600, 900, "lkbar", shot)
        place(cv, strip("lk_hold", "hold 1.5 s", 32, "white"), 600, 975, "lkhold", shot)
    opened = prog(t, 10.4, 1.4)
    opened = np.floor(opened * 6) / 6
    place(cv, cutout(f"lk_lock{opened}", lock_icon(opened)), 1450, 620, "lkl", shot)
    if t > 11.6:
        place(cv, strip("lk_motor", "motor pin HIGH for 0.2 s: unlocked!", 36, "green"), 1450, 900, "lkm", shot,
              rot=-2)
    if t > 13.0:
        place(cv, strip("lk_board", "all running on the Arduino UNO Q", 32, "blue"), 960, 1010, "lkboard", shot)


def s_end(cv, t, shot):
    d = ImageDraw.Draw(cv)
    place(cv, photo_card("end_ph", D["img"], 460), 480, 520, "endp", shot, rot=-2)
    if t > 0.6:
        wobbly_line(d, [(760, 520), (1180, 520)], "end_ar", shot, INK2, 8)
        place(cv, strip("end_net", "CNN", 44, "blue", kind="title"), 970, 440, "endnet", shot)
    if t > 1.2:
        place(cv, strip("end_3", "3", 200, "green", kind="title"), 1420, 520, "end3", shot, rot=3)
    if t > 2.0:
        place(cv, strip("end_t", "pixels in, a number out", 56, "yellow", kind="title"), 960, 900, "endt", shot,
              rot=-1)


def voice(d):
    p = d["probs"]
    top = int(p.argmax())
    acc = d["curve"][-1][2]
    return [
        ("Title", 6, s_title,
         "This is how my finger lock knows how many fingers I'm holding up."),
        ("A photo is numbers", 13, s_pixels,
         "To a computer, a photo is just numbers. Our camera image is 160 by 120 pixels, and every pixel has a red, "
         "a green and a blue value. That's 57,600 numbers."),
        ("A neuron", 14, s_neuron,
         "The basic building block is a neuron. It multiplies each input by a weight, adds them up, and if the "
         "total is negative, it outputs zero instead. That rule is called ReLU."),
        ("Convolution", 19, s_conv,
         "A convolution takes one small neuron, a five-by-five filter, and slides it across the whole image, one "
         "step at a time. Wherever the image matches the filter's pattern, the output lights up. The result is a "
         "new image, called a feature map."),
        ("Many filters", 10, s_filters,
         "Our first layer has 32 filters, all learned from my photos. Some respond to edges, some to skin, and "
         "some to the background."),
        ("Pooling", 12, s_pool,
         "Next comes pooling. In every two-by-two block, we keep only the biggest number. The map gets four "
         "times smaller, but the strong responses survive."),
        ("Stacking layers", 17, s_stack,
         "We stack this five times: convolution, ReLU, pooling. Each layer builds on the one before, so it sees "
         "a bigger piece of the image. By the last layer, every feature can see the whole hand at once."),
        ("The answer", 15, s_output,
         "Those 128 features are averaged and fed into one linear layer, which gives six scores, one for each "
         "answer from zero to five. Softmax turns the scores into probabilities. "
         f"Here: {top} fingers, {p[top] * 100:.0f} percent."),
        ("Training", 23, s_train,
         "To learn, the network starts out guessing randomly. Cross-entropy loss measures how wrong it is, and "
         "backpropagation nudges every weight to be a little less wrong. I also rotated, shifted, zoomed and "
         "re-lit every photo, so it saw far more variety. After a hundred passes, it gets "
         f"{acc:.0f} percent of photos from brand-new holds right."),
        ("Where it looks", 12, s_gradcam,
         "We can even ask the network where it looked. This Grad-CAM heatmap shows what pushed it toward its "
         "answer: the spot where my fingers split apart."),
        ("The lock", 17, s_lock,
         "In the lock, this runs right on the Arduino UNO Q, several times a second. A digit only counts after I "
         "hold it for one and a half seconds, which filters out mistakes. Three right digits, and the motor opens "
         "the safe."),
        ("End", 5, s_end,
         "Pixels in, a number out. That's the whole network."),
    ]


# =====================================================================
# Rendering
# =====================================================================

def init_worker(data):
    global D
    D = data


def render_scene(args):
    import imageio_ffmpeg
    import subprocess
    idx, name, secs, fn_name = args
    fn = globals()[fn_name]
    path = WORK / f"scene{idx:02d}.mp4"
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
                           str(path)], stdin=subprocess.PIPE)
    shots = int(round(secs * SHOTS_PER_S))
    base = idx * 10000
    for s in range(shots):
        t = s / SHOTS_PER_S
        cv = background(base + s)
        fn(cv, t, base + s)
        data = cv.convert("RGB").tobytes()
        for _ in range(HOLD):
            ff.stdin.write(data)
    ff.stdin.close()
    ff.wait()
    return idx, path


def write_script(scenes):
    lines = ["# Voice-over script: How the Finger Lock's neural network works", "",
             "Read each part starting at its timestamp. The video is silent, with no captions, so you can record "
             "this over it (Zoom, QuickTime, or any screen recorder). It's about "
             f"{sum(s[1] for s in scenes) // 60} min {sum(s[1] for s in scenes) % 60} s long, at a relaxed pace "
             "(about 2.3 words a second). If you run over, it's fine to pause the video at the end of a part.", "",
             "**One-take option:** play `finger-lock-teleprompter.mp4` and read along as the words light up "
             "(karaoke style). It starts with a 3-second countdown, so record your voice, cut the first 3.0 seconds "
             "off the recording, and drop it onto `finger-lock-how-it-works.mp4` at 0:00. It lines up exactly.", ""]
    start = 0
    for name, secs, _, text in scenes:
        lines += [f"## {start // 60}:{start % 60:02d}–{(start + secs) // 60}:{(start + secs) % 60:02d}  {name}", "",
                  text, ""]
        start += secs
    SCRIPT_OUT.write_text("\n".join(lines))


def main():
    import subprocess
    import imageio_ffmpeg
    WORK.mkdir(parents=True, exist_ok=True)
    print("preparing real data from the network ...", flush=True)
    data = prepare()
    scenes = voice(data)
    write_script(scenes)
    print(f"script: {SCRIPT_OUT}")
    jobs = [(i, name, secs, fn.__name__) for i, (name, secs, fn, _) in enumerate(scenes)]
    only = [int(a) for a in sys.argv[1:]]
    if only:
        jobs = [j for j in jobs if j[0] in only]
    with Pool(min(8, len(jobs)), initializer=init_worker, initargs=(data,)) as pool:
        for idx, path in pool.imap_unordered(render_scene, jobs):
            print(f"  rendered scene {idx}: {scenes[idx][0]}", flush=True)
    if only:
        return
    listing = WORK / "scenes.txt"
    listing.write_text("".join(f"file '{WORK / f'scene{i:02d}.mp4'}'\n" for i in range(len(scenes))))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(OUT)], check=True)
    total = sum(s[1] for s in scenes)
    print(f"{OUT}  ({total // 60}:{total % 60:02d})")


if __name__ == "__main__":
    main()
