#!/usr/bin/env python3
"""Render a karaoke-style teleprompter for recording the voice-over in one take.

Usage (from the ArduinoApps folder, after make_video.py):
    finger-lock/training/.venv/bin/python finger-lock/analysis/make_teleprompter.py

Writes media/finger-lock-teleprompter.mp4: a 3 s countdown, then the explainer's
exact timeline (same scenes, same seconds, same text as make_video.py), with
each word lighting up when it should be said and a small live preview of the
explainer in the corner. Record yourself reading it, cut the first 3 seconds
off the recording, and the audio lines up with media/finger-lock-how-it-works.mp4.
"""
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_video as mv  # noqa: E402

OUT = mv.ROOT / "media" / "finger-lock-teleprompter.mp4"
EXPLAINER = mv.OUT
WORK = mv.WORK / "teleprompter"
W, H, FPS = 1920, 1080, 24
LEAD_IN = 3.0              # countdown before the explainer's 0:00
TAIL = 2.0
BG, DIM, SPOKEN, NOW, MUTED = (22, 24, 29), (120, 126, 138), (255, 211, 77), (255, 255, 255), (92, 97, 108)
PIP_W, PIP_H = 384, 216
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=True):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


F_TEXT, F_HEAD, F_SMALL, F_BIG = font(64), font(36), font(30, False), font(260)


def word_weight(w):
    core = re.sub(r"[^\w]", "", w)
    digits = sum(ch.isdigit() for ch in core)
    return 2.0 + len(core) + 1.5 * digits          # numbers take longer to say ("fifty-seven thousand ...")


def pause_after(w):
    return 6.0 if w[-1] in ".:!?" else 3.0 if w[-1] in ",;" else 0.0


def timeline(scenes):
    """[(name, start, end, words, [(word, t0, t1)])] on the explainer's clock."""
    out, start = [], 0.0
    for name, secs, _, text in scenes:
        words = text.split()
        a, b = start + 0.25, start + secs - 0.55   # breath at the start and end of each part
        units = []
        for w in words:
            units.append(("w", w, word_weight(w)))
            if pause_after(w):
                units.append(("p", None, pause_after(w)))
        if units and units[-1][0] == "p":
            units.pop()
        total = sum(u[2] for u in units)
        t, timed = a, []
        for kind, w, wt in units:
            d = (b - a) * wt / total
            if kind == "w":
                timed.append((w, t, t + d))
            t += d
        out.append((name, start, start + secs, timed))
        start += secs
    return out


TEXT_TOP, TEXT_BOTTOM = 175, H - PIP_H - 70          # keep the text clear of the header and the preview
_layouts = {}


def layout(timed):
    """Pick the biggest font that fits, wrap into centred lines -> (font, [(word, x, y, t0, t1, width)])."""
    key = id(timed)
    if key not in _layouts:
        for size in (64, 58, 52, 46):
            f = font(size)
            placed, height = _wrap(timed, f, line_h=int(size * 1.42))
            if height <= TEXT_BOTTOM - TEXT_TOP:
                break
        _layouts[key] = (f, placed)
    return _layouts[key]


def _wrap(timed, f, line_h, max_w=1560):
    lines, cur, cur_w = [], [], 0
    space = f.getlength(" ")
    for w, t0, t1 in timed:
        ww = f.getlength(w)
        if cur and cur_w + space + ww > max_w:
            lines.append((cur, cur_w))
            cur, cur_w = [], 0
        cur_w += (space if cur else 0) + ww
        cur.append((w, ww, t0, t1))
    if cur:
        lines.append((cur, cur_w))
    height = len(lines) * line_h
    top = (TEXT_TOP + TEXT_BOTTOM) / 2 - height / 2
    placed = []
    for i, (ws, lw) in enumerate(lines):
        x = (W - lw) / 2
        for w, ww, t0, t1 in ws:
            placed.append((w, x, top + i * line_h, t0, t1, ww))
            x += ww + space
    return placed, height


def fmt(t):
    t = max(0, t)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def draw_frame(tl, idx, t, pip):
    """t is on the explainer's clock (negative during the countdown)."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    if pip is not None:
        im.paste(Image.fromarray(pip), (W - PIP_W - 40, H - PIP_H - 40))
        d.rectangle((W - PIP_W - 41, H - PIP_H - 41, W - 39, H - 39), outline=MUTED, width=2)
    if t < 0:
        n = int(np.ceil(-t))
        d.text((W / 2, 400), str(n), font=F_BIG, fill=SPOKEN, anchor="mm")
        d.text((W / 2, 620), "start recording · first words at 0:00", font=F_HEAD, fill=DIM, anchor="mm")
        first = " ".join(w for w, _, _ in tl[0][3])
        d.text((W / 2, 720), first, font=F_SMALL, fill=MUTED, anchor="mm")
        return im
    name, s0, s1, timed = tl[idx]
    # header: part name, clock, progress through this part
    d.text((80, 70), f"{idx + 1}/{len(tl)}  {name}", font=F_HEAD, fill=DIM)
    d.text((W - 80, 70), f"{fmt(t)} / {fmt(tl[-1][2])}", font=F_HEAD, fill=DIM, anchor="ra")
    d.rounded_rectangle((80, 130, W - 80, 138), 4, fill=(44, 47, 55))
    k = (t - s0) / (s1 - s0)
    d.rounded_rectangle((80, 130, 80 + (W - 160) * min(max(k, 0), 1), 138), 4, fill=MUTED)
    f, placed = layout(timed)
    under = int(f.size * 1.25)
    for w, x, y, t0, t1, ww in placed:
        if t >= t1:
            d.text((x, y), w, font=f, fill=SPOKEN)
        elif t >= t0:                                  # karaoke fill sweeps across the current word
            d.text((x, y), w, font=f, fill=NOW)
            frac = (t - t0) / (t1 - t0)
            layer = Image.new("RGBA", (int(ww) + 8, under + 10), (0, 0, 0, 0))
            ImageDraw.Draw(layer).text((0, 0), w, font=f, fill=SPOKEN)
            cut = layer.crop((0, 0, max(1, int(layer.width * frac)), layer.height))
            im.paste(cut, (int(x), int(y)), cut)
            d.rounded_rectangle((x, y + under, x + ww, y + under + 6), 3, fill=SPOKEN)
        else:
            d.text((x, y), w, font=f, fill=DIM)
    # up next, for the last 3 seconds of a part
    if idx + 1 < len(tl) and s1 - t < 3.0:
        nxt = tl[idx + 1]
        preview = " ".join(w for w, _, _ in nxt[3][:9]) + " …"
        d.text((80, H - 150), f"next ({fmt(nxt[1])})  {nxt[0]}", font=F_HEAD, fill=DIM)
        d.text((80, H - 100), preview, font=F_SMALL, fill=MUTED)
    return im


def pip_reader(start, seconds):
    exe = __import__("imageio_ffmpeg").get_ffmpeg_exe()
    p = subprocess.Popen([exe, "-loglevel", "error", "-ss", f"{max(start, 0):.3f}", "-i", str(EXPLAINER),
                          "-t", f"{seconds:.3f}", "-vf", f"scale={PIP_W}:{PIP_H}", "-r", str(FPS),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    size = PIP_W * PIP_H * 3
    last = None
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            last = np.frombuffer(buf, np.uint8).reshape(PIP_H, PIP_W, 3)
            yield last
        while True:                                 # pad if the decoder came up a frame short
            yield last
    finally:
        p.kill()


def render_part(args):
    import imageio_ffmpeg
    part, t_from, t_to, tl = args
    path = WORK / f"part{part:02d}.mp4"
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
                           str(path)], stdin=subprocess.PIPE)
    n = int(round((t_to - t_from) * FPS))
    pips = pip_reader(t_from, t_to - t_from) if t_to > 0 else None
    first_pip = next(pip_reader(0, 0.1)) if t_from < 0 else None
    for f in range(n):
        t = t_from + f / FPS
        if t < 0:
            pip = first_pip
        else:
            pip = next(pips) if pips else None
        idx = max(i for i, s in enumerate(tl) if s[1] <= max(t, 0)) if t >= 0 else 0
        idx = min(idx, len(tl) - 1)
        ff.stdin.write(draw_frame(tl, idx, min(t, tl[-1][2] - 1e-3), pip).tobytes())
    ff.stdin.close()
    ff.wait()
    return part, path


def main():
    import imageio_ffmpeg
    if not EXPLAINER.exists():
        sys.exit("Render the explainer first: make_video.py")
    WORK.mkdir(parents=True, exist_ok=True)
    data = mv.prepare()
    tl = timeline(mv.voice(data))
    end = tl[-1][2]
    # parts: countdown, then one per scene, then the tail (all on the explainer clock)
    bounds = [(-LEAD_IN, 0.0)] + [(s[1], s[2]) for s in tl] + [(end, end + TAIL)]
    jobs = [(i, a, b, tl) for i, (a, b) in enumerate(bounds)]
    with Pool(8) as pool:
        for part, _ in pool.imap_unordered(render_part, jobs):
            print(f"  part {part} done", flush=True)
    listing = WORK / "parts.txt"
    listing.write_text("".join(f"file '{WORK / f'part{i:02d}.mp4'}'\n" for i in range(len(jobs))))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(OUT)], check=True)
    print(f"{OUT}  ({LEAD_IN:.0f} s countdown + {fmt(end)} + {TAIL:.0f} s)")


if __name__ == "__main__":
    main()
