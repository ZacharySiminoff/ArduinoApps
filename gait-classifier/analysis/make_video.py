"""Render a narrated explainer video of the whole system: sensor -> data ->
kNN gait classifier -> PyTorch step-counting network -> training with
back-propagation -> live counting and testing.

    python3 gait-classifier/analysis/make_video.py

Needs matplotlib, torch and imageio-ffmpeg (pip install imageio-ffmpeg); the
narration uses the macOS `say` command. Everything plotted comes from the
real recordings in analysis/data (fetch them with plot_knn.py --fetch) and
from a real training run made here with the app's own code, cached in
analysis/data/video_cache.pkl. Delete the cache to train again.
"""
import pickle
import subprocess
import sys
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CACHE = DATA / "video_cache.pkl"
OUT = HERE.parent.parent / "media" / "gait-classifier-how-it-works.mp4"
WORK = OUT.parent / ".video_work"          # narration clips and per-scene videos (outside the app folder)
sys.path.insert(0, str(HERE.parent / "python"))

SNAPSHOTS = [0, 10, 25, 50, 100, 200, 400, 800]   # iterations whose predictions are shown


# ---------- a real, instrumented training run ----------

def load_csv(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def prepare() -> dict:
    """Train the step network exactly like the app does, recording the loss,
    per-layer gradient sizes and predictions along the way."""
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    import torch
    import torch.nn as nn
    import step_model as sm
    from gait_model import LABELS, TRAIN_STEP, make_windows

    d = load_csv(sorted((DATA / "steps").glob("*.csv"))[0])
    data, taps = d[:, :6], np.repeat(np.arange(len(d)), d[:, 6].astype(int))
    negatives = [load_csv(p) for label in ("still", "bike") for p in sorted((DATA / label).glob("*.csv"))]
    (tr_d, tr_t), (va_d, va_t) = sm._split(data, taps)
    neg_tr, neg_va = zip(*[sm._split(n) for n in negatives])

    everything = np.concatenate([tr_d, *neg_tr])
    mean, std = everything.mean(axis=0), everything.std(axis=0) + 1e-6
    walk = ((tr_d - mean) / std, sm.tap_density(len(tr_d), tr_t))
    negs = [((n - mean) / std, np.zeros(len(n))) for n in neg_tr]
    neg_w = np.array([len(n) for n, _ in negs], dtype=float)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    def batch():
        xs, ys = [], []
        for _ in range(sm.BATCH):
            src, y = negs[rng.choice(len(negs), p=neg_w / neg_w.sum())] if rng.random() < sm.NEGATIVE_SHARE else walk
            s = rng.integers(0, len(src) - sm.CROP + 1)
            xs.append(src[s:s + sm.CROP].T * rng.uniform(0.9, 1.1))
            ys.append(y[s:s + sm.CROP])
        return torch.tensor(np.array(xs), dtype=torch.float32), torch.tensor(np.array(ys), dtype=torch.float32)

    net = sm.StepNet()
    convs = [m for m in net.net if isinstance(m, nn.Conv1d)]
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, sm.ITERATIONS)

    show_start = 500                                   # 10 s of held-out walking to watch
    show = va_d[show_start:show_start + 500]
    show_taps = va_t[(va_t >= show_start) & (va_t < show_start + 500)] - show_start
    crop_start = 3000                                  # one training crop for the loss scene
    crop = walk[0][crop_start:crop_start + sm.CROP]
    crop_target = walk[1][crop_start:crop_start + sm.CROP]

    def raw(x):
        with torch.no_grad():
            return net(torch.tensor(x.T[None], dtype=torch.float32))[0].numpy()

    snaps, crop_preds, losses, grads = {}, {}, [], []
    for it in range(0, sm.ITERATIONS + 1):
        if it in SNAPSHOTS:
            snaps[it] = sm.StepCounter(net, mean, std, {}).density(show) / sm.STEPS_PER_TAP
            crop_preds[it] = raw(crop)
            net.train()
        if it == sm.ITERATIONS:
            break
        x, y = batch()
        pred = net(x)[:, sm.EDGE:-sm.EDGE]
        y = y[:, sm.EDGE:-sm.EDGE]
        pb = pred.reshape(sm.BATCH, -1, sm.BIN).sum(dim=2)
        yb = y.reshape(sm.BATCH, -1, sm.BIN).sum(dim=2)
        loss = ((pb - yb) ** 2).mean() + 0.1 * ((pred.sum(1) - y.sum(1)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        grads.append([c.weight.grad.norm().item() for c in convs])
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())

    counter = sm.StepCounter(net, mean, std, {})
    report = sm.evaluate(counter, [(tr_d, tr_t)], list(neg_tr), [(va_d, va_t)], list(neg_va))
    test = sm.score_step_test(counter, va_d, va_t, report["baseline"])
    # 13 s of walking followed by 4 s standing still, for the live-counting scene
    live = np.concatenate([data[9000:9650], negatives[0][:200]])

    # first convolution layer, for the "how a convolution works" scene
    x_show = ((show[:sm.CROP] - mean) / std).T
    w1, b1 = convs[0].weight.detach().numpy(), convs[0].bias.detach().numpy()
    with torch.no_grad():
        conv_out = convs[0](torch.tensor(x_show[None], dtype=torch.float32))[0].numpy()
    best = int(np.argmax(conv_out.std(axis=1)))

    # two of Model 2's features for the kNN scene
    gait = {}
    for label in LABELS:
        w = np.concatenate([make_windows(load_csv(p), TRAIN_STEP) for p in sorted((DATA / label).glob("*.csv"))])
        gait[label] = np.c_[np.abs(w[:, :, 1]).max(axis=1), np.linalg.norm(w[:, :, 3:], axis=2).std(axis=1)]

    out = {
        "signal": data[6000:6000 + 900], "signal_taps": taps[(taps >= 6000) & (taps < 6900)] - 6000,
        "show": show, "show_taps": show_taps, "snaps": snaps, "losses": np.array(losses),
        "grads": np.array(grads), "crop": crop, "crop_target": crop_target, "crop_preds": crop_preds,
        "x_conv": x_show, "kernel": w1[best], "kernel_bias": float(b1[best]), "conv_out": conv_out[best],
        "params": sum(p.numel() for p in net.parameters()),
        "report": report, "test": test, "gait": gait,
        "live": live, "live_density": counter.density(live), "live_moving": sm.moving(live),
        "train_taps": len(tr_t), "minutes": len(data) / 50 / 60,
    }
    CACHE.write_bytes(pickle.dumps(out))
    return out




# ---------- look ----------

W, H, FPS = 1920, 1080, 30
LEAD, GAP, TAIL = 0.7, 0.3, 1.2          # seconds of quiet before, between and after sentences
VOICE, RATE = "Samantha", 180

# Dark-surface steps of the validated categorical palette (dataviz skill, dark mode)
BG, PANEL = "#1a1a19", "#242422"
TEXT, TEXT2, MUTED, GRID = "#f0efec", "#c3c2b7", "#8a8981", "#3a3935"
BLUE, ORANGE, AQUA, YELLOW = "#3987e5", "#d95926", "#199e70", "#c98500"
MAGENTA, GREEN, VIOLET, RED = "#d55181", "#008300", "#9085e9", "#e66767"
XYZ = [BLUE, ORANGE, AQUA]
ACTIVITY = {"still": VIOLET, "walk": GREEN, "run": MAGENTA, "bike": YELLOW}
MARKER = {"still": "o", "walk": "s", "run": "^", "bike": "D"}
PRED, TARGET, GRAD = BLUE, YELLOW, RED     # network output, tapped target, gradients


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "axes.labelsize": 16, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    })
    return plt


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def ramp(t, start, dur=0.6):
    """0 before start, eases to 1 over dur seconds."""
    return ease((t - start) / dur) if dur > 0 else float(t >= start)


def tint(color, amount):
    """Mix a color toward the background (amount 0 = background, 1 = color)."""
    c = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)])
    b = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)])
    m = (b + (c - b) * amount).round().astype(int)
    return "#%02x%02x%02x" % tuple(m)


# ---------- drawing helpers (figure coordinates, 0..1) ----------

class Canvas:
    def __init__(self, fig):
        self.fig = fig

    def text(self, x, y, s, size=20, color=TEXT, weight="normal", ha="left", va="baseline", alpha=1.0, **kw):
        if alpha > 0:
            self.fig.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, alpha=alpha, **kw)

    def box(self, x, y, w, h, label="", color=BLUE, alpha=1.0, size=17, fill=0.18, lw=2, sub=None, dashed=False):
        if alpha <= 0:
            return
        from matplotlib.patches import FancyBboxPatch
        self.fig.add_artist(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.01", mutation_aspect=W / H,
            transform=self.fig.transFigure, fc=tint(color, fill) if fill else "none", ec=color,
            lw=lw, alpha=alpha, ls="--" if dashed else "-"))
        if label:
            dy = 0.018 if sub else 0
            self.text(x + w / 2, y + h / 2 + dy, label, size=size, ha="center", va="center", weight="bold", alpha=alpha)
        if sub:
            self.text(x + w / 2, y + h / 2 - 0.028, sub, size=size - 4, color=TEXT2, ha="center", va="center", alpha=alpha)

    def arrow(self, x0, y0, x1, y1, color=TEXT2, alpha=1.0, lw=2, scale=18):
        if alpha <= 0:
            return
        from matplotlib.patches import FancyArrowPatch
        self.fig.add_artist(FancyArrowPatch((x0, y0), (x1, y1), transform=self.fig.transFigure,
                                            arrowstyle="-|>", mutation_scale=scale, color=color, lw=lw, alpha=alpha))

    def dot(self, x, y, r=0.006, color=BLUE, alpha=1.0):
        if alpha <= 0:
            return
        from matplotlib.patches import Ellipse
        self.fig.add_artist(Ellipse((x, y), 2 * r, 2 * r * W / H, transform=self.fig.transFigure,
                                    color=color, alpha=alpha, lw=0))

    def axes(self, rect, alpha=1.0):
        ax = self.fig.add_axes(rect)
        for sp in ax.spines.values():
            sp.set_alpha(alpha)
        ax.patch.set_alpha(0)
        return ax


def fade_axes(ax, alpha):
    """Fade an axes in: ticks, labels and spines follow alpha (lines set their own)."""
    for item in [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(), ax.title]:
        item.set_alpha(alpha)
    for sp in ax.spines.values():
        sp.set_alpha(alpha)
    ax.tick_params(colors=tint(TEXT2, alpha))
    ax.grid(alpha=alpha)


# ---------- scenes ----------
# Each scene: (part label, title, sentences, draw function). Sentences are both
# the narration and the on-screen captions; SPOKEN fixes pronunciation.

SPOKEN = {"MPU-6050": "M P U sixty fifty", "STM32": "S T M 32", "PyTorch": "Pie Torch", "ReLU": "rel-you",
          "kNN": "K N N", "loss.backward()": "loss dot backward", "zero_grad": "zero grad",
          "step_model.py": "step model dot pie", "Wi-Fi": "Wi-Fi", "7,089": "seven thousand and eighty-nine",
          "UNO Q": "Uno Q", "0.64": "zero point six four", "2.56": "two point five six", "4.16": "four point one six"}


def spoken(s):
    for k, v in SPOKEN.items():
        s = s.replace(k, v)
    return s


def draw_title(c, t, T, cues, R):
    sig = np.linalg.norm(R["signal"][:, 3:], axis=1)
    ax = c.axes([0, 0.18, 1, 0.64])
    ax.axis("off")
    start = int(t * 40) % 300
    seg = sig[start:start + 500]
    ax.plot(seg, color=BLUE, lw=2, alpha=0.18)
    ax.set_xlim(0, 500)
    ax.set_ylim(-50, sig.max() * 1.1)
    a = ramp(t, 0.2, 1.0)
    c.text(0.5, 0.56, "How the gait wearable counts steps", size=52, weight="bold", ha="center", alpha=a)
    c.text(0.5, 0.47, "Arduino UNO Q  ·  MPU-6050  ·  kNN  ·  PyTorch  ·  back-propagation",
           size=24, color=TEXT2, ha="center", alpha=ramp(t, 0.8, 1.0))


def draw_hardware(c, t, T, cues, R):
    y = 0.44
    a = [ramp(t, cues[0])] + [ramp(t, cues[1] + i * 0.6) for i in range(3)] + \
        [ramp(t, cues[2] + i * 0.5) for i in range(3)]
    c.box(0.025, y, 0.13, 0.17, "MPU-6050", ORANGE, a[0], sub="left ankle\naccel + gyro")
    c.box(0.18, 0.34, 0.47, 0.37, "", MUTED, a[1], fill=0, lw=1.5, dashed=True)
    c.text(0.19, 0.685, "Arduino UNO Q", size=16, color=TEXT2, alpha=a[1])
    c.box(0.20, y, 0.13, 0.17, "STM32", BLUE, a[1], sub="microcontroller\nreads 50×/s")
    c.box(0.36, y + 0.035, 0.09, 0.10, "Bridge", MUTED, a[2])
    c.box(0.48, y, 0.15, 0.17, "Python", AQUA, a[3], sub="Linux side\n(container)")
    c.box(0.68, 0.58, 0.14, 0.14, "kNN", GREEN, a[4], sub="still / walk /\nrun / bike")
    c.box(0.68, 0.30, 0.14, 0.14, "PyTorch net", VIOLET, a[5], sub="counts steps")
    c.box(0.85, y, 0.125, 0.17, "Web page", YELLOW, a[6], sub="your phone\nWi-Fi / hotspot")
    links = [((0.155, y + 0.085), (0.20, y + 0.085), a[1], "I²C"), ((0.33, y + 0.085), (0.36, y + 0.085), a[2], ""),
             ((0.45, y + 0.085), (0.48, y + 0.085), a[3], ""), ((0.63, y + 0.11), (0.68, 0.65), a[4], ""),
             ((0.63, y + 0.06), (0.68, 0.37), a[5], ""), ((0.82, 0.65), (0.85, y + 0.12), a[6], ""),
             ((0.82, 0.37), (0.85, y + 0.05), a[6], "")]
    for (p0, p1, al, lab) in links:
        c.arrow(*p0, *p1, alpha=al)
        if lab:
            c.text((p0[0] + p1[0]) / 2, p0[1] + 0.015, lab, size=13, color=TEXT2, ha="center", alpha=al)
        for k in range(3):   # samples flowing along each link
            f = (t * 0.9 + k / 3) % 1
            c.dot(p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f, 0.004, XYZ[k], al * 0.9)
    c.text(0.5, 0.235, "6 numbers per sample: acceleration x, y, z (g) and rotation x, y, z (°/s)",
           size=19, color=TEXT2, ha="center", alpha=a[0])


def draw_signal(c, t, T, cues, R):
    sig, taps = R["signal"], R["signal_taps"]
    span = 200
    start = int(min(max(t - 0.5, 0) / (T - 1.0), 1) * (len(sig) - span))
    xs = np.arange(start, start + span) / 50
    acc_lim = np.ceil(np.abs(sig[:, :3]).max())
    for k, (rect, sl, label, lim) in enumerate([([0.08, 0.53, 0.86, 0.27], slice(0, 3), "acceleration (g)", acc_lim),
                                                 ([0.08, 0.20, 0.86, 0.27], slice(3, 6), "rotation (°/s)", 600)]):
        ax = c.axes(rect)
        for j, col in enumerate(XYZ):
            ax.plot(xs, sig[start:start + span, sl][:, j], color=col, lw=2)
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(-lim, lim)
        ax.set_ylabel(label)
        if k == 1:
            ax.set_xlabel("time (s)")
            a = ramp(t, cues[1] + 1.0)
            vis = taps[(taps >= start) & (taps < start + span)]
            ax.plot(vis / 50, np.full(len(vis), -lim * 0.85), "v", color=TARGET, ms=14, alpha=a)
            if len(vis) and a > 0:
                ax.text(vis[0] / 50 + 0.08, -lim * 0.86, "left foot lands", color=TEXT2, fontsize=15, va="center", alpha=a)
        else:
            ax.set_xticklabels([])
            for j, (col, name) in enumerate(zip(XYZ, "xyz")):
                ax.plot([0.86 + j * 0.045, 0.885 + j * 0.045], [1.06, 1.06], color=col, lw=3, transform=ax.transAxes, clip_on=False)
                ax.text(0.89 + j * 0.045, 1.06, name, color=TEXT2, fontsize=15, va="center", transform=ax.transAxes)


def draw_knn(c, t, T, cues, R):
    gait = R["gait"]
    labels = list(gait)
    pts = np.concatenate([gait[l] for l in labels])
    lab = np.concatenate([[l] * len(gait[l]) for l in labels])
    z = (pts - pts.mean(0)) / pts.std(0)

    def walk_votes(i):
        d = np.linalg.norm(z - z[i], axis=1)
        d[i] = np.inf
        return int(np.sum(lab[np.argsort(d)[:5]] == "walk"))
    walks = np.flatnonzero(lab == "walk")
    mixed = [i for i in walks if walk_votes(i) in (3, 4)]
    query_i = int(mixed[0] if mixed else walks[12])   # a walk window near the bike cluster
    keep = np.arange(len(pts)) != query_i
    dist = np.linalg.norm(z[keep] - z[query_i], axis=1)
    near = np.argsort(dist)[:5]
    others, other_lab = pts[keep], lab[keep]

    ax = c.axes([0.08, 0.20, 0.52, 0.60])
    a = ramp(t, cues[1])
    for l in labels:
        m = lab == l
        ax.scatter(pts[m, 0], pts[m, 1], s=70, marker=MARKER[l], color=ACTIVITY[l], edgecolor=BG, lw=1.2, alpha=a)
    ax.set_xlabel("peak acceleration on the y axis in the window (g)")
    ax.set_ylabel("how much rotation speed varies (°/s)")
    fade_axes(ax, a)
    for i, l in enumerate(labels):
        ax.scatter([0.04], [0.94 - i * 0.065], s=70, marker=MARKER[l], color=ACTIVITY[l], transform=ax.transAxes, alpha=a)
        ax.text(0.07, 0.94 - i * 0.065, l, color=TEXT2, fontsize=15, va="center", transform=ax.transAxes, alpha=a)
    q = pts[query_i]
    aq, an = ramp(t, cues[2]), ramp(t, cues[2] + 1.5, 1.5)
    for j, n in enumerate(near):
        f = ramp(t, cues[2] + 1.5 + j * 0.3, 0.4)
        ax.plot([q[0], q[0] + (others[n, 0] - q[0]) * f], [q[1], q[1] + (others[n, 1] - q[1]) * f], color=TEXT, lw=1.5, alpha=an)
    ax.scatter([q[0]], [q[1]], s=420, marker="*", color=TEXT, edgecolor=BG, lw=1.5, zorder=5, alpha=aq)
    if aq:
        ax.annotate("new window", q, xytext=(25, 25), textcoords="offset points", color=TEXT, fontsize=15, alpha=aq)

    votes = {l: int(np.sum(other_lab[near[:sum(ramp(t, cues[2] + 1.5 + j * 0.3, 0.4) >= 1 for j in range(5))]] == l))
             for l in labels}
    av = ramp(t, cues[2] + 1.0)
    c.text(0.67, 0.74, "votes from the 5 nearest", size=20, weight="bold", alpha=av)
    for i, l in enumerate(labels):
        yy = 0.64 - i * 0.075
        c.text(0.67, yy, l, size=18, color=TEXT2, va="center", alpha=av)
        c.box(0.74, yy - 0.02, 0.003 + 0.04 * votes[l], 0.04, "", ACTIVITY[l], av if votes[l] else 0, fill=1, lw=0)
        c.text(0.75 + 0.04 * votes[l], yy, str(votes[l]), size=18, va="center", alpha=av)
    winner = max(votes, key=votes.get)
    c.text(0.67, 0.30, f"→ {winner}", size=40, weight="bold", alpha=ramp(t, cues[3] - 0.3))
    c.text(0.67, 0.25, "Model 2 uses all 34 features; 2 are shown here", size=15, color=TEXT2, alpha=a)


def draw_labels(c, t, T, cues, R):
    import step_model as sm
    sig, taps = R["signal"], R["signal_taps"]
    s0, n = 80, 300
    seg = np.linalg.norm(sig[s0:s0 + n, 3:], axis=1)
    tp = taps[(taps >= s0) & (taps < s0 + n)] - s0
    xs = np.arange(n) / 50
    play = (n - 1) * ramp(t, cues[0] + 0.5, cues[1] - cues[0] - 0.5) if t < cues[1] else n
    ax = c.axes([0.08, 0.63, 0.70, 0.18])
    ax.plot(xs[:int(play) + 1], seg[:int(play) + 1], color=TEXT2, lw=2)
    ax.set_xlim(0, xs[-1])
    ax.set_ylim(0, seg.max() * 1.15)
    ax.set_ylabel("rotation\nspeed (°/s)")
    ax.set_xticklabels([])
    done = tp[tp <= play]
    ax.vlines(done / 50, 0, seg.max() * 1.15, color=TARGET, lw=3)
    # the phone: flashes on each tap
    flash = any(0 <= play - p < 6 for p in tp) and t < cues[1] + 0.2
    c.box(0.84, 0.58, 0.09, 0.24, "TAP" if flash else "", GREEN if flash else MUTED, 1, size=26, fill=0.9 if flash else 0.15)
    c.text(0.885, 0.55, "your phone", size=15, color=TEXT2, ha="center")

    a2 = ramp(t, cues[1])
    ax2 = c.axes([0.08, 0.42, 0.70, 0.18])
    dens = sm.tap_density(n, tp)
    grow = ramp(t, cues[1], 1.5)
    for p in tp:
        g = sm.tap_density(n, [p]) * grow
        ax2.fill_between(xs, g, color=TARGET, alpha=0.85 * a2, lw=0)
    ax2.plot(xs, dens * ramp(t, cues[2]), color=TARGET, lw=2)
    ax2.set_xlim(0, xs[-1])
    ax2.set_ylim(0, 0.13)
    ax2.set_ylabel("target:\nstrike density")
    ax2.set_xticklabels([])
    fade_axes(ax2, a2)
    if len(tp) and a2:
        ax2.annotate("area = 1", (tp[0] / 50, 0.06), xytext=(tp[0] / 50 + 0.35, 0.105), color=TEXT, fontsize=15,
                     arrowprops=dict(arrowstyle="-", color=TEXT2), alpha=a2)

    a3 = ramp(t, cues[3])
    ax3 = c.axes([0.08, 0.235, 0.70, 0.14])
    total = np.cumsum(dens)
    ax3.plot(xs, total, color=TARGET, lw=2.5, alpha=a3)
    ax3.set_xlim(0, xs[-1])
    ax3.set_ylim(0, len(tp) + 0.5)
    ax3.set_ylabel("running\ntotal")
    ax3.set_xlabel("time (s)")
    fade_axes(ax3, a3)
    c.text(0.81, 0.32, f"{len(tp)} strides", size=26, weight="bold", alpha=a3)
    c.text(0.81, 0.26, f"× 2 = {2 * len(tp)} steps", size=26, weight="bold", color=TEXT, alpha=ramp(t, cues[3] + 1.5))


LAYERS = [  # name, channels, length, color
    ("input", 6, 208, MUTED), ("conv 5\n+ ReLU", 16, 208, BLUE), ("pool ÷2", 16, 104, AQUA),
    ("conv 5\n+ ReLU", 16, 104, BLUE), ("pool ÷2", 16, 52, AQUA), ("conv 9\n+ ReLU", 16, 52, BLUE),
    ("conv 9\n+ ReLU", 16, 52, BLUE), ("up ×4", 16, 208, ORANGE), ("conv 5\n+ ReLU", 8, 208, BLUE),
    ("conv 1\n+ softplus", 1, 208, YELLOW)]


def layer_geometry():
    widths = [0.008 + 0.0022 * ch for _, ch, _, _ in LAYERS]
    gap = (0.88 - sum(widths)) / (len(LAYERS) - 1)
    x, out = 0.06, []
    for w, (_, ch, n, _) in zip(widths, LAYERS):
        h = 0.40 * n / 208
        out.append((x, 0.55 - h / 2, w, h))
        x += w + gap
    return out


def draw_architecture(c, t, T, cues, R):
    geo = layer_geometry()
    c.text(0.96, 0.86, f"{R['params']:,} weights", size=26, weight="bold", ha="right", alpha=ramp(t, cues[0]))
    for i, ((name, ch, n, col), (x, y, w, h)) in enumerate(zip(LAYERS, geo)):
        a = ramp(t, cues[0] + 0.3 + i * (cues[1] - cues[0] + 1.5) / len(LAYERS))
        hi = (col == AQUA and cues[2] <= t < cues[3]) or (i >= 7 and t >= cues[3])
        c.box(x, y, w, h, "", col, a, fill=0.9 if hi else 0.45, lw=2)
        c.text(x + w / 2, 0.78, name, size=14, ha="center", va="bottom", color=TEXT, alpha=a)
        c.text(x + w / 2, y - 0.02, f"{ch}×{n}", size=13, ha="center", va="top", color=TEXT2, alpha=a)
        if i:
            px = geo[i - 1][0] + geo[i - 1][2]
            c.arrow(px + 0.004, 0.55, x - 0.004, 0.55, color=MUTED, alpha=a, lw=1.5, scale=12)
    a2 = ramp(t, cues[2])
    c.text(0.5, 0.20, "time ÷ 4 → each middle-layer filter spans over a second of motion", size=19,
           color=TEXT2, ha="center", alpha=a2 * (1 - ramp(t, cues[3])))
    a3 = ramp(t, cues[3])
    c.text(0.5, 0.20, "back to 50 samples/s → one number per sample: how much footstrike is here",
           size=19, color=TEXT2, ha="center", alpha=a3)
    a1 = ramp(t, cues[1])
    c.text(0.06, 0.255, "block labels: channels × samples (4.16 s at 50 Hz)", size=15, color=TEXT2, alpha=a1)


def draw_convolution(c, t, T, cues, R):
    x, k, out = R["x_conv"][:, :104], R["kernel"], R["conv_out"][:104]
    n = x.shape[1]
    pos = int((n - 1) * ramp(t, cues[0] + 0.5, cues[2] - cues[0] - 0.8))
    ax = c.axes([0.08, 0.50, 0.66, 0.32])
    names = ["ax", "ay", "az", "gx", "gy", "gz"]
    for j in range(6):
        ax.plot(x[j] * 0.35 - j * 1.6, color=XYZ[j % 3], lw=1.6, alpha=0.9 if j < 3 else 0.6)
        ax.text(-2, -j * 1.6, names[j], color=TEXT2, fontsize=14, ha="right", va="center")
    ax.axvspan(pos - 2.5, pos + 2.5, color=TEXT, alpha=0.18, lw=0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-9.2, 1.3)
    ax.axis("off")
    c.text(0.08, 0.84, "input: 6 channels (normalised)", size=16, color=TEXT2)

    # kernel heatmap: blue negative, gray zero, orange positive
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#4a4945", ORANGE])
    axk = c.axes([0.80, 0.52, 0.15, 0.28])
    lim = np.abs(k).max()
    axk.imshow(k, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(k):
        axk.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=11, color=TEXT)
    axk.set_xticks([])
    axk.set_yticks(range(6), names)
    axk.grid(False)
    c.text(0.80, 0.84, "filter: 6 × 5 learned weights", size=16, color=TEXT2)

    relu = ramp(t, cues[2])
    ax2 = c.axes([0.08, 0.22, 0.66, 0.22])
    shown = out[:pos + 1]
    ax2.plot(np.arange(len(shown)), shown, color=PRED, lw=2, alpha=1 - 0.7 * relu)
    if relu:
        r = np.maximum(shown, 0) * relu + shown * (1 - relu)
        ax2.plot(np.arange(len(shown)), r, color=PRED, lw=2.5)
        ax2.fill_between(np.arange(len(shown)), np.maximum(r, 0), color=PRED, alpha=0.25 * relu, lw=0)
        ax2.text(n * 0.99, out.max() * 0.95, "ReLU: negatives → 0", color=TEXT, fontsize=16, ha="right", alpha=relu)
    ax2.axhline(0, color=MUTED, lw=1)
    ax2.plot([pos], [out[pos]], "o", color=TEXT, ms=8, alpha=1 - relu)
    ax2.set_xlim(-0.5, n - 0.5)
    ax2.set_ylim(out.min() * 1.15, out.max() * 1.15)
    ax2.set_ylabel("output")
    ax2.set_xlabel("sample")
    c.text(0.08, 0.46, "multiply each weight by the input under it, add them up → one output value", size=16, color=TEXT2,
           alpha=1 - relu)
    from matplotlib.patches import ConnectionPatch
    if relu < 1:
        c.fig.add_artist(ConnectionPatch((pos, -8.6), (pos, out[pos]), "data", "data", axesA=ax, axesB=ax2,
                                         color=TEXT, lw=1.2, alpha=0.6 * (1 - relu), ls="--"))
    c.text(0.80, 0.40, "a real filter from\nthe trained network\n(1 of 16 in layer 1)", size=17, color=TEXT,
           alpha=ramp(t, cues[3]), va="top")


def draw_loss(c, t, T, cues, R):
    import step_model as sm
    tgt, pred = R["crop_target"], R["crop_preds"][50]
    n = len(tgt)
    xs = np.arange(n) / 50
    c.text(0.08, 0.84, "batch: 32 random 4.16 s crops  ·  30% are still or biking (target = 0)", size=17,
           color=TEXT2, alpha=ramp(t, cues[0]))
    ax = c.axes([0.08, 0.52, 0.86, 0.27])
    a = ramp(t, cues[0] + 0.5)
    ax.fill_between(xs, tgt, color=TARGET, alpha=0.75 * a, lw=0)
    ax.plot(xs, pred, color=PRED, lw=2.5, alpha=ramp(t, cues[0] + 1.5))
    edges = [sm.EDGE + i * sm.BIN for i in range((n - 2 * sm.EDGE) // sm.BIN + 1)]
    ab = ramp(t, cues[1])
    for e in edges:
        ax.axvline(e / 50, color=TEXT2, lw=1.2, ls="--", alpha=ab)
    ax.axvspan(0, sm.EDGE / 50, color=MUTED, alpha=0.25 * ab, lw=0)
    ax.axvspan((n - sm.EDGE) / 50, n / 50, color=MUTED, alpha=0.25 * ab, lw=0)
    ax.set_xlim(0, xs[-1])
    ax.set_ylim(0, max(tgt.max(), pred.max()) * 1.2)
    ax.set_xlabel("time in crop (s)")
    ax.set_ylabel("strike density")
    fade_axes(ax, a)
    ax.text(0.01, 0.92, "■ target (taps)", color=TEXT2, fontsize=15, transform=ax.transAxes, alpha=a)
    ax.text(0.01, 0.92, "■", color=TARGET, fontsize=15, transform=ax.transAxes, alpha=a)
    ax.text(0.17, 0.92, "— network (iteration 50)", color=TEXT2, fontsize=15, transform=ax.transAxes, alpha=a)
    ax.text(0.17, 0.92, "—", color=PRED, fontsize=15, transform=ax.transAxes, alpha=a)

    pb = [pred[e:e + sm.BIN].sum() for e in edges[:-1]]
    yb = [tgt[e:e + sm.BIN].sum() for e in edges[:-1]]
    ax2 = c.axes([0.08, 0.18, 0.40, 0.25])
    i = np.arange(len(pb))
    ax2.bar(i - 0.2, yb, 0.38, color=TARGET, alpha=ab)
    ax2.bar(i + 0.2, pb, 0.38, color=PRED, alpha=ab)
    ax2.set_xticks(i, [f"bin {k + 1}" for k in i])
    ax2.set_ylabel("strikes per bin")
    ax2.set_ylim(0, max(max(pb), max(yb)) * 1.25)
    fade_axes(ax2, ab)
    al = ramp(t, cues[2])
    bin_term = float(np.mean((np.array(pb) - np.array(yb)) ** 2))
    tot = float(pred[sm.EDGE:-sm.EDGE].sum() - tgt[sm.EDGE:-sm.EDGE].sum())
    c.text(0.53, 0.38, r"$\mathrm{loss} = \mathrm{mean}_{\,bins}\,(\mathrm{predicted} - \mathrm{tapped})^2$", size=24, alpha=al)
    c.text(0.53, 0.31, r"$\qquad +\ 0.1\times(\mathrm{crop\ total\ predicted} - \mathrm{tapped})^2$", size=24, alpha=al)
    c.text(0.53, 0.23, f"this crop: {bin_term:.3f} + 0.1 × {tot:+.2f}² = {bin_term + 0.1 * tot ** 2:.3f}",
           size=19, color=TEXT2, alpha=ramp(t, cues[2] + 2))


CHAIN = ["x", "conv", "pool", "conv", "pool", "conv", "conv", "up", "conv", "conv", "soft-\nplus", "loss"]


def draw_backprop(c, t, T, cues, R):
    n = len(CHAIN)
    xs = np.linspace(0.06, 0.94, n)
    y = 0.58
    fwd = ramp(t, cues[1], cues[2] - cues[1] - 0.3) if t >= cues[1] else 0
    bwd = ramp(t, cues[2], cues[3] - cues[2]) if t >= cues[2] else 0
    conv_idx = [i for i, s in enumerate(CHAIN) if s == "conv"]
    g = R["grads"][0]
    g = g / g.max()
    for i, name in enumerate(CHAIN):
        lit_f = fwd * (n - 1) >= i
        lit_b = bwd > 0 and (1 - bwd) * (n - 1) <= i
        col = GRAD if lit_b else (PRED if lit_f else MUTED)
        c.box(xs[i] - 0.03, y - 0.05, 0.06, 0.10, "", col, 1, fill=0.5 if (lit_f or lit_b) else 0.15)
        c.text(xs[i], y, name, size=14, ha="center", va="center", weight="bold")
        if i:
            c.arrow(xs[i - 1] + 0.031, y + 0.02, xs[i] - 0.031, y + 0.02, color=PRED if lit_f else MUTED, lw=1.5, scale=12)
            if bwd and (1 - bwd) * (n - 1) <= i - 1:
                c.arrow(xs[i] - 0.031, y - 0.025, xs[i - 1] + 0.031, y - 0.025, color=GRAD, lw=1.5, scale=12)
        if name == "conv":
            k = conv_idx.index(i)
            c.box(xs[i] - 0.018, 0.74, 0.036, 0.05, f"w{k + 1}", VIOLET, 1, size=13, fill=0.35)
            c.arrow(xs[i], 0.74, xs[i], y + 0.05, color=MUTED, lw=1.2, scale=10)
            if lit_b:   # gradient arrives at this layer's weights
                hb = 0.07 * g[k] * ramp(t, cues[2] + (1 - i / (n - 1)) * (cues[3] - cues[2]), 0.5)
                from matplotlib.patches import Rectangle
                c.fig.add_artist(Rectangle((xs[i] - 0.012, 0.795), 0.024, max(hb, 0.002),
                                           transform=c.fig.transFigure, color=GRAD, lw=0))
    if fwd:
        px = xs[0] + (xs[-1] - xs[0]) * fwd
        c.dot(px, y + 0.02, 0.008, PRED, 1 - ramp(t, cues[2] - 0.3, 0.3))
    if t >= cues[1] + 2:
        c.text(xs[-1], y - 0.09, f"L = {R['losses'][0]:.2f}", size=16, ha="center", alpha=ramp(t, cues[1] + 2))
    if bwd:
        px = xs[-1] - (xs[-1] - xs[0]) * bwd
        c.dot(px, y - 0.025, 0.008, GRAD, 1 - ramp(t, cues[3] + 0.5, 0.3))
    c.text(0.06, 0.44, "forward → compute the prediction", size=17, color=PRED, alpha=ramp(t, cues[1]))
    c.text(0.36, 0.44, "← backward: send the blame back", size=17, color=GRAD, alpha=ramp(t, cues[2]))
    c.text(0.94, 0.44, "red bars above the weights = gradient size\nper layer (real, first iteration)", size=14,
           color=TEXT2, ha="right", va="top", alpha=ramp(t, cues[3]))
    ach = ramp(t, cues[2] + 1)
    c.text(0.5, 0.31, r"$\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial \hat{y}}\cdot"
                      r"\frac{\partial \hat{y}}{\partial h_9}\cdot\frac{\partial h_9}{\partial h_8}\cdots"
                      r"\frac{\partial h_2}{\partial h_1}\cdot\frac{\partial h_1}{\partial w_1}$",
           size=30, ha="center", va="center", alpha=ach)
    c.text(0.5, 0.215, "chain rule: multiply the local slopes from the loss back to the weight", size=17, color=TEXT2,
           ha="center", alpha=ach)


CODE = [
    ("for it in range(800):", ""),
    ("    x, y = batch()", "32 random crops"),
    ("    pred = net(x)", "forward pass"),
    ("    loss = bin_loss(pred, y)", "how wrong?"),
    ("    opt.zero_grad()", "clear old gradients"),
    ("    loss.backward()", "back-propagation"),
    ("    clip_grad_norm_(net.parameters(), 1.0)", "cap the size"),
    ("    opt.step()", "Adam: move weights downhill"),
]


def draw_step(c, t, T, cues, R):
    hl = [1, 2, 3] if t < cues[1] else ([4] if t < cues[1] + 1.8 else [5]) if t < cues[2] else [6] if t < cues[3] else [7]
    c.box(0.05, 0.22, 0.50, 0.58, "", MUTED, 1, fill=0.12, lw=1)
    for i, (line, note) in enumerate(CODE):
        yy = 0.74 - i * 0.065
        on = i in hl
        if on:
            c.box(0.06, yy - 0.022, 0.48, 0.05, "", BLUE, 1, fill=0.35, lw=0)
        c.text(0.075, yy, line, size=17, family="Menlo", color=TEXT if on else TEXT2, va="center")
        if note and on:
            c.text(0.535, yy, "# " + note, size=14, family="Menlo", color=TEXT, va="center", ha="right")
    c.text(0.05, 0.83, "training loop (step_model.py, simplified)", size=16, color=TEXT2)

    # gradient descent on one weight (illustration)
    ax = c.axes([0.62, 0.26, 0.33, 0.48])
    w = np.linspace(-2, 2, 200)
    f = lambda v: 0.25 * v ** 2 + 0.15 * np.sin(2.5 * v) + 0.4
    ax.plot(w, f(w), color=TEXT2, lw=2.5)
    ax.set_xlabel("one weight")
    ax.set_ylabel("loss")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(0, 1.9)
    c.text(0.62, 0.78, "the idea, for one weight (illustration)", size=15, color=TEXT2)
    steps = 6
    k = int(min(max((t - cues[3]) / 0.7, 0), steps)) if t >= cues[3] else 0
    wpos = [-1.8]
    for _ in range(steps):
        dfdw = 0.5 * wpos[-1] + 0.375 * np.cos(2.5 * wpos[-1])
        wpos.append(wpos[-1] - 0.9 * dfdw)
    cw = wpos[k]
    slope = 0.5 * cw + 0.375 * np.cos(2.5 * cw)
    ax.plot([cw], [f(cw)], "o", color=TEXT, ms=16, zorder=5)
    if t >= cues[1]:   # gradient arrow points uphill
        L = 0.9 * min(abs(slope), 1.0 if t >= cues[2] else 9) * np.sign(slope)
        ax.annotate("", (cw + L * 0.6, f(cw) + L * 0.6 * slope), (cw, f(cw)),
                    arrowprops=dict(arrowstyle="-|>", color=GRAD, lw=3, mutation_scale=20))
        ax.text(cw + 0.15, f(cw) + 0.35, "gradient", color=GRAD, fontsize=15)
    for j in range(k):
        ax.annotate("", (wpos[j + 1], f(wpos[j + 1])), (wpos[j], f(wpos[j])),
                    arrowprops=dict(arrowstyle="-|>", color=PRED, lw=2, mutation_scale=16))
    if t >= cues[3]:
        c.text(0.785, 0.20, "w ← w − (Adam-scaled) step × gradient", size=17, ha="center")


def draw_training(c, t, T, cues, R):
    losses = R["losses"]
    u = ramp(t, cues[0] + 1.0, T - cues[0] - 3.0)
    it = int(round(800 * u ** 2))
    ax = c.axes([0.07, 0.22, 0.38, 0.55])
    smooth = np.convolve(losses, np.ones(20) / 20, mode="valid")
    ax.plot(np.arange(1, it + 1), losses[:it], color=PRED, lw=1, alpha=0.3)
    m = max(it - 19, 0)
    ax.plot(np.arange(20, 20 + m), smooth[:m], color=PRED, lw=2.5)
    if it:
        ax.plot([it], [smooth[max(min(it - 20, len(smooth) - 1), 0)]], "o", color=TEXT, ms=8)
    ax.set_yscale("log")
    ax.set_xlim(0, 800)
    ax.set_ylim(0.005, 1.0)
    ax.set_xlabel("training iteration")
    ax.set_ylabel("loss (log scale)")
    c.text(0.07, 0.81, f"iteration {it}", size=26, weight="bold")

    snap = max(s for s in SNAPSHOTS if s <= it)
    dens = R["snaps"][snap]
    taps = R["show_taps"]
    xs = np.arange(len(dens)) / 50
    import step_model as sm
    ax2 = c.axes([0.53, 0.22, 0.42, 0.55])
    ax2.fill_between(xs, sm.tap_density(len(dens), taps), color=TARGET, alpha=0.7, lw=0)
    ax2.plot(xs, dens, color=PRED, lw=2.5)
    ax2.set_xlim(0, xs[-1])
    ax2.set_ylim(0, 0.13)
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("strike density")
    c.text(0.53, 0.81, "held-out walking (never trained on)", size=18, color=TEXT2)
    c.text(0.95, 0.81, f"network: {dens.sum():.1f}   taps: {len(taps)}", size=18, ha="right")
    ax2.text(0.01, 0.93, "■", color=TARGET, fontsize=15, transform=ax2.transAxes)
    ax2.text(0.04, 0.93, "target (taps)", color=TEXT2, fontsize=15, transform=ax2.transAxes)
    ax2.text(0.26, 0.93, "—", color=PRED, fontsize=15, transform=ax2.transAxes)
    ax2.text(0.29, 0.93, f"network after {snap} iterations", color=TEXT2, fontsize=15, transform=ax2.transAxes)


def draw_live(c, t, T, cues, R):
    import step_model as sm
    live, dens, moving = R["live"], R["live_density"], R["live_moving"]
    view = 400   # 8 s on screen
    now = int(view + (len(live) - 1 - view) * ramp(t, cues[0], cues[3] - cues[0] + 1.5))
    g = np.linalg.norm(live[:, 3:], axis=1)
    lo = now - view
    xs = np.arange(lo, now + 1) / 50
    ax = c.axes([0.07, 0.48, 0.62, 0.32])
    ax.plot(xs, g[lo:now + 1], color=TEXT2, lw=2)
    counted = now - sm.LIVE_DELAY
    ab = ramp(t, cues[0] + 0.5)
    ax.axvspan((now - 256) / 50, now / 50, color=BLUE, alpha=0.15 * ab, lw=0)
    ax.text((now - 252) / 50, 640, "buffer: last 5.1 s", color=TEXT, fontsize=15, alpha=ab)
    al = ramp(t, cues[1])
    ax.axvline(counted / 50, color=TARGET, lw=2.5, ls="--", alpha=al)
    ax.text(counted / 50 - 0.1, 560, "counted up to here", color=TEXT, fontsize=15, ha="right", alpha=al)
    ax.annotate("", (now / 50, 470), (counted / 50, 470), arrowprops=dict(arrowstyle="<->", color=TEXT2), alpha=al)
    ax.text((counted + now) / 100, 490, "1 s look-ahead", color=TEXT2, fontsize=13, ha="center", alpha=al)
    ag = ramp(t, cues[2])
    still = np.flatnonzero(moving[lo:now + 1] == 0)
    if len(still) and ag:
        ax.axvspan(xs[still[0]], xs[still[-1]], color=VIOLET, alpha=0.25 * ag, lw=0)
        ax.text(xs[still[0]] + 0.1, 150, "ankle still\n→ counts nothing", color=TEXT, fontsize=15, alpha=ag)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(0, 720)
    ax.set_ylabel("rotation speed (°/s)")
    ax.set_xlabel("time (s)")

    steps = float(dens[:max(counted, 0)].sum())
    c.text(0.74, 0.74, "strides", size=18, color=TEXT2)
    c.text(0.74, 0.66, f"{steps / 2:.0f}", size=44, weight="bold")
    c.text(0.84, 0.74, "steps", size=18, color=TEXT2)
    c.text(0.84, 0.66, f"{steps:.0f}", size=44, weight="bold")
    c.text(0.83, 0.68, "×2", size=18, color=TEXT2, ha="right")
    ad = ramp(t, cues[3] + 1.5)
    c.text(0.07, 0.36, "distance = steps × step length", size=26, weight="bold", alpha=ad)
    c.text(0.07, 0.30, "step length is learned from walks over a measured distance, and grows with your pace",
           size=18, color=TEXT2, alpha=ad)
    c.text(0.07, 0.24, f"e.g. {round(steps)} steps × 0.70 m = {round(steps) * 0.7:.1f} m   (0.70 m is an example)",
           size=18, color=TEXT2, alpha=ad)


def draw_results(c, t, T, cues, R):
    import step_model as sm
    rep, test = R["report"], R["test"]
    a1 = ramp(t, cues[1])
    c.text(0.07, 0.70, f"{test['error_pct'] * 100:+.1f}%", size=60, weight="bold", alpha=a1)
    c.text(0.07, 0.64, f"count error on held-out walking\n{test['predicted']:.0f} counted vs {test['true']} tapped steps",
           size=18, color=TEXT2, va="top", alpha=a1)
    a2 = ramp(t, cues[2])
    c.text(0.07, 0.43, f"{rep['net_false_per_min']:.1f}  vs  {rep['baseline_false_per_min']:.0f}", size=48,
           weight="bold", alpha=a2)
    c.text(0.07, 0.37, "false steps per minute while still or biking\nnetwork  vs  simple peak detector",
           size=18, color=TEXT2, va="top", alpha=a2)

    seg = np.array(test["segment_errors"])
    s = sm.summarize(seg)
    a3 = ramp(t, cues[3])
    ax = c.axes([0.52, 0.24, 0.43, 0.48])
    i = np.arange(len(seg))
    ax.bar(i, seg, 0.7, color=PRED, alpha=a3)
    ax.axhline(0, color=TEXT2, lw=1, alpha=a3)
    ax.axhspan(s["ci95"][0], s["ci95"][1], color=TARGET, alpha=0.25 * a3, lw=0)
    ax.axhline(s["mean"], color=TARGET, lw=2, alpha=a3)
    ax.set_xticks(i, [f"{10 * k}–{10 * k + 10}" for k in i], fontsize=11)
    ax.set_xlabel("held-out 10 s stretch (s)")
    ax.set_ylabel("count error (steps)")
    lim = max(np.abs(seg).max(), 1) * 1.3
    ax.set_ylim(-lim, lim)
    fade_axes(ax, a3)
    c.text(0.52, 0.80, f"average {s['mean']:+.2f} steps per 10 s  ·  95% confidence interval "
                       f"{s['ci95'][0]:+.2f} to {s['ci95'][1]:+.2f}", size=16, alpha=a3)
    c.text(0.52, 0.76, "band = 95% CI of the average error", size=14, color=TEXT2, alpha=a3)


def draw_recap(c, t, T, cues, R):
    items = [("MPU-6050", "ankle", ORANGE), ("STM32", "50 Hz", BLUE), ("Python", "Linux", AQUA),
             ("kNN", "activity", GREEN), ("PyTorch net", "steps", VIOLET), ("Phone", "web page", YELLOW)]
    xs = [0.04, 0.20, 0.36, 0.53, 0.53, 0.82]
    ys = [0.50, 0.50, 0.50, 0.62, 0.38, 0.50]
    starts = [cues[0], cues[0] + 0.7, cues[0] + 1.4, cues[1], cues[1] + 1.5, cues[2]]
    for (name, sub, col), x, y, s0 in zip(items, xs, ys, starts):
        c.box(x, y, 0.13, 0.12, name, col, ramp(t, s0), sub=sub, size=18)
    for (x0, y0, x1, y1), s0 in zip([(0.17, 0.56, 0.20, 0.56), (0.33, 0.56, 0.36, 0.56), (0.49, 0.58, 0.53, 0.68),
                                     (0.49, 0.54, 0.53, 0.44), (0.66, 0.68, 0.82, 0.58), (0.66, 0.44, 0.82, 0.54)],
                                    starts[1:3] + [starts[3], starts[4], starts[5], starts[5]]):
        c.arrow(x0, y0, x1, y1, alpha=ramp(t, s0))
    a = ramp(t, cues[2] + 1)
    c.text(0.5, 0.25, "Built with the app's own code and your recorded walking data", size=20, color=TEXT2,
           ha="center", alpha=a)


SCENES = [
    ("", "", ["This is how the gait wearable counts your steps.",
              "We'll follow the data from the sensor on your ankle, through a PyTorch neural network, "
              "to how that network learns with back-propagation."], draw_title),
    ("The system", "The hardware", [
        "An MPU-6050 strapped to the left ankle measures acceleration and rotation, each on three axes.",
        "The UNO Q's STM32 microcontroller reads it 50 times a second and sends every sample over the Bridge "
        "to Python on the board's Linux side.",
        "Python runs the models and serves a web page to your phone, over Wi-Fi or your phone's hotspot."],
     draw_hardware),
    ("The system", "What the sensor sees", [
        "Here is real data from one of your walks.",
        "Each time the left foot swings forward the rotation spikes, and when it lands, acceleration jumps.",
        "That repeating pattern is a stride. The job is to count them."], draw_signal),
    ("Part 1", "What are you doing? A kNN classifier", [
        "First, a k-nearest-neighbour classifier decides whether you're still, walking, running or biking.",
        "Each 2.56-second window becomes a list of features. Here are two of the 34.",
        "A new window is labelled by a vote among the five most similar training windows.",
        "No neural network here, just distances."], draw_knn),
    ("Part 2 · Step counter", "Teaching it what a step is", [
        "To teach the network what a step is, you tap the phone each time the sensor foot lands.",
        "Each tap becomes a small bell curve with an area of exactly one.",
        "Added together, they form the target the network must learn: a strike density.",
        "Its running total counts strides, and doubling it gives steps."], draw_labels),
    ("Part 2 · Step counter", "The neural network, in PyTorch", [
        "The network is a small one-dimensional convolutional net with 7,089 weights.",
        "It reads 4.16 seconds of all six channels at once.",
        "Two convolution and pooling stages shrink time by four, so the middle layers see more than a second of motion.",
        "Then it stretches back to 50 samples a second and outputs one positive number per sample: "
        "how much of a footstrike is happening there."], draw_architecture),
    ("Part 2 · Step counter", "Inside a layer: convolution", [
        "A convolution slides a small grid of weights along the signal.",
        "At each position it multiplies and adds, giving a new signal that is high wherever the pattern matches.",
        "ReLU then sets the negative values to zero.",
        "This is a real filter from the trained network. Each layer has sixteen, and all their weights are learned."],
     draw_convolution),
    ("Part 3 · Training", "Measuring the mistake: the loss", [
        "During training, PyTorch cuts random four-second crops from your recordings, 32 at a time, "
        "including still and biking clips with no steps.",
        "The prediction is compared with the target in 0.64-second bins.",
        "The loss is the squared difference in the count for each bin, plus a smaller term for the whole crop.",
        "Bins make it forgiving of taps that are slightly early or late."], draw_loss),
    ("Part 3 · Training", "Back-propagation", [
        "Back-propagation asks, for every one of the 7,089 weights: if I nudge this weight, how does the loss change?",
        "In the forward pass, PyTorch records every operation in a graph.",
        "loss.backward() walks that graph in reverse, applying the chain rule layer by layer.",
        "Each weight ends up with a gradient: the direction that would make the loss bigger."], draw_backprop),
    ("Part 3 · Training", "Taking a step downhill", [
        "This is the training loop from step_model.py, slightly simplified.",
        "zero_grad clears the old gradients, and loss.backward() computes new ones.",
        "Clipping caps their size, so one odd batch can't wreck the network.",
        "Then the Adam optimizer moves every weight a small step against its gradient: downhill on the loss."],
     draw_step),
    ("Part 3 · Training", "Learning, iteration by iteration", [
        "Repeat that 800 times. On the board it takes about 80 seconds.",
        "The loss falls fast, then levels off.",
        "Watch the prediction on walking it never trained on: it starts as a flat line, finds the rhythm, "
        "and ends with one bump per tap."], draw_training),
    ("Part 4 · On the board", "Counting live", [
        "On the board, the trained network runs twice a second on the latest five seconds of data.",
        "It counts the strides from one second ago, so it can look a little ahead.",
        "Anything while the ankle isn't rotating is ignored, so a still board counts zero.",
        "Strides times two gives steps, and steps times your step length gives distance."], draw_live),
    ("Part 4 · On the board", "How good is it?", [
        "To measure accuracy, the last fifth of the recording was held out from training.",
        "On those 158 steps the network counted 153, about 3 percent low.",
        "While still or biking it made under 6 false steps a minute, against 65 for a simple peak detector.",
        "Test runs on the web page give the same kind of result: an average error with a 95 percent "
        "confidence interval."], draw_results),
    ("", "The whole system", [
        "Sensor, microcontroller, and Python on Linux.",
        "A kNN classifier names the activity, and a PyTorch network, trained by back-propagation, counts the steps.",
        "All of it runs on the board, and you watch it on your phone."], draw_recap),
]


# ---------- narration ----------

def narrate(scene_i, sentences):
    """One wav per sentence (macOS say); returns their durations in seconds."""
    durs = []
    for j, s in enumerate(sentences):
        path = WORK / f"s{scene_i:02d}_{j}.wav"
        if not path.exists():
            subprocess.run(["say", "-v", VOICE, "-r", str(RATE), "--file-format=WAVE",
                            "--data-format=LEI16@22050", "-o", str(path), spoken(s)], check=True)
        with wave.open(str(path)) as w:
            durs.append(w.getnframes() / w.getframerate())
    return durs


def timing(durs):
    cues, t = [], LEAD
    for d in durs:
        cues.append(t)
        t += d + GAP
    return cues, t - GAP + TAIL


# ---------- rendering ----------

def render_scene(args):
    i, cues, T, sentences = args
    plt = setup_matplotlib()
    import imageio_ffmpeg
    R = prepare()
    part, title, _, draw = SCENES[i]
    fig = plt.figure(figsize=(W / 120, H / 120), dpi=120)
    out = WORK / f"scene{i:02d}.mp4"
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", str(out)],
                          stdin=subprocess.PIPE)
    frames = int(round(T * FPS))
    import textwrap
    from matplotlib.patches import Rectangle
    for f in range(frames):
        t = f / FPS
        fig.clf()
        c = Canvas(fig)
        draw(c, t, T, cues, R)
        if title:
            c.text(0.04, 0.945, part.upper(), size=14, color=MUTED, weight="bold")
            c.text(0.04, 0.895, title, size=32, weight="bold")
        for k in range(len(SCENES)):
            c.dot(0.70 + k * 0.019, 0.945, 0.004, TEXT if k == i else GRID)
        # caption: the sentence being spoken
        cur = max([j for j, q in enumerate(cues) if q <= t + 0.05] or [0])
        cap = "\n".join(textwrap.wrap(sentences[cur], 92))
        fig.add_artist(Rectangle((0, 0), 1, 0.13, transform=fig.transFigure, color="#0f0f0e", alpha=0.85, lw=0))
        c.text(0.5, 0.065, cap, size=22, color=TEXT, ha="center", va="center", linespacing=1.35)
        fade = min(ramp(t, 0, 0.35), 1 - ramp(t, T - 0.35, 0.35))
        if fade < 1:
            fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, color=BG, alpha=1 - fade, lw=0, zorder=100))
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())
    ff.stdin.close()
    ff.wait()
    plt.close(fig)
    return out, frames


def build_audio(plan, total_frames):
    rate = 22050
    track = np.zeros(int(total_frames / FPS * rate) + rate, dtype=np.int16)
    for i, start_frame, cues in plan:
        for j, q in enumerate(cues):
            with wave.open(str(WORK / f"s{i:02d}_{j}.wav")) as w:
                a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            s = int((start_frame / FPS + q) * rate)
            track[s:s + len(a)] = a[:len(track) - s]
    path = WORK / "narration.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(track.tobytes())
    return path


def main():
    import imageio_ffmpeg
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prepare()
    only = [int(a) for a in sys.argv[1:] if a.isdigit()]   # e.g. "make_video.py 5" renders scene 5 only
    jobs = []
    for i, (_, _, sentences, _) in enumerate(SCENES):
        cues, T = timing(narrate(i, sentences))
        jobs.append((i, cues, T, sentences))
    todo = [j for j in jobs if not only or j[0] in only]
    with Pool(min(len(todo), 8)) as pool:
        results = pool.map(render_scene, todo)
    if only:
        print("rendered", [str(r[0]) for r in results])
        return
    plan, start = [], 0
    for (i, cues, T, _), (_, frames) in zip(jobs, results):
        plan.append((i, start, cues))
        start += frames
    audio = build_audio(plan, start)
    listing = WORK / "scenes.txt"
    listing.write_text("".join(f"file '{r[0]}'\n" for r in results))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-i", str(audio), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", "-movflags", "+faststart", str(OUT)], check=True)
    print(f"{OUT}  ({start / FPS / 60:.1f} min)")


if __name__ == "__main__":
    main()
