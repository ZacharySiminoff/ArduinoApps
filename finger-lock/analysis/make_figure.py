#!/usr/bin/env python3
"""Draw the report figure from the measured results.

Usage (from the ArduinoApps folder, after the three measurement scripts):
    finger-lock/training/.venv/bin/python finger-lock/analysis/make_figure.py

Reads analysis/results/{pipeline,board_vs_laptop,accuracy}.json and writes
analysis/latency_figure.png (and .pdf for print).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / "results"
pipe = json.loads((R / "pipeline.json").read_text())
bench = json.loads((R / "board_vs_laptop.json").read_text())
acc = json.loads((R / "accuracy.json").read_text())

# ---------- measured numbers (ms) ----------
board_stages = pipe["heatmap_off"]["board_stages_ms"]["stages"]
frame_ms = board_stages["frame_interval"]["mean"]                       # ~98 ms (10 fps)
board_prep = board_stages["resize_160x120"]["mean"] + board_stages["bgr_to_rgb"]["mean"]
board_net = bench["board"]["threads_2"]["predict"]["mean"]               # 26.5 ms
wifi_out = pipe["heatmap_off"]["capture_to_laptop_ms"]["mean"]           # 64 ms
laptop_prep = pipe["laptop_inference"]["decode_resize"]["mean"]
laptop_net = pipe["laptop_isolated_ms"]["cpu_predict"]["mean"]           # 2.0 ms
wifi_back = pipe["ping"]["rtt_ms"]["p50"] / 2                            # one way ~ half the ping
bridge = bench["board"]["bridge_ping_ms"]["mean"] / 2                    # one-way call to the MCU
predict_period_now = 2 * frame_ms                                        # board predicts every other frame
HOLD = 1500

# ---------- style (reference palette, light surface) ----------
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C_NET, C_WIFI, C_WAIT, C_SMOOTH, C_MCU = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
C_HOLD = "#d3d2cb"     # neutral: the hold is a design choice, not a system delay

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": AXIS,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

fig = plt.figure(figsize=(10, 12), dpi=200)
# explicit panel boxes [left, bottom, width, height] so titles, legends and labels never collide
BOX = {"A": [0.2, 0.745, 0.74, 0.105], "B": [0.2, 0.445, 0.74, 0.175], "C": [0.2, 0.125, 0.74, 0.165]}
fig.text(0.03, 0.968, "Running the finger-counting network on the UNO Q vs. on the laptop",
         fontsize=15, fontweight="bold")
fig.text(0.03, 0.948, "Measured on the live system. The laptop computes 13× faster, but sending frames over Wi-Fi "
         "costs more than the whole on-board computation,\nand the 1.5 s hold rule dwarfs every other delay. "
         "Accuracy is identical on both devices.", fontsize=10, color=INK2, va="top")


def style_axis(ax, xlabel):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.tick_params(axis="x", length=0, labelsize=9)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)


def panel_title(ax, letter, title, sub):
    top = ax.get_position().y1
    fig.text(0.03, top + 0.047, f"{letter}  {title}", fontsize=12, fontweight="bold")
    fig.text(0.03, top + 0.027, sub, fontsize=9.5, color=INK2)


def stacked(ax, rows, scale=1.0):
    """rows: [(label, [(value, color), ...]), ...] drawn top to bottom."""
    for i, (label, segs) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0
        for value, color in segs:
            ax.barh(y, value * scale, left=left, height=0.46, color=color,
                    edgecolor=SURFACE, linewidth=1.6)   # surface-colour gap between segments
            left += value * scale
        rows[i] = (label, segs, left, y)
    ax.set_yticks([r[3] for r in rows], [r[0] for r in rows])
    return rows


# ---------- A: per frame ----------
axA = fig.add_axes(BOX["A"])
rows = stacked(axA, [
    ("UNO Q", [(board_prep + board_net, C_NET)]),
    ("Laptop", [(wifi_out, C_WIFI), (laptop_prep + laptop_net, C_NET), (wifi_back, C_WIFI)]),
])
style_axis(axA, "milliseconds")
axA.set_xlim(0, 100)
panel_title(axA, "A", "From a captured frame to an answer the board can act on",
            "One frame, typical (mean) times. Laptop = frames sent over Wi-Fi, answer sent back.")
for label, segs, total, y in rows:
    axA.text(total + 1.2, y, f"{total:.0f} ms", va="center", fontsize=10.5, fontweight="bold")
axA.text((board_prep + board_net) / 2, rows[0][3], f"network {board_net:.0f} ms", ha="center", va="center",
         color="white", fontsize=9)
axA.text(wifi_out / 2, rows[1][3], f"Wi-Fi to laptop {wifi_out:.0f} ms", ha="center", va="center",
         color="white", fontsize=9)
axA.annotate(f"network {laptop_net:.0f} ms (13× faster)", xy=(wifi_out + (laptop_prep + laptop_net) / 2, rows[1][3] + 0.24),
             xytext=(wifi_out - 4, rows[1][3] + 0.56), fontsize=8.5, color=INK2, ha="right", va="center",
             arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=0))
axA.annotate(f"Wi-Fi back {wifi_back:.0f} ms", xy=(wifi_out + laptop_prep + laptop_net + wifi_back / 2, rows[1][3] + 0.24),
             xytext=(wifi_out + 12, rows[1][3] + 0.56), fontsize=8.5, color=INK2, ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=0))
axA.set_ylim(-0.45, 1.4)

# ---------- B: what you feel ----------
axB = fig.add_axes(BOX["B"])
s = 1 / 1000
rows = stacked(axB, [
    ("UNO Q (now: every\nother frame checked)", [(frame_ms / 2 + frame_ms / 2, C_WAIT), (board_prep + board_net, C_NET),
                                                  (predict_period_now, C_SMOOTH), (HOLD, C_HOLD), (bridge, C_MCU)]),
    ("UNO Q (checking\nevery frame)", [(frame_ms / 2, C_WAIT), (board_prep + board_net, C_NET),
                                       (frame_ms, C_SMOOTH), (HOLD, C_HOLD), (bridge, C_MCU)]),
    ("Laptop", [(frame_ms / 2, C_WAIT), (wifi_out, C_WIFI), (laptop_prep + laptop_net, C_NET), (wifi_back, C_WIFI),
                (frame_ms, C_SMOOTH), (HOLD, C_HOLD), (bridge, C_MCU)]),
], scale=s)
style_axis(axB, "seconds")
axB.set_xlim(0, 2.15)
panel_title(axB, "B", "From showing a digit to the lock accepting it",
            "Typical times. The camera's own internal delay (~50–150 ms, the same for every option) is not included.")
for label, segs, total, y in rows:
    axB.text(total + 0.02, y, f"{total:.2f} s", va="center", fontsize=10.5, fontweight="bold")
    hold_left = sum(v for v, c in segs[:[c for _, c in segs].index(C_HOLD)]) * s
    axB.text(hold_left + HOLD * s / 2, y, "1.5 s hold rule (by design)", ha="center", va="center",
             color=INK, fontsize=9)
axB.legend(handles=[Patch(color=C_WAIT, label="Waiting for a frame to be checked"),
                    Patch(color=C_WIFI, label="Wi-Fi transfer"),
                    Patch(color=C_NET, label="Image prep + network"),
                    Patch(color=C_SMOOTH, label="Smoothing (2 of last 3 must agree)"),
                    Patch(color=C_HOLD, label="Hold rule"),
                    Patch(color=C_MCU, label=f"Code check + command to motor MCU ({bridge:.0f} ms)")],
           loc="upper center", bbox_to_anchor=(0.42, -0.24), ncol=3, frameon=False, fontsize=8.5,
           handlelength=1.1, handleheight=0.9, columnspacing=1.4)

# ---------- C: accuracy vs JPEG compression ----------
axC = fig.add_axes(BOX["C"])
fa = acc["frame_accuracy_pct"]
base = fa["as_stored (board path)"]
qs = [90, 70, 50, 30, 15]
ys = [fa[f"jpeg 160x120 q{q}"] for q in qs]
kb = [acc["jpeg_kb"][f"jpeg 160x120 q{q}"] for q in qs]
xs = list(range(len(qs)))
axC.axhspan(base - 2, base + 2, color="#f0efec", zorder=0)
axC.axhline(base, color=AXIS, linewidth=1, zorder=1)
axC.plot(xs, ys, color=C_NET, linewidth=2, solid_capstyle="round", zorder=3)
axC.scatter(xs, ys, s=36, color=C_NET, edgecolor=SURFACE, linewidth=1.6, zorder=4)
axC.text(-0.33, base + 0.45, f"uncompressed, as the board sees it: {base:.1f}%", ha="left", va="bottom",
         fontsize=8.5, color=INK2)
axC.text(-0.33, base - 2 + 0.2, "shaded: ±2%, the noise level of this test (6 held-out holds)", ha="left", va="bottom",
         fontsize=8, color=MUTED)
axC.text(xs[-1] + 0.08, ys[-1], f"{ys[-1]:.1f}%", va="center", fontsize=9, fontweight="bold")
axC.set_xticks(xs, [f"quality {q}\n{k:.1f} KB" for q, k in zip(qs, kb)])
axC.set_xlim(-0.4, len(qs) - 0.4)
axC.set_ylim(77, 87.5)
axC.set_yticks([78, 80, 82, 84, 86], ["78%", "80%", "82%", "84%", "86%"])
axC.spines[["top", "right", "left"]].set_visible(False)
axC.grid(axis="y", color=GRID, linewidth=0.8)
axC.set_axisbelow(True)
axC.tick_params(length=0, labelsize=9)
axC.tick_params(axis="y", colors=MUTED)
axC.set_xlabel("JPEG compression of a 160×120 frame sent to the laptop (more compression →)", fontsize=9, color=MUTED)
panel_title(axC, "C", "Accuracy if frames are compressed for the trip to the laptop",
            f"Per-frame accuracy on photos the network never trained on ({acc['held_out_photos']} photos). "
            f"Board and laptop gave identical answers on {bench['n_images']}/{bench['n_images']} photos.")

fig.text(0.03, 0.014,
         "Measured 2026-11-15: Arduino UNO Q (4× Kryo-V2 @ 2.0 GHz, PyTorch 2.15 CPU, 2 threads, SK-C201 USB camera at ~10 fps) and a "
         "MacBook (Apple silicon) on 2.4 GHz home Wi-Fi.\nOne-way Wi-Fi times ±25 ms (clock sync). Per-digit accuracy through the "
         f"hold rule: {acc['digit_summary']['first_digit_correct']}/{acc['digit_summary']['holds']} digits correct, "
         f"{acc['digit_summary']['wrong_digits_accepted']} wrong digits accepted in {acc['digit_summary']['seconds_of_video']:.0f} s of unseen video.",
         fontsize=7.5, color=MUTED, va="bottom")

fig.savefig(HERE / "latency_figure.png")
fig.savefig(HERE / "latency_figure.pdf")
print("saved", HERE / "latency_figure.png")
