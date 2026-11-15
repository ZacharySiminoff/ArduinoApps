# Where should the network run? Delays, speed and accuracy: UNO Q vs laptop

All numbers below were measured on the real system on 2026-11-15:
- the UNO Q running the Finger Lock app with the SK-C201 USB camera;
- a MacBook (Apple silicon) on the same home Wi-Fi ("Abdul 2.4", 2.4 GHz);
- the deployed model (5 conv layers, 211k weights, 160×120 input).

Training is not compared; it always happens on the laptop.

![Delays and accuracy: UNO Q vs laptop](latency_figure.png)

**Short answer: keep the network on the UNO Q.** The laptop runs the
network ~13× faster (2 ms vs 27 ms). But getting a frame to the laptop
over Wi-Fi takes ~64 ms, more than the whole on-board computation. The
camera, not the network, sets the pace, and the 1.5 s hold rule dwarfs every
other delay. Running on the board also keeps working with no laptop or
Wi-Fi, and keeps the unlock decision inside the safe.

## 1. The pipeline

```
 hand ─► camera ─USB─► board: grab frame ─► shrink 160×120 ─► network ─► smooth (avg of 3) ─► hold 1.5 s ─► code check ─► Bridge ─► MCU ─► motor pin (0.2 s)
                              │
                              └─► shrink 320×240 ─► JPEG ─► Wi-Fi ─► browser (live video)

 "laptop inference" variant: board grab ─► JPEG ─► Wi-Fi ─► laptop: decode ─► shrink ─► network ─► Wi-Fi back ─► board: smooth, hold, check ─► Bridge ─► MCU
```

## 2. Every delay, measured

### On the board (from `GET /api/timing`, rolling over the last 300 frames)

| Stage | Mean | p95 | Notes |
|---|---|---|---|
| Camera frame interval | **98 ms** (10.1 fps) | 100 ms | 66 ms (15 fps) in brighter light, ~133 ms (7.5 fps) in dim light; auto-exposure lengthens frames |
| Waiting for the next frame | 71 ms | 96 ms | The loop is idle ~70% of the time: **the camera is the bottleneck** |
| Shrink to 160×120 | 1.5 ms | 1.9 ms | |
| BGR→RGB | 0.1 ms | 0.2 ms | |
| **Network (prediction)** | **26.5 ms** | 36 ms | Standalone benchmark, 2 threads; 29–31 ms inside the app |
| Network + heatmap (Smooth / Detailed) | 28–29 / 36–40 ms | 31 / 46 ms | Grad-CAM adds a backward pass |
| Code-entry logic | 0.02 ms | 0.03 ms | |
| Live video: shrink + JPEG | 3.3 ms | 4.0 ms | 6.1 KB JPEG (8.2 KB as base64) per frame |
| Live video: hand to web server | 0.5 ms | 0.6 ms | |
| All work per frame | 26 ms | 51 ms | Out of a 98 ms frame period |
| Python → microcontroller → Python (Bridge round trip) | **5.6 ms** | 8.4 ms | Timed with a no-op `ping` on the MCU; the motor command is a one-way call, so ~3 ms |

**Predictions happen on every other frame (4.96/s, camera 9.92/s).**
`PREDICT_FPS = 8` spaces predictions ≥112 ms apart, and with a 98 ms camera
only every second frame qualifies. This adds ~100 ms of reaction time (see §5).

**Threads:** the network takes 28.8 ms with 1 thread, 26.5 ms with 2, and
34.4 ms with 4 (p95 69 ms). Four threads compete with the camera and web
server, so the app's 2 is the sweet spot. Bigger gains would need the board's
GPU/DSP, which PyTorch's CPU build doesn't use.

### Wi-Fi between the board and the laptop

| Measurement | Value |
|---|---|
| Ping round trip | median 9.8 ms, mean 14.6 ms, p95 33 ms, max 43 ms, jitter (st. dev.) 10.3 ms, 0% loss (40 pings) |
| HTTP throughput (46 KB file) | mean 6.5 Mbit/s (3.1–10.0) |
| Live video stream | ~10 fps × 8.2 KB ≈ 82 KB/s ≈ 0.65 Mbit/s, about 10% of that throughput per viewer |
| **Frame capture → arrival on laptop** | **mean 64 ms, p95 99 ms** (75 / 123 ms while heatmaps were also computed) |

One-way delays use a clock-offset estimate, taken from the HTTP request with the
smallest round trip (50 ms), so they carry about **±25 ms** of uncertainty.
They include the board's JPEG encode (3 ms), Socket.IO and Wi-Fi.

### On the laptop (running the network on the frames the board streams)

| Stage | Mean | p95 |
|---|---|---|
| Decode JPEG + shrink to 160×120 | 1.7 ms | 2.2 ms |
| Network, laptop CPU (isolated) | **2.0 ms** | 2.1 ms |
| Network + heatmap, laptop CPU | 2.2 ms | 2.4 ms |
| Network, laptop GPU (MPS) | 1.5 ms | 1.8 ms; the **first** GPU call took 421 ms (warm-up) |
| Network, laptop CPU, while also receiving video | 5.0 ms | 6.5 ms |
| **Frame capture → laptop has the answer** | **75 ms** | 108 ms |

The GPU barely beats the CPU: one 160×120 image is too little work to make
up for the cost of sending it to the GPU and back.

## 3. Head to head: from a captured frame to an answer the board can act on

| | On the UNO Q | On the laptop |
|---|---|---|
| Get the frame to the network | 0 ms | ~64 ms (JPEG + Wi-Fi) |
| Prep + network | ~28 ms | ~4 ms |
| Get the answer back to the board | 0 ms | ~5 ms typical, ~17 ms p95 (half the ping) |
| **Total** | **~28 ms** | **~75 ms typical, ~125 ms p95** |
| Network compute | 13× slower | 13× faster |
| Board CPU used by the network | busy ~15% of the time (5 × 29 ms per second, on 2 of the 4 cores) | ~0 (but the board still encodes and sends every frame, 3.3 ms each) |
| Works with the laptop off or Wi-Fi down | yes | **no: the lock can't open** |
| Unlock decision made by | the board itself | a message arriving over the network, which could be faked |
| Camera video leaves the device | only to people viewing the page | always, to the laptop |

The extra ~50 ms of the laptop route is real, but small next to the rest of
the system (below).

## 4. Accuracy

**Same pixels, same answers.** 300 photos were decoded once on the laptop
and run on the board's CPU, the laptop's CPU and the laptop's GPU. All three
gave the same answer for all 300 (100%). The largest difference in any
probability was 0.00000024, just floating-point rounding. Moving the
network doesn't change its accuracy by itself.

**What the trip over Wi-Fi does: JPEG compression.** To reach the laptop,
frames must be compressed. On photos from holds the network never trained on
(474 photos, 6 holds; model retrained without them):

| Frame sent as | Size | Accuracy | Answers changed vs. uncompressed |
|---|---|---|---|
| Uncompressed (what the board's network sees) | 56 KB raw | 83.1% | — |
| JPEG 160×120, quality 90 | 5.3 KB | 83.1% | 0.6% |
| JPEG 160×120, quality 70 | 3.0 KB | 82.3% | 2.7% |
| JPEG 160×120, quality 50 | 2.4 KB | 84.4% | 3.4% |
| JPEG 160×120, quality 30 | 2.0 KB | 82.3% | 4.6% |
| JPEG 160×120, quality 15 | 1.5 KB | 79.7% | 7.8% |
| JPEG 320×240 (current live video), quality 70 | 6.2 KB | 85.2% | 2.1% |

Down to quality 30, accuracy moves by about ±2%, which is within the noise
of a 6-hold test set. Only heavy compression (quality 15) clearly hurts.
Compression is a minor cost: the laptop route would lose almost nothing
here. (Caveat: the stored photos were already JPEG quality 95, and the
320×240 rows are upscaled photos, so they approximate real camera frames.)

**Per-frame accuracy is not per-digit accuracy.** Each held-out hold
(photos 0.25 s apart, so a real time sequence) was fed through the app's actual
code-entry function (`update_entry`, imported from `main.py`):

| Hold | Frames right | Digits accepted (digit @ seconds) |
|---|---|---|
| 0 | 100% | 0 @ 1.5 |
| 1 | 98% | 1 @ 1.5, 1 @ 8.0 |
| 2 | 100% | 2 @ 3.0 |
| 3 | **63%** | 3 @ 1.5, 3 @ 5.5, 3 @ 12.5 |
| 4 | 98% | 4 @ 1.5, 4 @ 8.75 |
| 5 | 100% | 5 @ 1.5 |

Over 118 s of unseen video: **6/6 first digits correct, 0 wrong digits
accepted**, even for the "3" hold, where 37% of frames were wrong. The
1.5 s hold, the 60% confidence bar and the 3-frame average filter out
almost all single-frame mistakes. So small per-frame accuracy changes, such
as JPEG compression, matter even less at the level of entering a code.

**A side effect the simulation found:** during a long hold, a brief
flicker to another count (≥0.4 s) counts as "dropping your hand", so the
**same digit can be entered again** (the "3" was accepted 3 times in 12.5 s).
In normal use you move on after a digit, but it explains an occasional
accidental double digit. Possible fixes are in §6.

## 5. What you feel: from showing a digit to the board accepting it

| Step | On the UNO Q now | On the board, predicting every frame | On the laptop |
|---|---|---|---|
| Camera's own delay (exposure, USB, decode) | not measured, typically 50–150 ms for a USB webcam | same | same |
| Until the next frame captures the change | avg 49 ms (half a frame) | 49 ms | 49 ms |
| Until a frame is predicted | avg ~50 ms (every other frame) | 0 | 0 |
| Getting the answer | 28 ms | 28 ms | ~75 ms |
| Smoothing (2 of the last 3 predictions must agree) | ~200 ms | ~100 ms | ~100 ms |
| **Hold rule** | **1500 ms** | **1500 ms** | **1500 ms** |
| Code check + Bridge to MCU | ~3 ms | ~3 ms | ~3 ms (+ ~5 ms Wi-Fi back) |
| **Total, excluding the camera's own delay** | **~1.83 s** | **~1.68 s** | **~1.73 s** |

- The 1.5 s hold is ~85% of the wait, and it's a choice, made so that
  confidence builds and false inputs are rare.
- Of the rest, the biggest pieces are smoothing and the camera frame rate,
  not where the network runs.
- The laptop route only looks competitive because it would predict every
  frame. Fixing the board to do the same makes it the fastest option.

The live video on the web page arrives ~64 ms after capture (+ the camera's
own delay + a few ms for the browser to draw it).

## 6. Recommendations

1. **Keep inference on the board.**
   - It's within ~50 ms of the laptop route for decisions.
   - It works offline and needs no laptop running.
   - The unlock decision can't be faked over the network.
   - Accuracy is identical.
2. **Predict on every frame** (raise `PREDICT_FPS` to 15).
   - Cost: up to 15 × 29 ms ≈ 44% of the network's 2 threads in bright light, and the existing self-limiter still caps it.
   - Gain: ~150 ms faster digits, and smoothing over 3 *fresh* frames instead of 3 frames spread over 0.6 s.
3. **More light** is the cheapest speed-up. The camera drops from 15 fps
   to 7.5 fps as it gets darker, which doubles the sampling and smoothing delays
   and adds motion blur, which hurts accuracy.
4. **Stop accidental repeat digits**: make "dropping your hand" mean low
   confidence (hand moving or gone) for `RELEASE_SECONDS`, rather than any
   other count, or raise `RELEASE_SECONDS` from 0.4 s to ~0.8 s.
5. If the laptop *were* used: send 160×120 JPEG at quality ~70 (3 KB/frame,
   no measurable accuracy loss), warm the GPU up at start-up, and keep a
   fallback on the board for when the laptop is away.

## 7. How this was measured (and how to repeat it)

From the `ArduinoApps` folder, with the app running on the board:

    finger-lock/training/.venv/bin/python finger-lock/analysis/measure_pipeline.py   # Wi-Fi, live stream, laptop inference
    finger-lock/training/.venv/bin/python finger-lock/analysis/run_board_bench.py    # board benchmark, Bridge, agreement
    finger-lock/training/.venv/bin/python finger-lock/analysis/accuracy_effects.py   # JPEG and hold-rule effects

Results are saved in `analysis/results/*.json`. The app reports live per-stage
timings, frame rate and prediction rate at `http://MyBoard.local:7000/api/timing`.

Caveats:
- Board benchmarks ran while the app was running (real conditions, a little contention).
- During the first live-stream phase, another open page was requesting a
  heatmap, so those board timings include heatmap work.
- One-way Wi-Fi delays are ±25 ms (clock sync).
- The camera's internal delay needs external equipment to measure and is not included.
- The held-out test has only 6 holds, so accuracy differences under ~2% are noise.
- The hold-rule simulation uses 4 photos/s (how the photos were taken), not the live 5–10/s.
