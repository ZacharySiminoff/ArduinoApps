"""Step counting (a small PyTorch network) and distance estimation.

Training labels come from the web page: while walking you tap the phone
every time the foot WITH THE SENSOR lands. The other foot is hard to see from
one ankle and caused false counts, so the network only learns sensor-foot
strikes and the step count is that number times 2. Each tap becomes a small
Gaussian bump that integrates to exactly 1, so the target is a "strike
density" signal and the count is simply its running sum. Spreading each tap
over ~0.1 s makes the target tolerant of taps that are a little early or late.

The network is a tiny 1-D convolutional encoder/decoder (~5k weights). It
works on a 4x-downsampled copy of the signal and expands back to 50 Hz, which
trains about twice as fast as a plain convolution stack on the board's CPU.

Still and bike recordings from the gait classifier are used as examples with
zero steps, so rhythmic pedalling is not counted as walking.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

from gait_model import SAMPLE_RATE_HZ

TAP_SIGMA = 4            # samples (80 ms) of spread around each tap
CROP = 208               # training crop length (4.16 s); CROP - 2*EDGE must divide by BIN
EDGE = 24                # crop edges excluded from the loss (no context there)
BIN = 32                 # loss compares step counts in 0.64 s bins
ITERATIONS = 800
BATCH = 32
VAL_FRACTION = 0.2       # last 20% of every recording is held out for testing
NEGATIVE_SHARE = 0.3     # fraction of training crops taken from still/bike
LIVE_DELAY = 48          # samples of look-ahead the live counter waits for (~1 s)
STEPS_PER_TAP = 2        # one tap per sensor-foot strike = two steps
SEGMENT_SECONDS = 10     # test runs are also scored in 10 s pieces
MOTION_GATE = 40         # deg/s: no steps unless the ankle rotates faster than this ...
GATE_HALF = 50           # ... somewhere within 1 s either side

torch.set_num_threads(3)  # leave one core for the app itself


class StepNet(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        c = channels
        self.net = nn.Sequential(
            nn.Conv1d(6, c, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(c, c, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(c, c, 9, padding=4), nn.ReLU(),
            nn.Conv1d(c, c, 9, padding=4), nn.ReLU(),
            nn.Upsample(scale_factor=4),
            nn.Conv1d(c, 8, 5, padding=2), nn.ReLU(),
            nn.Conv1d(8, 1, 1), nn.Softplus(),
        )
        # Start near a realistic step rate (softplus(-4) ~ 0.02 steps/sample,
        # about 1 step/s). The default start predicts ~35 steps/s, and the huge
        # first gradients switch every unit off for good.
        nn.init.constant_(self.net[-2].bias, -4.0)

    def forward(self, x):  # x: (batch, 6, length), length divisible by 4
        return self.net(x).squeeze(1)


def moving(data: np.ndarray) -> np.ndarray:
    """1 where the ankle is rotating (a step is possible), else 0. A step
    always swings the ankle (>220 deg/s in the recordings, vs ~7 standing), but
    the network has only seen stillness with the sensor upright on the ankle
    and drifts to ~13 false steps/min lying flat; this rules that out."""
    gyro = np.pad(np.linalg.norm(data[:, 3:6], axis=1), GATE_HALF, mode="edge")
    return (sliding_window_view(gyro, 2 * GATE_HALF + 1).max(axis=1) > MOTION_GATE).astype(float)


def tap_density(n_samples: int, taps) -> np.ndarray:
    """Target signal: one unit-area Gaussian per tap."""
    t = np.arange(n_samples)
    out = np.zeros(n_samples)
    for tap in taps:
        g = np.exp(-0.5 * ((t - tap) / TAP_SIGMA) ** 2)
        out += g / g.sum()
    return out


class StepCounter:
    """The trained network plus everything needed to use it."""

    def __init__(self, net: StepNet, mean: np.ndarray, std: np.ndarray, report: dict):
        self.net = net.eval()
        self.mean, self.std = mean, std
        self.report = report

    def density(self, data: np.ndarray) -> np.ndarray:
        """Per-sample step density (both feet) for an (n, 6) array of any length."""
        n = len(data)
        pad = (-n) % 4
        x = (np.vstack([data, np.repeat(data[-1:], pad, axis=0)]) - self.mean) / self.std
        with torch.no_grad():
            out = self.net(torch.tensor(x.T[None], dtype=torch.float32))[0].numpy()
        return out[:n] * moving(data) * STEPS_PER_TAP

    def count(self, data: np.ndarray) -> float:
        return float(self.density(data).sum()) if len(data) >= 8 else 0.0

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "mean": self.mean, "std": self.std,
                    "report": self.report}, path)

    @classmethod
    def load(cls, path) -> "StepCounter":
        ck = torch.load(path, weights_only=False)
        net = StepNet()
        net.load_state_dict(ck["state"])
        return cls(net, ck["mean"], ck["std"], ck["report"])


# ---------- simple baseline: peak detector ----------

def _peaks(data: np.ndarray, threshold: float, min_gap: int) -> int:
    """Count peaks of smoothed rotation speed (one per sensor-foot swing) above
    a threshold, at least min_gap apart."""
    signal = np.convolve(np.linalg.norm(data[:, 3:], axis=1), np.ones(5) / 5, mode="same")
    is_peak = (signal[1:-1] > signal[:-2]) & (signal[1:-1] >= signal[2:]) & (signal[1:-1] > threshold)
    count, last = 0, -min_gap
    for i in np.flatnonzero(is_peak) + 1:
        if i - last >= min_gap:
            count, last = count + 1, i
    return count


def fit_baseline(walks, negatives) -> dict:
    """Grid-search the peak detector's settings on the training data."""
    all_gyro = np.concatenate([np.linalg.norm(d[:, 3:], axis=1) for d, _ in walks])
    best = None
    for threshold in np.percentile(all_gyro, np.arange(40, 96, 5)):
        for min_gap in (10, 15, 20, 25, 30, 40):
            err = sum(abs(_peaks(d, threshold, min_gap) - len(taps)) for d, taps in walks)
            err += sum(_peaks(d, threshold, min_gap) for d in negatives)
            if best is None or err < best[0]:
                best = (err, float(threshold), min_gap)
    _, threshold, min_gap = best
    return {"threshold": threshold, "min_gap": min_gap}


def baseline_count(data: np.ndarray, params: dict) -> int:
    return _peaks(data, params["threshold"], params["min_gap"]) * STEPS_PER_TAP


# ---------- training ----------

def _split(data: np.ndarray, taps=None):
    """First 80% for training, last 20% held out."""
    cut = int(len(data) * (1 - VAL_FRACTION))
    if taps is None:
        return data[:cut], data[cut:]
    taps = np.asarray(taps)
    return (data[:cut], taps[taps < cut]), (data[cut:], taps[taps >= cut] - cut)


def train(step_recordings, negative_recordings, progress=None) -> StepCounter:
    """step_recordings: list of ((n, 6) array, tap sample indices).
    negative_recordings: list of (n, 6) arrays that contain no steps."""
    started = time.time()
    train_walks, val_walks = zip(*[_split(d, t) for d, t in step_recordings])
    train_neg, val_neg = zip(*[_split(d) for d in negative_recordings]) if negative_recordings else ((), ())
    train_walks = [(d, t) for d, t in train_walks if len(d) >= CROP]
    train_neg = [d for d in train_neg if len(d) >= CROP]
    if not train_walks:
        raise ValueError("Step recordings are too short; record at least 10 s of tapped walking.")

    everything = np.concatenate([d for d, _ in train_walks] + list(train_neg))
    mean, std = everything.mean(axis=0), everything.std(axis=0) + 1e-6
    walk_x = [((d - mean) / std, tap_density(len(d), t)) for d, t in train_walks]
    neg_x = [((d - mean) / std, np.zeros(len(d))) for d in train_neg]
    walk_weights = np.array([len(d) for d, _ in walk_x], dtype=float)
    neg_weights = np.array([len(d) for d, _ in neg_x], dtype=float)

    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    def batch():
        xs, ys = [], []
        for _ in range(BATCH):
            if neg_x and rng.random() < NEGATIVE_SHARE:
                d, y = neg_x[rng.choice(len(neg_x), p=neg_weights / neg_weights.sum())]
            else:
                d, y = walk_x[rng.choice(len(walk_x), p=walk_weights / walk_weights.sum())]
            s = rng.integers(0, len(d) - CROP + 1)
            gain = rng.uniform(0.9, 1.1)   # small amplitude jitter so it doesn't memorise exact levels
            xs.append(d[s:s + CROP].T * gain)
            ys.append(y[s:s + CROP])
        return torch.tensor(np.array(xs), dtype=torch.float32), torch.tensor(np.array(ys), dtype=torch.float32)

    net = StepNet()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERATIONS)
    for it in range(1, ITERATIONS + 1):
        x, y = batch()
        pred = net(x)[:, EDGE:-EDGE]
        y = y[:, EDGE:-EDGE]
        # compare step counts in short bins (tolerant of tap timing) and over the whole crop
        pb = pred.reshape(BATCH, -1, BIN).sum(dim=2)
        yb = y.reshape(BATCH, -1, BIN).sum(dim=2)
        loss = ((pb - yb) ** 2).mean() + 0.1 * ((pred.sum(1) - y.sum(1)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if progress and (it % 25 == 0 or it == ITERATIONS):
            progress(it / ITERATIONS, loss.item())

    counter = StepCounter(net, mean, std, {})
    counter.report = evaluate(counter, train_walks, train_neg, val_walks, val_neg)
    counter.report["train_seconds"] = round(time.time() - started, 1)
    return counter


def evaluate(counter: StepCounter, train_walks, train_neg, val_walks, val_neg) -> dict:
    """Count error on the held-out last 20% of each recording, for the
    network and for the peak-detector baseline."""
    baseline = fit_baseline(train_walks, train_neg)
    rows = []
    for d, taps in val_walks:
        if len(d) >= 8:
            rows.append({"true": int(len(taps)) * STEPS_PER_TAP, "net": counter.count(d), "baseline": baseline_count(d, baseline),
                         "seconds": round(len(d) / SAMPLE_RATE_HZ, 1)})
    true = sum(r["true"] for r in rows)
    neg_minutes = sum(len(d) for d in val_neg) / SAMPLE_RATE_HZ / 60

    def error(key):
        return sum(abs(r[key] - r["true"]) for r in rows) / true if true else None

    def false_per_min(fn):
        return sum(fn(d) for d in val_neg if len(d) >= 8) / neg_minutes if neg_minutes else None

    return {
        "trained": True,
        "held_out_steps": true,
        "held_out_segments": rows,
        "net_error": error("net"),
        "baseline_error": error("baseline"),
        "net_false_per_min": false_per_min(counter.count),
        "baseline_false_per_min": false_per_min(lambda d: baseline_count(d, baseline)),
        "baseline": baseline,
        "train_steps": int(sum(len(t) for _, t in train_walks)) * STEPS_PER_TAP,
    }


# ---------- test runs (uncertainty) ----------

# two-sided 95% Student-t critical values by degrees of freedom; 1.96 beyond 30
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26,
       10: 2.23, 12: 2.18, 15: 2.13, 20: 2.09, 25: 2.06, 30: 2.04}


def t95(df: int) -> float:
    return T95[max(k for k in T95 if k <= df)] if df <= 30 else 1.96


def summarize(errors) -> dict | None:
    """Mean, spread and 95% confidence interval of the mean for a list of errors."""
    e = np.asarray(errors, dtype=float)
    if len(e) == 0:
        return None
    sd = float(e.std(ddof=1)) if len(e) > 1 else None
    half = t95(len(e) - 1) * sd / np.sqrt(len(e)) if sd is not None else None
    return {"n": len(e), "mean": float(e.mean()), "sd": sd, "rms": float(np.sqrt((e ** 2).mean())),
            "ci95": [float(e.mean() - half), float(e.mean() + half)] if half is not None else None}


def score_step_test(counter: StepCounter, data: np.ndarray, taps, baseline: dict | None) -> dict:
    """Compare the model's count with the tapped count for one test run, as a
    whole and in 10 s pieces (the pieces show how much the error varies)."""
    taps = np.asarray(taps)
    density = counter.density(data)
    true = len(taps) * STEPS_PER_TAP
    pred = float(density.sum())
    seg = SEGMENT_SECONDS * SAMPLE_RATE_HZ
    pieces = [float(density[s:s + seg].sum()) - STEPS_PER_TAP * int(((taps >= s) & (taps < s + seg)).sum())
              for s in range(0, len(data) - seg + 1, seg)]
    return {"true": true, "predicted": pred, "error": pred - true,
            "error_pct": (pred - true) / true if true else None,
            "baseline": baseline_count(data, baseline) if baseline else None,
            "segment_errors": pieces}


# ---------- distance ----------

def fit_step_length(walks) -> dict:
    """walks: list of dicts with meters, steps, seconds. Step length grows with
    cadence, so with walks at different paces fit length = a + b * cadence."""
    walks = [w for w in walks if w["steps"] > 5]
    if not walks:
        return {"calibrated": False}
    lengths = np.array([w["meters"] / w["steps"] for w in walks])
    cadence = np.array([w["steps"] / w["seconds"] for w in walks])
    if len(walks) >= 2 and np.ptp(cadence) >= 0.15:
        b, a = np.polyfit(cadence, lengths, 1)
        if b > 0:   # only trust a fit where faster walking means longer steps
            return {"calibrated": True, "a": float(a), "b": float(b), "min": float(lengths.min() * 0.8),
                    "max": float(lengths.max() * 1.2), "fit": "linear"}
    m = float(np.median(lengths))
    return {"calibrated": True, "a": m, "b": 0.0, "min": m, "max": m, "fit": "constant"}


def step_length(cal: dict, cadence: float) -> float:
    """Metres per step at a given cadence (steps/second)."""
    if not cal.get("calibrated"):
        return 0.0
    return float(np.clip(cal["a"] + cal["b"] * cadence, cal["min"], cal["max"]))


def predict_distance(counter: StepCounter, cal: dict, data: np.ndarray) -> tuple[float, float]:
    """(steps, metres) for a whole walk, using its average cadence."""
    steps = counter.count(data)
    cadence = steps / (len(data) / SAMPLE_RATE_HZ)
    return steps, steps * step_length(cal, cadence)
