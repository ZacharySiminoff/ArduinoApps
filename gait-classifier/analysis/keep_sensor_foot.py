"""Turn a step recording tapped for BOTH feet into one tapped for the sensor foot only.

The step counter now learns sensor-foot strikes and doubles them. Recordings
made earlier have a tap for every foot. In the 0.2-0.5 s before the sensor
foot lands, that ankle is swinging (fast rotation); before the other foot
lands, it is planted (slow). Each tap is compared with its two neighbours, so
slow drifts in tap timing don't matter, and the faster-swinging taps are kept.

Usage (on the board, inside the app):
    python keep_sensor_foot.py data/steps/steps_X.csv [...]
The original is kept next to it as steps_X.csv.bothfeet.
"""
import sys
from pathlib import Path

import numpy as np

BEFORE = (-25, -10)   # samples before the tap where the swing is measured


def sensor_foot(data: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Boolean mask over taps: True where the sensor foot landed."""
    gyro = np.linalg.norm(data[:, 3:6], axis=1)
    swing = np.array([gyro[max(0, t + BEFORE[0]):max(1, t + BEFORE[1])].mean() for t in taps])
    padded = np.r_[swing[1], swing, swing[-2]]
    neighbours = (padded[:-2] + padded[2:]) / 2
    return swing > neighbours


def convert(path: Path):
    lines = path.read_text().splitlines()
    d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    taps = np.repeat(np.arange(len(d)), d[:, 6].astype(int))
    keep = sensor_foot(d, taps)
    out = d.copy()
    out[:, 6] = 0
    np.add.at(out[:, 6], taps[keep], 1)
    path.rename(path.with_name(path.name + ".bothfeet"))
    np.savetxt(path, out, delimiter=",", fmt="%.4f", header=lines[0], comments="")
    same = int(np.sum(keep[1:] == keep[:-1]))
    print(f"{path.name}: kept {keep.sum()} of {len(taps)} taps ({same} places where two taps in a row "
          "looked like the same foot, e.g. a missed tap)")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        convert(Path(arg))
