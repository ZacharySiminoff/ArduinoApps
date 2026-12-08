"""Off-board tests for spin.py:  python3 -m pytest robot-dog/tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from spin import Spin, SpinConfig  # noqa: E402

DT = 0.05


def simulate(spin, yaw=0.0, gain_dps=400.0, friction=0.2, lag=0.3, steps=2000, stale_at=None):
    """Crude plant: rate approaches gain*(|turn|-friction) with first-order lag."""
    rate, t = 0.0, 0.0
    for i in range(steps):
        ok = stale_at is None or i < stale_at
        turn = spin.update(yaw, rate, t, imu_ok=ok)
        if spin.done:
            return yaw
        drive = max(0.0, abs(turn) - friction) * (1 if turn >= 0 else -1)
        rate += (gain_dps * drive - rate) * min(1.0, DT / lag)
        yaw += rate * DT
        t += DT
    return yaw


@pytest.mark.parametrize("direction,turns", [("left", 1), ("right", 1), ("left", 2), ("right", 2)])
def test_spin_reaches_target(direction, turns):
    s = Spin(direction, turns, start_yaw=10.0, now=0.0)
    simulate(s, yaw=10.0)
    assert s.ok, s.reason
    assert abs(s.target_yaw - s.final_yaw) < s.cfg.tol_deg


def test_sign():
    assert Spin("left", 1, 0.0, 0.0).update(0.0, 0.0, 0.0) > 0
    assert Spin("right", 1, 0.0, 0.0).update(0.0, 0.0, 0.0) < 0


def test_continuous_yaw_across_wrap():
    # start at 179 deg: a left turn must aim for 539, not wrap
    s = Spin("left", 1, 179.0, 0.0)
    assert s.target_yaw == pytest.approx(539.0)
    simulate(s, yaw=179.0)
    assert s.ok


def test_stalled_wheels_time_out():
    s = Spin("left", 1, 0.0, 0.0)
    simulate(s, friction=1.0)   # motors never overcome friction
    assert not s.ok and s.reason == "timeout"


def test_stale_imu_fails_immediately():
    s = Spin("left", 1, 0.0, 0.0)
    simulate(s, stale_at=5)
    assert not s.ok and s.reason == "imu_invalid"
    assert s.update(0.0, 0.0, 1.0) == 0.0


def test_nan_yaw_fails():
    s = Spin("left", 1, 0.0, 0.0)
    assert s.update(float("nan"), 0.0, 0.0) == 0.0
    assert s.reason == "imu_invalid"


def test_cancel_outputs_zero():
    s = Spin("right", 2, 0.0, 0.0)
    assert s.update(0.0, 0.0, 0.0) != 0.0
    s.cancel("stop")
    assert s.done and s.reason == "stop"
    assert s.update(-100.0, -50.0, 0.1) == 0.0


def test_output_bounded():
    cfg = SpinConfig()
    s = Spin("left", 2, 0.0, 0.0, cfg)
    for yaw in (0, 100, 300, 600, 700):
        assert abs(s.update(float(yaw), 0.0, 0.0)) <= cfg.max_turn


@pytest.mark.parametrize("bad", [0, -1, 3, 500])
def test_rejects_bad_turns(bad):
    with pytest.raises(ValueError):
        Spin("left", bad, 0.0, 0.0)
