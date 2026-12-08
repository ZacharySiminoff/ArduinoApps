"""Off-board tests for visual.py (find / approach / follow) against a crude
simulated dog + person, with slow, delayed vision like the real board
(~2.2 Hz, ~450 ms old)."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from visual import Approach, Find, Follow, VisionObs, VisualConfig, bearing_deg  # noqa: E402

DT = 0.05
FRAME_PERIOD = 0.45
LATENCY = 0.45


class World:
    """Dog at origin-ish heading `yaw`; person at absolute bearing / distance."""

    def __init__(self, person_bearing=20.0, distance=2.0, visible=True, cfg=None):
        self.cfg = cfg or VisualConfig()
        self.yaw = 0.0
        self.rate = 0.0
        self.t = 0.0
        self.person_bearing = person_bearing   # deg, absolute (IMU frame), left +
        self.distance = distance               # m
        self.visible = visible
        self.history = []                      # (t, yaw)
        self.pending = []                      # frames being "detected"
        self.obs = None
        self.next_frame = 0.0
        self.max_forward = 0.0

    def height(self):
        return min(1.0, 1.2 / max(self.distance, 0.05))   # 1.5 m -> 0.8

    def frame(self):
        rel = self.person_bearing - self.yaw
        cx = 0.5 - rel / self.cfg.hfov_deg
        in_view = self.visible and 0.0 <= cx <= 1.0
        target = {"cx": cx, "height": self.height()} if in_view else None
        return VisionObs(self.t, target, False, self.yaw)

    def step(self, forward, turn, friction=0.3):
        self.max_forward = max(self.max_forward, forward)
        assert forward >= 0.0, "never reverse"
        eff = max(0.0, abs(turn) - friction) * math.copysign(1, turn) if turn else 0.0
        self.rate += (500 * eff - self.rate) * min(1.0, DT / 0.25)
        self.yaw += self.rate * DT
        speed = max(0.0, forward - 0.25) * 1.0     # m/s
        self.distance -= speed * DT
        self.t += DT
        if self.t >= self.next_frame:
            self.next_frame = self.t + FRAME_PERIOD
            self.pending.append((self.t + LATENCY, self.frame()))
        while self.pending and self.pending[0][0] <= self.t:
            self.obs = self.pending.pop(0)[1]


def run(skill, world, seconds=40, on_tick=None):
    while world.t < seconds and not skill.done:
        if on_tick:
            on_tick(world)
        fwd, turn = skill.update(world.t, world.yaw, world.rate, True, world.obs)
        world.step(fwd, turn)
    return skill


# ---- signs ----

def obs_at(cx, height=0.3, t=0.0, yaw=0.0):
    return VisionObs(t, {"cx": cx, "height": height}, False, yaw)


def test_bearing_sign():
    assert bearing_deg(0.8, 60) < 0    # right of center -> negative (rightward) yaw
    assert bearing_deg(0.2, 60) > 0
    assert bearing_deg(0.5, 60) == 0


def test_target_right_turns_right_and_left_turns_left():
    a = Approach(0.0)
    f, t = a.update(0.0, 0.0, 0.0, True, obs_at(0.95))
    assert t < 0 and f == 0.0          # large error: turn only, no forward
    a = Approach(0.0)
    f, t = a.update(0.0, 0.0, 0.0, True, obs_at(0.05))
    assert t > 0 and f == 0.0


def test_centered_far_drives_forward_centered_near_stops():
    a = Approach(0.0)
    for i in range(10):
        f, t = a.update(i * DT, 0.0, 0.0, True, obs_at(0.5, 0.3, t=i * DT))
    assert f > 0 and abs(t) < 0.05
    a = Approach(0.0)
    f, t = a.update(0.0, 0.0, 0.0, True, obs_at(0.5, 0.97))
    assert f == 0.0 and t == 0.0 and a.done and a.reason == "already_close"


def test_stale_vision_zero_then_fail():
    a = Approach(0.0)
    a.update(0.0, 0.0, 0.0, True, obs_at(0.5, 0.3))
    f, t = a.update(1.5, 0.0, 0.0, True, obs_at(0.5, 0.3, t=0.0))   # 1.5 s old
    assert (f, t) == (0.0, 0.0) and not a.done
    a.update(3.0, 0.0, 0.0, True, obs_at(0.5, 0.3, t=0.0))
    assert a.done and not a.ok and a.reason == "vision_stale"


def test_lost_target_zero_then_fail():
    a = Approach(0.0)
    a.update(0.0, 0.0, 0.0, True, obs_at(0.5, 0.3))
    for i in range(1, 60):
        t = i * DT
        f, turn = a.update(t, 0.0, 0.0, True, VisionObs(t, None, False, 0.0))
        assert (f, turn) == (0.0, 0.0)
        if a.done:
            break
    assert a.reason == "target_lost"


def test_ambiguous_fails_with_zero():
    a = Approach(0.0)
    f, t = a.update(0.0, 0.0, 0.0, True, VisionObs(0.0, {"cx": 0.5, "height": 0.3}, True, 0.0))
    assert (f, t) == (0.0, 0.0) and a.reason == "ambiguous_target"


def test_imu_invalid_fails():
    a = Approach(0.0)
    assert a.update(0.0, None, 0.0, False, obs_at(0.5)) == (0.0, 0.0)
    assert a.reason == "imu_invalid"


# ---- closed loop with slow delayed vision ----

@pytest.mark.parametrize("bearing", [-25.0, 0.0, 25.0])
def test_approach_reaches_standoff(bearing):
    w = World(person_bearing=bearing, distance=3.0)
    a = run(Approach(0.0), w)
    assert a.ok, (a.reason, a.progress())
    assert abs(w.person_bearing - w.yaw) < 12
    assert 1.2 < w.distance < 1.8          # desired_height 0.8 -> 1.5 m
    assert w.max_forward <= VisualConfig().fwd_max + 1e-9


def test_approach_no_overshoot_oscillation():
    w = World(person_bearing=25.0, distance=3.0)
    crossings = []
    last = [None]

    def watch(world):
        s = math.copysign(1, world.person_bearing - world.yaw)
        if last[0] is not None and s != last[0]:
            crossings.append(world.t)
        last[0] = s
    run(Approach(0.0), w, on_tick=watch)
    assert len(crossings) <= 3


def test_approach_times_out_if_wheels_dont_move():
    w = World(person_bearing=0.0, distance=3.0)
    w.step = lambda f, t, friction=0.3, _s=w.step: _s(min(f, 0.25), t, friction)  # never moves
    a = run(Approach(0.0), w)
    assert not a.ok and a.reason == "timeout"


def test_follow_runs_for_duration_and_stops():
    w = World(person_bearing=10.0, distance=2.5)
    f = run(Follow(5, 0.0), w)
    assert f.ok and abs(f.final_time - 5) < 0.1


def test_follow_tracks_moving_person():
    w = World(person_bearing=0.0, distance=1.5)

    def walk(world):
        world.person_bearing = 8.0 * world.t       # walks around the dog at 8 deg/s

    f = run(Follow(8, 0.0), w, on_tick=walk)
    assert f.ok, f.reason
    assert abs(w.person_bearing - w.yaw) < 20


def test_follow_fails_when_person_leaves():
    w = World(person_bearing=0.0, distance=2.0)

    def leave(world):
        if world.t > 2:
            world.visible = False

    f = run(Follow(15, 0.0), w, on_tick=leave)
    assert not f.ok and f.reason == "target_lost"


def test_follow_never_rejects_bad_seconds():
    for bad in (0, 16, -3):
        with pytest.raises(ValueError):
            Follow(bad, 0.0)


def test_find_turns_until_person_then_faces_them():
    w = World(person_bearing=100.0, distance=2.0)
    f = run(Find(0.0, 0.0), w)
    assert f.ok, (f.reason, f.progress())
    assert abs(w.person_bearing - w.yaw) < 8
    assert w.max_forward == 0.0


def test_find_no_person_fails_after_one_turn_without_forward():
    w = World(visible=False)
    f = run(Find(0.0, 0.0), w, seconds=60)
    assert not f.ok and f.reason in ("target_not_found", "timeout")
    assert w.max_forward == 0.0
    assert w.yaw < 400


def test_find_camera_dead_fails():
    f = Find(0.0, 0.0)
    for i in range(100):
        f.update(i * DT, 0.0, 0.0, True, None)
    assert f.done and f.reason == "vision_stale"
