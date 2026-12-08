"""Scheduler + steps with fake world, fake publisher:  python -m pytest robot-dog/tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from scheduler import Scheduler  # noqa: E402
from steps import World  # noqa: E402
from visual import VisionObs, VisualConfig  # noqa: E402

DT = 0.05


class Fake:
    def __init__(self):
        self.published = []   # (topic, text)
        self.events = []
        self.s = Scheduler(lambda t, m: self.published.append((t, m)), self.events.append,
                           "ME193/q/Zachary/response")
        self.world = World(yaw=0.0, rate=0.0, imu_ok=True, cfg=VisualConfig())
        self.t = 0.0
        self.motion = []

    def run(self, steps, armed=True, seconds=30, spin_rate=200.0):
        cid = self.s.new_id()
        ok = self.s.start(cid, "test", steps, self.world, self.t, armed)
        while ok and self.s.cmd is not None and self.t < seconds:
            fwd, turn = self.s.tick(self.world, self.t, armed)
            self.motion.append((fwd, turn))
            self.world.rate = spin_rate * turn      # crude: rate proportional to turn effort
            self.world.yaw += self.world.rate * DT
            self.t += DT
        return [e["result"] for e in self.events]


def test_report_after_success_on_requested_topic():
    f = Fake()
    res = f.run([{"skill": "spin", "direction": "left", "turns": 1},
                 {"skill": "report", "message": "I am done!", "topic": "fred"}])
    assert res[0] == "accepted" and res[-1] == "succeeded"
    assert f.published == [("fred", "I am done!")]


def test_failed_step_halts_and_skips_done_message():
    f = Fake()
    f.world.imu_ok = False
    res = f.run([{"skill": "spin", "direction": "left", "turns": 1},
                 {"skill": "report", "message": "I am done!", "topic": "fred"}])
    assert res[-1] == "failed"
    assert f.events[-1]["reason"] == "imu_invalid" and f.events[-1]["completed_steps"] == 0
    assert f.published == []
    assert all(m == (0.0, 0.0) for m in f.motion)


def test_motion_rejected_when_disarmed_but_report_allowed():
    f = Fake()
    assert f.run([{"skill": "spin", "direction": "left", "turns": 1}], armed=False) == ["rejected"]
    f2 = Fake()
    assert f2.run([{"skill": "report", "message": "hello"}], armed=False)[-1] == "succeeded"
    assert f2.published == [("ME193/q/Zachary/response", "hello")]


def test_busy_rejects_second_command():
    f = Fake()
    f.s.start("1", "a", [{"skill": "stay", "seconds": 5}], f.world, 0.0, True)
    assert not f.s.start("2", "b", [{"skill": "stay", "seconds": 1}], f.world, 0.0, True)
    assert f.events[-1]["result"] == "rejected" and f.events[-1]["reason"] == "busy"


def test_cancel_zeroes_and_reports():
    f = Fake()
    f.s.start("1", "spin", [{"skill": "spin", "direction": "right", "turns": 2}], f.world, 0.0, True)
    assert f.s.tick(f.world, 0.05, True) != (0.0, 0.0)
    f.s.cancel("stop", f.world, 0.1)
    assert f.events[-1]["result"] == "cancelled"
    assert f.s.tick(f.world, 0.15, True) == (0.0, 0.0) and not f.s.busy


def test_disarm_mid_motion_fails_plan():
    f = Fake()
    f.s.start("1", "spin", [{"skill": "spin", "direction": "left", "turns": 1}], f.world, 0.0, True)
    f.s.tick(f.world, 0.05, True)
    assert f.s.tick(f.world, 0.1, False) == (0.0, 0.0)
    assert f.events[-1]["result"] == "failed" and f.events[-1]["reason"] == "disarmed"


def test_report_yaw_uses_real_value():
    f = Fake()
    f.world.yaw = 725.0
    f.run([{"skill": "report_yaw", "topic": "fred"}])
    topic, text = f.published[0]
    assert topic == "fred" and "5.0" in text and "725.0" in text


def test_report_seen_needs_fresh_vision():
    f = Fake()
    f.run([{"skill": "report_seen"}])
    assert f.events[-1]["result"] == "failed" and f.events[-1]["reason"] == "vision_unavailable"
    f2 = Fake()
    f2.world.obs = VisionObs(0.5, None, False, 0.0, ("person", "chair", "person"))
    f2.run([{"skill": "report_seen"}])
    assert f2.published[0][1] == "I see a chair, 2 persons."


def test_stay_is_stationary_for_duration():
    f = Fake()
    f.run([{"skill": "stay", "seconds": 2}])
    assert f.events[-1]["result"] == "succeeded"
    assert all(m == (0.0, 0.0) for m in f.motion) and 1.9 <= f.t <= 2.2


def test_publish_failure_is_reported_not_hidden():
    events = []

    def boom(t, m):
        raise RuntimeError("not connected")
    s = Scheduler(boom, events.append, "resp")
    w = World(yaw=0.0, rate=0.0, imu_ok=True)
    s.start("1", "x", [{"skill": "report", "message": "hi"}], w, 0.0, True)
    s.tick(w, 0.05, True)
    assert events[-1]["result"] == "failed" and "publish_failed" in events[-1]["reason"]
