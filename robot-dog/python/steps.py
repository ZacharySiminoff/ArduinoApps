"""Step runners: one per plan skill, all with the same non-blocking contract.

    step.start(world, now)
    fwd, turn = step.tick(world, now)     # never sleeps, never blocks
    step.cancel(reason, world, now)
    step.done / step.ok / step.reason / step.data

World is a snapshot the scheduler builds every tick (see World below).
Report steps publish through the `publish(topic, text)` callback, which must
only enqueue (paho's publish is non-blocking).
Pure Python: tested off-board.
"""
from dataclasses import dataclass

from spin import Spin
from visual import Approach, Find, Follow, VisionObs, VisualConfig


@dataclass
class World:
    yaw: float = None            # continuous, deg, left +
    rate: float = None
    imu_ok: bool = False
    obs: VisionObs = None
    vision_stale_s: float = 1.2
    cfg: VisualConfig = None     # visual skill settings (standoff etc.)


class Step:
    motion = False

    def __init__(self, args):
        self.args = args
        self.done = False
        self.ok = False
        self.reason = None
        self.data = None
        self.started_at = None

    @property
    def name(self):
        return self.args["skill"]

    def start(self, world, now):
        self.started_at = now

    def tick(self, world, now):
        return 0.0, 0.0

    def cancel(self, reason, world, now):
        if not self.done:
            self._finish(False, reason)

    def _finish(self, ok, reason=None, data=None):
        self.done, self.ok, self.reason, self.data = True, ok, reason, data

    def progress(self):
        return {"skill": self.name, "done": self.done, "ok": self.ok, "reason": self.reason}


class SpinStep(Step):
    motion = True

    def start(self, world, now):
        super().start(world, now)
        if not world.imu_ok:
            return self._finish(False, "imu_invalid")
        self.inner = Spin(self.args["direction"], self.args["turns"], world.yaw, now)

    def tick(self, world, now):
        turn = self.inner.update(world.yaw, world.rate, now, imu_ok=world.imu_ok)
        if self.inner.done:
            p = self.inner.progress(self.inner.final_yaw)
            self._finish(self.inner.ok, self.inner.reason,
                         {"turned_deg": None if p["turned_deg"] is None else round(p["turned_deg"], 1)})
            return 0.0, 0.0
        return 0.0, turn

    def cancel(self, reason, world, now):
        if not self.done and hasattr(self, "inner"):
            self.inner.cancel(reason, world.yaw, now)
        super().cancel(reason, world, now)

    def progress(self):
        p = super().progress()
        if hasattr(self, "inner"):
            p.update(self.inner.progress(None))
            p["skill"] = "spin"
        return p


class _VisualStep(Step):
    motion = True

    def _make(self, world, now):
        raise NotImplementedError

    def start(self, world, now):
        super().start(world, now)
        if not world.imu_ok:
            return self._finish(False, "imu_invalid")
        self.inner = self._make(world, now)

    def tick(self, world, now):
        fwd, turn = self.inner.update(now, world.yaw, world.rate, world.imu_ok, world.obs)
        if self.inner.done:
            self._finish(self.inner.ok, self.inner.reason, dict(self.inner.info))
            return 0.0, 0.0
        return fwd, turn

    def cancel(self, reason, world, now):
        if not self.done and hasattr(self, "inner"):
            self.inner.cancel(reason, now)
        super().cancel(reason, world, now)

    def progress(self):
        p = super().progress()
        if hasattr(self, "inner"):
            p.update(self.inner.progress())
        return p


class FindStep(_VisualStep):
    def _make(self, world, now):
        return Find(now, world.yaw, world.cfg)


class ApproachStep(_VisualStep):
    def _make(self, world, now):
        return Approach(now, world.cfg)


class FollowStep(_VisualStep):
    def _make(self, world, now):
        return Follow(self.args["seconds"], now, world.cfg)


class StayStep(Step):
    def tick(self, world, now):
        if now - self.started_at >= self.args["seconds"]:
            self._finish(True)
        return 0.0, 0.0

    def progress(self):
        p = super().progress()
        if self.started_at is not None and not self.done:
            p["remaining_s"] = round(self.args["seconds"], 1)
        return p


class _ReportStep(Step):
    def __init__(self, args, publish, default_topic):
        super().__init__(args)
        self.publish = publish
        self.topic = args.get("topic") or default_topic

    def text(self, world, now):
        """Return (ok, text_or_reason)."""
        raise NotImplementedError

    def tick(self, world, now):
        ok, text = self.text(world, now)
        if not ok:
            self._finish(False, text)
            return 0.0, 0.0
        try:
            self.publish(self.topic, text)
        except Exception as e:  # noqa: BLE001  (transport failure must be reported, not hidden)
            self._finish(False, f"publish_failed: {e}")
            return 0.0, 0.0
        self._finish(True, None, {"topic": self.topic, "message": text})
        return 0.0, 0.0


class ReportStep(_ReportStep):
    def text(self, world, now):
        return True, self.args["message"]


class ReportYawStep(_ReportStep):
    def text(self, world, now):
        if not world.imu_ok or world.yaw is None:
            return False, "imu_unavailable"
        y = world.yaw
        wrapped = (y + 180.0) % 360.0 - 180.0
        return True, (f"yaw {wrapped:.1f} deg (relative to start, left positive); "
                      f"total turned {y:.1f} deg")


class ReportSeenStep(_ReportStep):
    WAIT_S = 3.0   # camera may have just resumed (paused during planning)

    def tick(self, world, now):
        obs = world.obs
        fresh = obs is not None and now - obs.captured_at <= world.vision_stale_s \
            and obs.captured_at >= self.started_at - 0.5
        if not fresh and now - self.started_at < self.WAIT_S:
            return 0.0, 0.0
        return super().tick(world, now)

    def text(self, world, now):
        obs = world.obs
        if obs is None or now - obs.captured_at > world.vision_stale_s:
            return False, "vision_unavailable"
        if not obs.labels:
            return True, "I don't see anything I recognize right now."
        counts = {}
        for label in obs.labels:
            counts[label] = counts.get(label, 0) + 1
        parts = [f"{n} {lab}{'s' if n > 1 and not lab.endswith('s') else ''}" if n > 1 else f"a {lab}"
                 for lab, n in sorted(counts.items())]
        return True, "I see " + ", ".join(parts) + "."


class DisplayStep(Step):
    """Show text on the LED matrix; done once it has finished showing."""

    def __init__(self, args, display):
        super().__init__(args)
        self.display = display
        self.until = None

    def start(self, world, now):
        super().start(world, now)
        self.until = self.display(self.args["text"], now)

    def tick(self, world, now):
        if now >= self.until:
            self._finish(True, None, {"text": self.args["text"]})
        return 0.0, 0.0


def make_step(args, publish, default_topic, display=None):
    k = args["skill"]
    if k == "display":
        return DisplayStep(args, display or (lambda text, now: now))
    if k == "spin":
        return SpinStep(args)
    if k == "find":
        return FindStep(args)
    if k == "approach":
        return ApproachStep(args)
    if k == "follow":
        return FollowStep(args)
    if k == "stay":
        return StayStep(args)
    if k == "report":
        return ReportStep(args, publish, default_topic)
    if k == "report_yaw":
        return ReportYawStep(args, publish, default_topic)
    if k == "report_seen":
        return ReportSeenStep(args, publish, default_topic)
    raise ValueError(f"no runner for {k}")
