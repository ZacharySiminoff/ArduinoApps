"""Camera-guided skills: find, approach, follow. Pure Python, testable off-board.

Vision is slow (~2 Hz, ~450 ms old), so we don't steer straight from the image.
Each detection is turned into a *heading target*:

    target_yaw = yaw_at_capture + bearing,   bearing = -(cx - 0.5) * hfov

(yaw left positive, cx right positive), and the IMU heading loop steers to it
at the control rate (20 Hz). Between frames the dog keeps turning toward where
the person *was*, measured in the IMU frame, which doesn't move when the dog
turns, so old frames don't cause overshoot the way image-space control would.

Every skill: update(now, yaw, rate, imu_ok, obs) -> (forward, turn)
  forward: 0..1 normalized effort (never negative: we never reverse blindly)
  turn:    -1..1, positive = turn left
main.py mixes: left = forward - turn, right = forward + turn.

obs is the latest VisionObs (or None). Any stale/missing data -> zero output.
"""
from dataclasses import dataclass


@dataclass
class VisionObs:
    captured_at: float            # monotonic time of the frame
    target: dict = None           # tracker target (cx, height, ...) or None
    ambiguous: bool = False
    yaw_at_capture: float = None  # IMU yaw when the frame was taken (None if unknown)
    labels: tuple = ()            # every label detected in this frame (with confidence)


@dataclass
class VisualConfig:
    hfov_deg: float = 60.0        # camera horizontal field of view (approximate)
    # heading loop (same idea as spin)
    kp: float = 0.012
    kd: float = 0.002
    turn_max: float = 0.5
    min_turn: float = 0.40        # least turn effort that moves the dog in place
    align_tol_deg: float = 6.0    # "facing the target"
    rate_tol_dps: float = 15.0
    # driving
    drive_align_deg: float = 12.0 # only drive forward when heading error is below this
    kp_steer: float = 0.01        # steering while moving forward
    steer_max: float = 0.25
    desired_height: float = 0.80  # stop when the person's box is this tall (fraction of frame)
    height_deadband: float = 0.05
    too_close_height: float = 0.95
    fwd_min: float = 0.35         # least forward effort that moves the dog
    fwd_max: float = 0.50
    kp_forward: float = 1.0
    fwd_slew_per_s: float = 1.5   # forward effort ramps up at most this fast
    # data health
    stale_s: float = 1.2          # vision older than this -> stop (frames are ~0.45 s apart
                                  # and ~0.45 s old on arrival, so ~0.9 s is normal worst case)
    lost_fail_s: float = 2.0      # no target / stale vision this long -> fail
    arrive_frames: int = 2        # fresh frames in a row at standoff to succeed
    approach_timeout_s: float = 15.0
    # find
    find_step_deg: float = 30.0
    find_pause_s: float = 1.2     # look this long at each stop (needs a frame taken after stopping)
    find_max_deg: float = 360.0
    find_timeout_s: float = 30.0


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def bearing_deg(cx, hfov):
    """Target angle relative to where the camera pointed, left positive."""
    return -(cx - 0.5) * hfov


class VisualSkill:
    name = "visual"

    def __init__(self, now, cfg=None):
        self.cfg = cfg or VisualConfig()
        self.start_time = now
        self.done = False
        self.ok = False
        self.reason = None
        self.final_time = None
        self.heading_target = None
        self.forward = 0.0
        self.last_fresh = now        # last time we had a fresh frame with the target
        self.last_any_frame = now    # last time we had any fresh frame
        self.phase = "start"
        self.info = {}

    def _finish(self, ok, reason, now):
        self.done, self.ok, self.reason, self.final_time = True, ok, reason, now
        self.forward = 0.0
        return 0.0, 0.0

    def cancel(self, reason="cancelled", now=None):
        if not self.done:
            self._finish(False, reason, now)

    def _turn_to(self, yaw, rate, moving):
        """Heading loop toward self.heading_target."""
        c = self.cfg
        err = self.heading_target - yaw
        if moving:
            return clamp(c.kp_steer * err, -c.steer_max, c.steer_max)
        if abs(err) < c.align_tol_deg:
            return 0.0
        t = c.kp * err - c.kd * rate
        if t * err < 0:
            return 0.0
        mag = clamp(abs(t), c.min_turn, c.turn_max)
        return mag if err > 0 else -mag

    def _aligned(self, yaw, rate):
        return (self.heading_target is not None
                and abs(self.heading_target - yaw) < self.cfg.align_tol_deg
                and abs(rate) < self.cfg.rate_tol_dps)

    def _slew(self, want, dt):
        if want <= self.forward:
            self.forward = want                     # slowing down / stopping is immediate
        else:
            self.forward = min(want, self.forward + self.cfg.fwd_slew_per_s * dt)
        return self.forward

    def progress(self):
        return {"skill": self.name, "phase": self.phase, "done": self.done, "ok": self.ok,
                "reason": self.reason, **self.info,
                "duration_s": None if self.final_time is None else self.final_time - self.start_time}


class _Tracking(VisualSkill):
    """Shared approach / follow logic."""
    name = "tracking"

    def __init__(self, now, cfg=None):
        super().__init__(now, cfg)
        self.last_obs_time = None
        self.arrived_frames = 0
        self.last_tick = now
        self.height = None
        self.first_frame = True

    def _on_arrived_frame(self, now):
        return None   # subclasses may finish

    def _check_timeout(self, now):
        return None

    def update(self, now, yaw, rate, imu_ok, obs):
        if self.done:
            return 0.0, 0.0
        c = self.cfg
        dt = max(0.0, now - self.last_tick)
        self.last_tick = now
        if not imu_ok or yaw is None or yaw != yaw:
            return self._finish(False, "imu_invalid", now)
        r = self._check_timeout(now)
        if r:
            return r

        fresh = obs is not None and now - obs.captured_at <= c.stale_s
        if fresh:
            self.last_any_frame = now
        if fresh and obs.ambiguous:
            return self._finish(False, "ambiguous_target", now)
        if not fresh or obs.target is None or obs.yaw_at_capture is None:
            # nothing trustworthy to act on: stand still
            self.forward = 0.0
            self.phase = "waiting" if fresh else "vision_stale"
            if now - self.last_fresh > c.lost_fail_s:
                camera_ok = now - self.last_any_frame < c.lost_fail_s / 2
                return self._finish(False, "target_lost" if camera_ok else "vision_stale", now)
            return 0.0, 0.0

        self.last_fresh = now
        new_frame = obs.captured_at != self.last_obs_time
        if new_frame:
            self.last_obs_time = obs.captured_at
            t = obs.target
            self.heading_target = obs.yaw_at_capture + bearing_deg(t["cx"], c.hfov_deg)
            self.height = t["height"]
            self.info = {"height": round(self.height, 3),
                         "bearing_deg": round(bearing_deg(t["cx"], c.hfov_deg), 1)}
            if self.first_frame:
                self.first_frame = False
                if self.height >= c.too_close_height:
                    r = self._already_close(now)
                    if r:
                        return r

        err = self.heading_target - yaw
        self.info["heading_err_deg"] = round(err, 1)
        e_h = c.desired_height - self.height
        at_standoff = e_h <= c.height_deadband or self.height >= c.too_close_height

        if new_frame:
            if at_standoff and abs(err) < c.drive_align_deg:
                self.arrived_frames += 1
            else:
                self.arrived_frames = 0
            if self.arrived_frames >= c.arrive_frames:
                r = self._on_arrived_frame(now)
                if r:
                    return r

        if abs(err) > c.drive_align_deg or at_standoff:
            self.phase = "turning" if abs(err) > c.align_tol_deg else "holding"
            self.forward = 0.0
            return 0.0, self._turn_to(yaw, rate, moving=False)

        self.phase = "approaching"
        want = clamp(c.fwd_min + c.kp_forward * e_h, 0.0, c.fwd_max)
        fwd = self._slew(want, dt)
        return fwd, self._turn_to(yaw, rate, moving=fwd > 0)


class Approach(_Tracking):
    """Turn to the locked person and drive until their box reaches desired_height."""
    name = "approach"

    def _check_timeout(self, now):
        if now - self.start_time > self.cfg.approach_timeout_s:
            return self._finish(False, "timeout", now)

    def _already_close(self, now):
        return self._finish(True, "already_close", now)

    def _on_arrived_frame(self, now):
        return self._finish(True, None, now)


class Follow(_Tracking):
    """Keep facing the person and hold standoff for `seconds`, then stop."""
    name = "follow"

    def __init__(self, seconds, now, cfg=None):
        if not (1 <= seconds <= 15):
            raise ValueError("follow seconds must be 1..15")
        super().__init__(now, cfg)
        self.seconds = seconds

    def _check_timeout(self, now):
        if now - self.start_time >= self.seconds:
            return self._finish(True, None, now)

    def _already_close(self, now):
        return None   # keep turning to face them, just don't drive


class Find(VisualSkill):
    """Turn in place in find_step_deg steps (left), pausing to look, until a
    person is locked; then turn to face them. No forward motion ever."""
    name = "find"

    def __init__(self, now, start_yaw, cfg=None):
        super().__init__(now, cfg)
        self.start_yaw = start_yaw
        self.step = 0
        self.heading_target = start_yaw
        self.phase = "looking"
        self.pause_start = now

    def update(self, now, yaw, rate, imu_ok, obs):
        if self.done:
            return 0.0, 0.0
        c = self.cfg
        if not imu_ok or yaw is None or yaw != yaw:
            return self._finish(False, "imu_invalid", now)
        if now - self.start_time > c.find_timeout_s:
            return self._finish(False, "timeout", now)

        fresh = obs is not None and now - obs.captured_at <= c.stale_s
        if fresh:
            self.last_fresh = now
        elif now - self.last_fresh > c.lost_fail_s:
            return self._finish(False, "vision_stale", now)
        seen = (fresh and obs.target is not None and not obs.ambiguous
                and obs.yaw_at_capture is not None and obs.captured_at >= self.start_time)
        self.info = {"turned_deg": round(yaw - self.start_yaw, 1)}

        if self.phase in ("looking", "turning") and seen:
            self.phase = "centering"
            self.heading_target = obs.yaw_at_capture + bearing_deg(obs.target["cx"], c.hfov_deg)

        if self.phase == "centering":
            if seen:   # refine with each new sighting
                self.heading_target = obs.yaw_at_capture + bearing_deg(obs.target["cx"], c.hfov_deg)
            if self._aligned(yaw, rate):
                return self._finish(True, None, now)
            return 0.0, self._turn_to(yaw, rate, moving=False)

        if self.phase == "looking":
            looked = (now - self.pause_start >= c.find_pause_s and fresh
                      and obs.captured_at >= self.pause_start)
            if not looked:
                return 0.0, 0.0
            if self.step * c.find_step_deg >= c.find_max_deg:
                return self._finish(False, "target_not_found", now)
            self.step += 1
            self.heading_target = self.start_yaw + self.step * c.find_step_deg
            self.phase = "turning"

        # turning to the next look direction
        if self._aligned(yaw, rate):
            self.phase = "looking"
            self.pause_start = now
            return 0.0, 0.0
        return 0.0, self._turn_to(yaw, rate, moving=False)
