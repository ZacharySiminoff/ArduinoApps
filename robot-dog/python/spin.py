"""IMU-guided spin in place. Pure Python (no board imports) so it can be tested
on a laptop with fake yaw data.

Convention: yaw in degrees, continuous (not wrapped), left turn (CCW from
above) positive. The controller output `turn` is normalized effort, -1..1,
positive = turn left. main.py maps it to wheels as left = -turn, right = +turn.

Control: PD on heading error, i.e. turn = kp*error - kd*rate, then
  - clamped to max_turn,
  - raised to min_turn while still outside tolerance (to beat wheel friction;
    without encoders there's no speed loop, so a small P output just stalls),
  - zero once inside tolerance.
Success = |error| < tol_deg and |rate| < rate_tol_dps continuously for
settle_s. Failure on timeout, stale/invalid IMU, or cancel.
"""
from dataclasses import dataclass


@dataclass
class SpinConfig:
    kp: float = 0.012          # effort per degree of error
    kd: float = 0.002          # effort per deg/s of yaw rate (damping)
    max_turn: float = 0.6      # effort cap during a spin
    min_turn: float = 0.40     # least effort that still turns the dog (tune on the floor)
    tol_deg: float = 5.0
    rate_tol_dps: float = 10.0
    settle_s: float = 0.2
    timeout_per_turn_s: float = 10.0
    min_timeout_s: float = 4.0


class Spin:
    """One spin. Call update() every control tick until .done is True."""

    def __init__(self, direction: str, turns: float, start_yaw: float, now: float,
                 cfg: SpinConfig = None):
        if direction not in ("left", "right"):
            raise ValueError("direction must be 'left' or 'right'")
        if not (0 < turns <= 2):
            raise ValueError("turns must be in (0, 2]")
        self.cfg = cfg or SpinConfig()
        self.direction = direction
        self.turns = turns
        self.start_yaw = start_yaw
        self.target_yaw = start_yaw + (360.0 * turns if direction == "left" else -360.0 * turns)
        self.start_time = now
        self.deadline = now + max(self.cfg.min_timeout_s, self.cfg.timeout_per_turn_s * turns)
        self.settled_since = None
        self.done = False
        self.ok = False
        self.reason = None
        self.final_yaw = None
        self.final_time = None

    def _finish(self, ok, reason, yaw, now):
        self.done, self.ok, self.reason = True, ok, reason
        self.final_yaw, self.final_time = yaw, now
        return 0.0

    def cancel(self, reason="cancelled", yaw=None, now=None):
        if not self.done:
            self._finish(False, reason, yaw, now)

    def update(self, yaw, rate, now, imu_ok=True) -> float:
        """Return turn effort for this tick (0.0 once done)."""
        if self.done:
            return 0.0
        if not imu_ok or yaw is None or rate is None or yaw != yaw or rate != rate:
            return self._finish(False, "imu_invalid", yaw, now)
        if now > self.deadline:
            return self._finish(False, "timeout", yaw, now)

        c = self.cfg
        error = self.target_yaw - yaw
        if abs(error) < c.tol_deg:
            if abs(rate) < c.rate_tol_dps:
                if self.settled_since is None:
                    self.settled_since = now
                if now - self.settled_since >= c.settle_s:
                    return self._finish(True, None, yaw, now)
            else:
                self.settled_since = None
            return 0.0

        self.settled_since = None
        turn = c.kp * error - c.kd * rate
        if turn * error < 0:          # damping overpowered P: coast, don't reverse
            return 0.0
        mag = min(max(abs(turn), c.min_turn), c.max_turn)
        return mag if error > 0 else -mag

    def progress(self, yaw) -> dict:
        total = self.target_yaw - self.start_yaw
        return {
            "direction": self.direction,
            "turns": self.turns,
            "turned_deg": None if yaw is None else yaw - self.start_yaw,
            "target_deg": total,
            "done": self.done,
            "ok": self.ok,
            "reason": self.reason,
            "error_deg": None if self.final_yaw is None else self.target_yaw - self.final_yaw,
            "duration_s": None if self.final_time is None else self.final_time - self.start_time,
        }
