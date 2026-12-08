"""Robot dog bring-up app: motors, IMU, camera, and the first skills.

Motion sources, highest priority first:
  1. STOP / disarm / MCU reset: always zero, cancels any skill.
  2. Manual drive from the web page (hold-to-drive); cancels a running skill.
  3. A skill (spin / find / approach / follow) producing (forward, turn).

The loop below sends the wheel setpoint to the microcontroller at 20 Hz.
If the page goes quiet for DRIVE_TIMEOUT the manual setpoint drops to zero;
if Python itself stalls, the sketch's own 300 ms watchdog stops the motors.

The sketch streams IMU telemetry (continuous yaw, left turn positive) at
20 Hz. A short yaw history lets each camera frame be tagged with the heading
the dog had when the frame was captured (see visual.py for why).
"""
import bisect
import threading
import time
from collections import deque

from arduino.app_bricks.web_ui import WebUI
from arduino.app_utils import App, Bridge, Logger

from spin import Spin
from vision import Tracker, VisionWorker
from visual import Approach, Find, Follow, VisionObs, VisualConfig

logger = Logger("robot-dog")

# ---- motor config ----
LEFT_INVERT = False      # set True if "left forward" spins the left wheel backwards
RIGHT_INVERT = False
MAX_DUTY = 200           # the sketch also caps at 200/255
SEND_HZ = 20             # setpoint refresh rate (sketch watchdog is 300 ms)
DRIVE_TIMEOUT = 0.25     # zero the manual setpoint if the page stops sending this long
TELEMETRY_STALE = 0.3    # IMU data older than this is not trusted
IMU_STATES = {0: "no sensor", 1: "calibrating", 2: "ok"}
VISION_STALE = VisualConfig.stale_s
YAW_HISTORY_S = 3.0

lock = threading.Lock()
state = {
    "armed": False,
    "left": 0.0,          # wheel effort, -1..1
    "right": 0.0,
    "last_request": 0.0,
    "mcu_ok": False,
    "error": None,
    "yaw_deg": None,      # continuous, degrees, left turn +; relative to boot / last zero
    "yaw_rate_dps": None,
    "imu_state": 0,
    "mcu_armed": False,
    "telemetry_at": 0.0,
    "skill": None,        # active or last skill (Spin / Find / Approach / Follow)
    "obs": None,          # latest VisionObs
    "standoff": VisualConfig.desired_height,   # person box height to stop at
    "reset_tracker": False,
}
yaw_hist = deque()        # (monotonic time, yaw) for the last YAW_HISTORY_S

web_ui = WebUI()


def clamp(x, lo=-1.0, hi=1.0):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    if x != x:  # NaN
        return 0.0
    return max(lo, min(hi, x))


def to_duty(effort, invert):
    d = int(round(clamp(effort) * MAX_DUTY))
    return -d if invert else d


def mix(forward, turn):
    """(forward, turn left +) -> (left, right) wheel effort, scaled to fit -1..1."""
    left, right = forward - turn, forward + turn
    m = max(1.0, abs(left), abs(right))
    return left / m, right / m


def imu_fresh(now):
    """Call with lock held."""
    return now - state["telemetry_at"] < TELEMETRY_STALE and state["imu_state"] == 2


def yaw_at(t):
    """Yaw at monotonic time t from the history (None if not covered). Lock held."""
    if not yaw_hist or t < yaw_hist[0][0] or t > yaw_hist[-1][0] + TELEMETRY_STALE:
        return None
    times = [p[0] for p in yaw_hist]
    i = bisect.bisect_left(times, t)
    if i == 0:
        return yaw_hist[0][1]
    if i >= len(yaw_hist):
        return yaw_hist[-1][1]
    (t0, y0), (t1, y1) = yaw_hist[i - 1], yaw_hist[i]
    return y0 + (y1 - y0) * (t - t0) / (t1 - t0) if t1 > t0 else y1


def skill_progress(sk):
    if sk is None:
        return None
    if isinstance(sk, Spin):
        p = sk.progress(state["yaw_deg"])
        p["skill"] = "spin"
        return p
    return sk.progress()


def status():
    now = time.monotonic()
    with lock:
        s = {k: state[k] for k in ("armed", "left", "right", "mcu_ok", "error", "standoff")}
        fresh = now - state["telemetry_at"] < TELEMETRY_STALE
        s["telemetry_ok"] = fresh
        s["imu"] = IMU_STATES.get(state["imu_state"], "?") if fresh else "stale"
        s["imu_ok"] = fresh and state["imu_state"] == 2
        s["yaw_deg"] = state["yaw_deg"] if s["imu_ok"] else None
        s["yaw_rate_dps"] = state["yaw_rate_dps"] if s["imu_ok"] else None
        s["skill"] = skill_progress(state["skill"])
    snap = vision.snapshot()
    s["vision_ok"] = snap is not None and snap.age < VISION_STALE
    s["vision_error"] = vision.error
    s["vision_fps"] = round(vision.fps, 2)
    s["vision_detect_ms"] = None if vision.detect_ms is None else round(vision.detect_ms)
    s["vision_age_ms"] = None if snap is None else round(snap.age * 1000)
    return s


def cancel_skill(reason):
    """Stop any running skill and zero motion. Call with lock held."""
    sk = state["skill"]
    if sk and not sk.done:
        now = time.monotonic()
        if isinstance(sk, Spin):
            sk.cancel(reason, state["yaw_deg"], now)
        else:
            sk.cancel(reason, now)
        logger.info(f"skill cancelled: {reason}")
    state["left"] = state["right"] = 0.0


def on_telemetry(yaw_deg, yaw_rate_dps, imu_state, mcu_armed):
    now = time.monotonic()
    with lock:
        state["yaw_deg"] = float(yaw_deg)
        state["yaw_rate_dps"] = float(yaw_rate_dps)
        state["imu_state"] = int(imu_state)
        state["mcu_armed"] = bool(mcu_armed)
        state["telemetry_at"] = now
        if int(imu_state) == 2:
            yaw_hist.append((now, float(yaw_deg)))
        else:
            yaw_hist.clear()
        while yaw_hist and now - yaw_hist[0][0] > YAW_HISTORY_S:
            yaw_hist.popleft()
        if state["armed"] and not mcu_armed:   # sketch was reset: never resume motion
            cancel_skill("mcu_disarmed")
            state["armed"] = False
            state["error"] = "MCU reset or disarmed itself"


def broadcast():
    web_ui.send_message("status", status())


def set_armed(on):
    try:
        with lock:
            cancel_skill("disarmed")
        result = Bridge.call("arm", 1 if on else 0)
        with lock:
            state["armed"] = bool(result)
            state["left"] = state["right"] = 0.0
            state["mcu_ok"] = True
            state["error"] = None
        logger.info(f"armed={bool(result)}")
    except Exception as e:
        with lock:
            state["armed"] = False
            state["mcu_ok"] = False
            state["error"] = f"arm failed: {e}"
        logger.warning(f"arm failed: {e}")
    broadcast()


def on_arm(sid, data):
    on = bool(data.get("on")) if isinstance(data, dict) else False
    set_armed(on)


def on_drive(sid, data):
    if not isinstance(data, dict):
        return
    with lock:
        if state["skill"] and not state["skill"].done:
            if data.get("left") or data.get("right"):
                cancel_skill("manual_drive")   # touching the controls overrides a skill
            else:
                return
        state["left"] = clamp(data.get("left"))
        state["right"] = clamp(data.get("right"))
        state["last_request"] = time.monotonic()


def on_stop(sid, data=None):
    with lock:
        cancel_skill("stop")
    try:
        Bridge.call("stop")
    except Exception as e:
        logger.warning(f"stop failed: {e}")
    broadcast()


def on_imu(sid, data):
    action = data.get("action") if isinstance(data, dict) else None
    try:
        if action == "zero":
            Bridge.call("imu_zero")
            with lock:
                yaw_hist.clear()   # heading jumped: old frame tags are meaningless
        elif action == "calibrate":
            Bridge.call("imu_calibrate")
    except Exception as e:
        logger.warning(f"imu {action} failed: {e}")


def on_standoff(sid, data):
    if isinstance(data, dict):
        with lock:
            state["standoff"] = clamp(data.get("height"), 0.3, 0.9)


def start_skill(make, name):
    """Validate preconditions and start a skill. `make(now, yaw, cfg)` builds it."""
    now = time.monotonic()
    with lock:
        if not state["armed"]:
            state["error"] = "arm the motors first"
            return
        if state["skill"] and not state["skill"].done:
            state["error"] = "busy: STOP the current skill first"
            return
        if not imu_fresh(now):
            state["error"] = "IMU not ready"
            return
        sh = state["standoff"]
        cfg = VisualConfig(desired_height=sh, too_close_height=min(0.98, sh + 0.12))
        try:
            state["skill"] = make(now, state["yaw_deg"], cfg)
        except (TypeError, ValueError) as e:
            state["error"] = f"bad {name}: {e}"
            return
        state["left"] = state["right"] = 0.0
        state["error"] = None
    logger.info(f"start {name}")


def on_spin(sid, data):
    if isinstance(data, dict):
        start_skill(lambda now, yaw, cfg: Spin(data.get("direction"), float(data.get("turns", 1)), yaw, now),
                    "spin")


def on_visual(sid, data):
    if not isinstance(data, dict):
        return
    kind = data.get("skill")
    if kind == "find":
        with lock:
            state["reset_tracker"] = True      # pick the best person afresh
        start_skill(lambda now, yaw, cfg: Find(now, yaw, cfg), "find")
    elif kind == "approach":
        start_skill(lambda now, yaw, cfg: Approach(now, cfg), "approach")
    elif kind == "follow":
        start_skill(lambda now, yaw, cfg: Follow(float(data.get("seconds", 10)), now, cfg), "follow")


tracker = Tracker("person")


def on_snapshot(snap):
    """Runs in the vision thread after every detected frame."""
    with lock:
        if state["reset_tracker"]:
            state["reset_tracker"] = False
            tracker.reset()
    target = tracker.update(snap.detections, snap.captured_at)
    with lock:
        state["obs"] = VisionObs(snap.captured_at, dict(target) if target else None,
                                 tracker.ambiguous, yaw_at(snap.captured_at))
    web_ui.send_message("vision", {
        "jpg": snap.preview_jpg,
        "w": snap.width, "h": snap.height,
        "dets": [{"label": d["label"], "conf": round(d["conf"], 3),
                  "box": [round(v, 4) for v in d["box"]]} for d in snap.detections],
        "target": None if target is None else {
            "box": [round(v, 4) for v in target["box"]],
            "cx": round(target["cx"], 3), "height": round(target["height"], 3),
            "conf": round(target["conf"], 3)},
        "ambiguous": tracker.ambiguous,
        "latency_ms": round(snap.latency * 1000),
        "fps": round(vision.fps, 1),
    })


vision = VisionWorker(logger, on_snapshot=on_snapshot)

Bridge.provide("telemetry", on_telemetry)
web_ui.on_message("arm", on_arm)
web_ui.on_message("imu", on_imu)
web_ui.on_message("drive", on_drive)
web_ui.on_message("stop", on_stop)
web_ui.on_message("spin", on_spin)
web_ui.on_message("visual", on_visual)
web_ui.on_message("standoff", on_standoff)
web_ui.on_connect(lambda sid: broadcast())
web_ui.expose_api("GET", "/api/status", status)

# Make sure the motors start disarmed even if the sketch kept running.
set_armed(False)
vision.start()

last_broadcast = 0.0


def step_skill(now):
    """Run the active skill one tick and set the wheel setpoint. Lock held."""
    sk = state["skill"]
    ok = imu_fresh(now)
    if isinstance(sk, Spin):
        turn = sk.update(state["yaw_deg"], state["yaw_rate_dps"], now, imu_ok=ok)
        fwd = 0.0
    else:
        fwd, turn = sk.update(now, state["yaw_deg"], state["yaw_rate_dps"], ok, state["obs"])
    state["left"], state["right"] = mix(fwd, turn)
    if sk.done:
        state["left"] = state["right"] = 0.0
        logger.info(f"skill done: {skill_progress(sk)}")


def loop():
    global last_broadcast
    now = time.monotonic()
    with lock:
        armed = state["armed"]
        sk = state["skill"]
        if sk and not sk.done:
            step_skill(now)
        elif now - state["last_request"] > DRIVE_TIMEOUT:
            state["left"] = state["right"] = 0.0
        left, right = state["left"], state["right"]

    if armed:
        try:
            applied = Bridge.call("set_drive", to_duty(left, LEFT_INVERT), to_duty(right, RIGHT_INVERT))
            with lock:
                state["mcu_ok"] = True
                if not applied:  # sketch reset or was disarmed behind our back
                    cancel_skill("mcu_disarmed")
                    state["armed"] = False
                    state["error"] = "MCU reports disarmed"
        except Exception as e:
            with lock:
                state["mcu_ok"] = False
                state["error"] = f"set_drive failed: {e}"

    if now - last_broadcast > 0.1:
        last_broadcast = now
        broadcast()
    time.sleep(1.0 / SEND_HZ)


App.run(user_loop=loop)
