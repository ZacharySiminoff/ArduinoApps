"""Robot dog: motors, IMU, camera, skills, and MQTT commands.

Motion priority, highest first:
  1. STOP / disarm / MCU reset: always zero, cancels the plan.
     A remote stop (MQTT) also disarms; only the local web page can re-arm.
  2. Manual drive from the web page (hold-to-drive); cancels a running plan.
  3. The scheduler's active plan step (spin / find / approach / follow / ...).

Commands (MQTT cmd topic, or the web page's command box) are turned into a
plan by the planner in a worker thread, validated (plan.py), then run step by
step by the scheduler. Status is published once a second and on changes.

The loop sends the wheel setpoint to the microcontroller at 20 Hz; the
sketch's own 300 ms watchdog stops the motors if Python stalls.
"""
import bisect
import json
import queue
import threading
import time
from collections import deque

from arduino.app_bricks.web_ui import WebUI
from arduino.app_utils import App, Bridge, Logger

from led import LedQueue
from llm_planner import LlmPlanner
from mqtt_io import MqttLink
from plan import PlanError, check_grounded, make_topic_check, validate_plan
from rules_planner import plan_command
from scheduler import Scheduler
from steps import World
from vision import Tracker, VisionWorker
from visual import VisionObs, VisualConfig

logger = Logger("robot-dog")

# ---- config ----
NAME = "Zachary"           # course topic name: ME193/q/<NAME>/...
LEFT_INVERT = False
RIGHT_INVERT = False
MAX_DUTY = 200             # the sketch also caps at 200/255
SEND_HZ = 20               # setpoint refresh rate (sketch watchdog is 300 ms)
DRIVE_TIMEOUT = 0.25       # zero the manual setpoint if the page stops sending this long
TELEMETRY_STALE = 0.3      # IMU data older than this is not trusted
IMU_STATES = {0: "no sensor", 1: "calibrating", 2: "ok"}
VISION_STALE = VisualConfig.stale_s
YAW_HISTORY_S = 3.0
STATUS_PERIOD = 1.0        # MQTT status publish period
LLM_MODEL = "Qwen3.5-0.8B-Q4_0"
PAUSE_VISION_WHILE_PLANNING = True   # frees a CPU core for the LLM (dog is still while planning)

lock = threading.Lock()
state = {
    "armed": False,
    "stopped": False,      # latched by a remote stop until local re-arm
    "manual": (0.0, 0.0),  # web hold-to-drive (left, right)
    "last_request": 0.0,
    "out": (0.0, 0.0),     # last wheel setpoint sent
    "mcu_ok": False,
    "error": None,
    "yaw_deg": None,
    "yaw_rate_dps": None,
    "imu_state": 0,
    "telemetry_at": 0.0,
    "obs": None,
    "standoff": VisualConfig.desired_height,
    "reset_tracker": False,
    "llm": "starting",     # starting | warming | ready | offline
}
yaw_hist = deque()
plan_results = queue.Queue()
history = deque(maxlen=12)   # recent command events, for the web page
led = LedQueue()             # texts waiting for the LED matrix
led_lock = threading.Lock()
LED_RESULT_WORDS = {"succeeded": "SUCCESS", "failed": "FAILED", "rejected": "REJECTED", "cancelled": "STOP"}


def led_show(text, now=None):
    """Queue text for the LED matrix. Returns when it will have finished showing."""
    with led_lock:
        return led.push(text, time.monotonic() if now is None else now)

web_ui = WebUI()
mqtt = MqttLink(NAME, logger)
topic_check = make_topic_check([mqtt.topic_cmd, mqtt.topic_stop])


def respond(ev):
    """Command lifecycle events: MQTT response topic + web page."""
    history.appendleft({**ev, "t": time.strftime("%H:%M:%S")})
    word = LED_RESULT_WORDS.get(ev.get("result"))
    if word:
        led_show(word)
    mqtt.publish_json(mqtt.topic_response, ev)
    web_ui.send_message("event", ev)


def publish_report(topic, text):
    """Report steps: send over MQTT and show the outgoing message on the LEDs."""
    mqtt.publish(topic, text)
    led_show(text)


scheduler = Scheduler(publish_report, respond, mqtt.topic_response, logger, display=led_show)


# ---------- helpers ----------

def clamp(x, lo=-1.0, hi=1.0):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    if x != x:
        return 0.0
    return max(lo, min(hi, x))


def to_duty(effort, invert):
    d = int(round(clamp(effort) * MAX_DUTY))
    return -d if invert else d


def mix(forward, turn):
    left, right = forward - turn, forward + turn
    m = max(1.0, abs(left), abs(right))
    return left / m, right / m


def imu_fresh(now):
    return now - state["telemetry_at"] < TELEMETRY_STALE and state["imu_state"] == 2


def yaw_at(t):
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


def world(now):
    """Snapshot for the scheduler. Lock held."""
    ok = imu_fresh(now)
    sh = state["standoff"]
    return World(yaw=state["yaw_deg"] if ok else None, rate=state["yaw_rate_dps"] if ok else None,
                 imu_ok=ok, obs=state["obs"], vision_stale_s=VISION_STALE,
                 cfg=VisualConfig(desired_height=sh, too_close_height=min(0.98, sh + 0.12)))


def status():
    now = time.monotonic()
    with lock:
        s = {k: state[k] for k in ("armed", "stopped", "mcu_ok", "error", "standoff")}
        s["left"], s["right"] = state["out"]
        fresh = now - state["telemetry_at"] < TELEMETRY_STALE
        s["imu"] = IMU_STATES.get(state["imu_state"], "?") if fresh else "stale"
        s["imu_ok"] = fresh and state["imu_state"] == 2
        s["yaw_deg"] = state["yaw_deg"] if s["imu_ok"] else None
        s["yaw_rate_dps"] = state["yaw_rate_dps"] if s["imu_ok"] else None
        s["mode"] = scheduler.mode(state["armed"], state["stopped"])
        s.update(scheduler.status())
        obs = state["obs"]
    snap = vision.snapshot()
    s["vision_ok"] = snap is not None and snap.age < VISION_STALE
    s["vision_error"] = vision.error
    s["vision_fps"] = round(vision.fps, 2)
    s["person_visible"] = bool(s["vision_ok"] and obs and obs.target)
    s["mqtt"] = {"connected": mqtt.connected, "cmd_topic": mqtt.topic_cmd, "received": mqtt.received}
    s["llm"] = state["llm"]
    s["vision_paused"] = vision.paused
    return s


def mqtt_status():
    """Compact status for the MQTT status topic (actual values only)."""
    s = status()
    yaw = s["yaw_deg"]
    return {"online": True, "armed": s["armed"], "mode": s["mode"], "command_id": s["command_id"],
            "command": s["command"], "skill": s["skill"], "step": s["step"], "total_steps": s["total_steps"],
            "yaw_deg": None if yaw is None else round((yaw + 180) % 360 - 180, 1),
            "yaw_total_deg": None if yaw is None else round(yaw, 1),
            "vision_ok": s["vision_ok"], "person_visible": s["person_visible"],
            "last_result": s["last_result"], "last_error": s["error"]}


# ---------- MCU ----------

def on_telemetry(yaw_deg, yaw_rate_dps, imu_state, mcu_armed):
    now = time.monotonic()
    with lock:
        state["yaw_deg"] = float(yaw_deg)
        state["yaw_rate_dps"] = float(yaw_rate_dps)
        state["imu_state"] = int(imu_state)
        state["telemetry_at"] = now
        if int(imu_state) == 2:
            yaw_hist.append((now, float(yaw_deg)))
        else:
            yaw_hist.clear()
        while yaw_hist and now - yaw_hist[0][0] > YAW_HISTORY_S:
            yaw_hist.popleft()
        if state["armed"] and not mcu_armed:   # sketch was reset: never resume motion
            state["armed"] = False
            state["error"] = "MCU reset or disarmed itself"
            scheduler.cancel("mcu_disarmed", world(now), now)


def set_armed(on, reason="disarmed"):
    try:
        now = time.monotonic()
        with lock:
            scheduler.cancel(reason, world(now), now)
            state["manual"] = (0.0, 0.0)
        result = Bridge.call("arm", 1 if on else 0)
        with lock:
            state["armed"] = bool(result)
            state["mcu_ok"] = True
            state["error"] = None
            if result:
                state["stopped"] = False     # only a local arm clears a remote stop
        logger.info(f"armed={bool(result)}")
    except Exception as e:
        with lock:
            state["armed"] = False
            state["mcu_ok"] = False
            state["error"] = f"arm failed: {e}"
        logger.warning(f"arm failed: {e}")
    broadcast()


def remote_stop():
    logger.info("remote STOP")
    with led_lock:
        led.clear()
    led_show("STOP")
    with lock:
        state["stopped"] = True
    set_armed(False, reason="stop")
    try:
        Bridge.call("stop")
    except Exception as e:
        logger.warning(f"stop failed: {e}")
    mqtt.publish_json(mqtt.topic_response, {"result": "stopped",
                                            "message": "Stopped and disarmed. Re-arm locally to move again."})


# ---------- commands ----------

def submit_text(text, source):
    """Queue natural-language text for planning (MQTT or web)."""
    now = time.monotonic()
    with lock:
        if text.strip().lower() in ("status", "/status", "status?"):
            mqtt.publish_json(mqtt.topic_status, mqtt_status_unlocked())
            return
        if scheduler.busy:
            cid = scheduler.new_id()
            scheduler.reject(cid, text, "busy", current=scheduler.status().get("command"))
            return
        cid = scheduler.begin_planning(text, source)

    def work():
        t0 = time.monotonic()
        info = {}
        if state["llm"] == "ready":
            if PAUSE_VISION_WHILE_PLANNING:
                vision.pause(True)
            try:
                result, line = llm.plan(text)
                info = {"planner": "llm", "llm_output": line, "llm_stats": llm.last_stats}
                if not plan_ok(result, text):
                    # small model said no / wrote something invalid: try the keyword planner
                    alt = plan_command(text)
                    if plan_ok(alt, text):
                        result = alt
                        info["planner"] = "rules (llm plan rejected)"
            except ValueError as e:          # model wrote something unparsable
                result = PlanError(f"couldn't parse model output: {e}")
                info = {"planner": "llm"}
            except Exception as e:  # noqa: BLE001  (server down / timeout): fall back, say so
                logger.warning(f"LLM failed ({e}); using keyword planner")
                result = plan_command(text)
                info = {"planner": "rules (llm failed)"}
            finally:
                vision.pause(False)
        else:
            result = plan_command(text)
            info = {"planner": f"rules (llm {state['llm']})"}
        info["planning_s"] = round(time.monotonic() - t0, 1)
        plan_results.put((cid, text, result, info))
    threading.Thread(target=work, name=f"plan-{cid}", daemon=True).start()
    logger.info(f"planning command {cid} from {source}: {text!r} ({now:.1f})")


def plan_ok(plan, text):
    """True if a plan validates, is grounded and actually does something."""
    try:
        steps, _ = validate_plan(plan, topic_check)
        check_grounded(steps, text)
        return bool(steps)
    except PlanError:
        return False


def mqtt_status_unlocked():
    # status() takes the lock itself; called from submit_text under lock -> build minimal
    return {"online": True, "armed": state["armed"],
            "mode": scheduler.mode(state["armed"], state["stopped"]), **scheduler.status()}


def handle_plan_result(cid, text, result, info, now):
    """Main loop, lock held."""
    if not scheduler.planning or scheduler.planning["id"] != cid:
        return   # cancelled while planning: drop it
    p = scheduler.end_planning()
    if isinstance(result, Exception):
        scheduler.reject(cid, text, f"planner error: {result}", **info)
        return
    try:
        steps, reason = validate_plan(result, topic_check)
        check_grounded(steps, text)
    except PlanError as e:
        scheduler.reject(cid, text, f"invalid plan: {e}", raw_plan=result, **info)
        return
    if not steps:
        msg = ("Sorry, I can't do that." if reason == "unsupported"
               else "I didn't understand. Could you say that differently?")
        scheduler.reject(cid, text, reason, message=msg, **info)
        return
    scheduler.start(cid, text, steps, world(now), now, state["armed"] and not state["stopped"],
                    source=p["source"], info=info)


def run_local_plan(steps, label):
    """Web page skill buttons: a validated one-step plan, no planner."""
    now = time.monotonic()
    with lock:
        cid = scheduler.new_id()
        try:
            steps, _ = validate_plan({"steps": steps}, topic_check)
        except PlanError as e:
            scheduler.reject(cid, label, f"invalid: {e}")
            return
        if any(s["skill"] == "find" for s in steps):   # pick the best person afresh
            state["reset_tracker"] = True
        scheduler.start(cid, label, steps, world(now), now, state["armed"] and not state["stopped"],
                        source="web")


# ---------- web page ----------

def broadcast():
    web_ui.send_message("status", status())


def on_arm(sid, data):
    set_armed(bool(data.get("on")) if isinstance(data, dict) else False)


def on_drive(sid, data):
    if not isinstance(data, dict):
        return
    now = time.monotonic()
    with lock:
        moving = bool(data.get("left") or data.get("right"))
        if scheduler.cmd is not None:
            if not moving:
                return
            scheduler.cancel("manual_drive", world(now), now)   # touching the controls wins
        state["manual"] = (clamp(data.get("left")), clamp(data.get("right")))
        state["last_request"] = now


def on_stop(sid, data=None):
    now = time.monotonic()
    with lock:
        scheduler.cancel("stop", world(now), now)
        state["manual"] = (0.0, 0.0)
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
                yaw_hist.clear()
        elif action == "calibrate":
            Bridge.call("imu_calibrate")
    except Exception as e:
        logger.warning(f"imu {action} failed: {e}")


def on_standoff(sid, data):
    if isinstance(data, dict):
        with lock:
            state["standoff"] = clamp(data.get("height"), 0.3, 0.9)


def on_spin(sid, data):
    if isinstance(data, dict):
        run_local_plan([{"skill": "spin", "direction": data.get("direction"), "turns": data.get("turns")}],
                       f"[web] spin {data.get('direction')} x{data.get('turns')}")


def on_visual(sid, data):
    if not isinstance(data, dict):
        return
    k = data.get("skill")
    if k == "follow":
        steps = [{"skill": "follow", "target": "person", "seconds": data.get("seconds", 10)}]
    elif k in ("find", "approach"):
        steps = [{"skill": k, "target": "person"}]
    else:
        return
    run_local_plan(steps, f"[web] {k}")


def on_command(sid, data):
    text = data.get("text", "") if isinstance(data, dict) else ""
    text = str(text)[:512].strip()
    if text:
        submit_text(text, "web")


# ---------- vision ----------

tracker = Tracker("person")


def on_snapshot(snap):
    with lock:
        if state["reset_tracker"]:
            state["reset_tracker"] = False
            tracker.reset()
    target = tracker.update(snap.detections, snap.captured_at)
    with lock:
        state["obs"] = VisionObs(snap.captured_at, dict(target) if target else None, tracker.ambiguous,
                                 yaw_at(snap.captured_at), tuple(d["label"] for d in snap.detections))
    web_ui.send_message("vision", {
        "jpg": snap.preview_jpg,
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
web_ui.on_message("command", on_command)
web_ui.on_connect(lambda sid: (broadcast(), web_ui.send_message("history", list(history))))
web_ui.expose_api("GET", "/api/status", status)

llm = LlmPlanner(model=LLM_MODEL)


def warm_llm():
    """Load the model and cache the prompt (minutes on first start). Retries until it works."""
    while True:
        state["llm"] = "warming"
        t0 = time.monotonic()
        if llm.warm_up():
            state["llm"] = "ready"
            led_show("HI")
            logger.info(f"LLM {LLM_MODEL} ready ({time.monotonic() - t0:.0f}s warm-up)")
            return
        state["llm"] = "offline"
        logger.warning("LLM not reachable yet; retrying in 15 s (keyword planner meanwhile)")
        time.sleep(15)


set_armed(False)       # motors start disarmed even if the sketch kept running
vision.start()
mqtt.start()
threading.Thread(target=warm_llm, name="llm-warmup", daemon=True).start()

last_broadcast = 0.0
last_status_pub = 0.0
last_mode = None


def loop():
    global last_broadcast, last_status_pub, last_mode
    now = time.monotonic()

    if mqtt.stop_requested.is_set():
        mqtt.stop_requested.clear()
        remote_stop()

    while True:
        try:
            text = mqtt.inbox.get_nowait()
        except queue.Empty:
            break
        submit_text(text, "mqtt")

    with lock:
        while True:
            try:
                handle_plan_result(*plan_results.get_nowait(), now)
            except queue.Empty:
                break
        armed = state["armed"] and not state["stopped"]
        if scheduler.cmd is not None:
            fwd, turn = scheduler.tick(world(now), now, armed)
            out = mix(fwd, turn)
        elif now - state["last_request"] <= DRIVE_TIMEOUT:
            out = state["manual"]
        else:
            out = (0.0, 0.0)
        if not armed:
            out = (0.0, 0.0)
        state["out"] = out
        mode = scheduler.mode(state["armed"], state["stopped"])

    if state["armed"]:
        try:
            applied = Bridge.call("set_drive", to_duty(out[0], LEFT_INVERT), to_duty(out[1], RIGHT_INVERT))
            with lock:
                state["mcu_ok"] = True
                if not applied:
                    state["armed"] = False
                    state["error"] = "MCU reports disarmed"
                    scheduler.cancel("mcu_disarmed", world(now), now)
        except Exception as e:
            with lock:
                state["mcu_ok"] = False
                state["error"] = f"set_drive failed: {e}"

    with led_lock:
        text = led.due(now)
    if text is not None:
        try:
            Bridge.call("led_text", text)
        except Exception as e:
            logger.warning(f"led_text failed: {e}")

    if mode != last_mode or now - last_status_pub >= STATUS_PERIOD:
        last_mode, last_status_pub = mode, now
        mqtt.publish_json(mqtt.topic_status, mqtt_status(), qos=0)
    if now - last_broadcast > 0.1:
        last_broadcast = now
        broadcast()
    time.sleep(1.0 / SEND_HZ)


App.run(user_loop=loop)
