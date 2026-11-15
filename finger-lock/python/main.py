# torch must be imported before OpenCV (which the WebUI brick loads): OpenCV
# ships its own OpenBLAS, and if it loads first torch fails with
# "undefined symbol: sbgemm_".
import torch  # noqa: F401

import base64
import json
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from arduino.app_bricks.web_ui import WebUI
from arduino.app_peripherals.camera import Camera
from arduino.app_utils import App, Bridge, Logger

import finger_net
from finger_net import HEIGHT, WIDTH

logger = Logger("finger-lock")

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"                 # lives only on the board (never deployed over)
IMAGES_DIR = DATA_DIR / "images"            # images/<fingers>/<fingers>_<burst>_<nnn>.jpg
STATE_PATH = DATA_DIR / "lock_state.json"   # locked/unlocked and the code, kept across restarts
MODEL_PATH = Path(__file__).resolve().parent / "finger_model.pt"   # made by training/train.py

# ---- code entry ----
CODE_LENGTH = 3
DEFAULT_CODE = "123"
HOLD_SECONDS = 1.5       # a digit is accepted after the same count is seen this long
MIN_CONFIDENCE = 0.6     # predictions below this don't count toward a digit
GRACE_SECONDS = 0.35     # brief glitches shorter than this don't reset the hold
RELEASE_SECONDS = 0.4    # to repeat a digit, show something else (or nothing) this long first
ENTRY_TIMEOUT = 20       # give up if no new digit for this many seconds
SMOOTH_FRAMES = 3        # average the probabilities of the last few predictions (~0.4 s)
PREDICT_FPS = 8          # predictions per second (~26 ms each on the UNO Q, ~35 ms with the heatmap)
HEATMAP_KEEPALIVE = 5.0  # the heatmap turns off if no page has asked for it this long
MOTOR_PULSE_MS = 200     # motor pin is held high this long to open or to lock

# ---- camera / web page ----
CAMERA_FPS = 30          # ask for the camera's full rate; throttling here halves it in dim light
UI_FPS = 15              # live video frames sent to the web page per second (every camera frame)
UI_SIZE = (320, 240)

# ---- data collection ----
COUNTDOWN_SECONDS = 3
BURST_INTERVAL = 0.25    # seconds between photos in a burst
HOLD_BEAT_TIMEOUT = 1.0  # hold-to-capture stops if the page stops saying "still held" this long
BURST_RE = re.compile(r"[0-9]{8}-[0-9]{6,9}")

state_lock = threading.RLock()
counter = None                                   # finger_net.FingerCounter once a model is loaded
recent_probs = deque(maxlen=SMOOTH_FRAMES)
entry = {"active": False}
collect = {"state": "idle"}                     # idle | countdown | capturing (timed burst) | holding (key held)
bursts = {}                                      # (label, burst) -> number of images
last_event = {"text": "", "kind": "info", "time": 0}
last_button = 0.0
last_ui = 0.0
last_predict = 0.0
last_probs = None
predict_gap = 1 / PREDICT_FPS   # grows by itself if predictions get slow
heat_requests = {}              # page id -> {"layer", "target", "until"}: each open page's own heatmap
last_cams = {}                  # "layer:target" -> (heatmap grid, explained answer, layer)
MAX_HEATMAPS = 3                # at most this many different heatmaps per frame, to protect the CPU
camera = None


# ---------- persistent lock state ----------

def load_lock_state() -> dict:
    try:
        s = json.loads(STATE_PATH.read_text())
        if isinstance(s.get("locked"), bool) and re.fullmatch(rf"[0-5]{{{CODE_LENGTH}}}", s.get("code", "")):
            return s
    except (OSError, ValueError):
        pass
    # First run: start unlocked so you can set your own code from the web page.
    return {"locked": False, "code": DEFAULT_CODE}


def save_lock_state():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(lock))


lock = load_lock_state()


# ---------- web page ----------

web_ui = WebUI()


def status() -> dict:
    with state_lock:
        counts = {str(d): 0 for d in range(finger_net.CLASSES)}
        for (label, _), n in bursts.items():
            counts[label] += n
        burst_list = [{"label": l, "burst": b, "count": n}
                      for (l, b), n in sorted(bursts.items(), key=lambda kv: kv[0][1], reverse=True)]
        return {
            "locked": lock["locked"],
            "default_code": lock["code"] == DEFAULT_CODE,
            "has_model": counter is not None,
            "model_info": counter.info if counter else None,
            "entry": {"active": entry["active"], "digits": entry.get("digits", []),
                      "length": CODE_LENGTH},
            "collect": {k: v for k, v in collect.items() if k in ("state", "label", "saved", "count")},
            "counts": counts,
            "bursts": burst_list[:40],
            "event": last_event,
            "settings": {"hold": HOLD_SECONDS, "timeout": ENTRY_TIMEOUT, "min_confidence": MIN_CONFIDENCE},
        }


def broadcast_status():
    web_ui.send_message("status", status())


def event(text: str, kind: str = "info"):
    last_event.update(text=text, kind=kind, time=time.time())
    logger.info(text)


# ---------- lock / motor ----------

def pulse_motor():
    """Ask the sketch to hold the motor pin high for MOTOR_PULSE_MS.
    Runs on its own thread so a slow Bridge call never stalls the camera or a callback."""
    def go():
        try:
            Bridge.call("pulse_motor", MOTOR_PULSE_MS)
        except Exception as e:
            logger.warning(f"Motor pulse failed: {e}")
    threading.Thread(target=go, daemon=True).start()


def start_entry():
    now = time.monotonic()
    entry.clear()
    entry.update(active=True, digits=[], candidate=None, hold_start=now, last_agree=now,
                 block=None, release_since=None, last_progress=now)
    recent_probs.clear()
    event("Ready for code: show your digits to the camera")


def stop_entry(text: str, kind: str):
    entry.clear()
    entry["active"] = False
    event(text, kind)


def unlock():
    lock["locked"] = False
    save_lock_state()
    pulse_motor()


def lock_safe():
    lock["locked"] = True
    save_lock_state()
    entry.clear()
    entry["active"] = False
    pulse_motor()
    event("Locked", "info")


def press_button():
    """The physical button (or the test button on the web page)."""
    global last_button
    now = time.monotonic()
    with state_lock:
        if now - last_button < 0.5:      # ignore a bouncy double press
            return
        last_button = now
        if lock["locked"]:
            if counter is None:
                event("No trained model yet, so a code can't be read", "bad")
            elif collect["state"] != "idle":
                event("Finish collecting photos before entering a code", "bad")
            else:
                start_entry()            # starts a new code, or restarts one in progress
        else:
            lock_safe()
    broadcast_status()


def update_entry(probs: np.ndarray, now: float) -> dict | None:
    """Feed one smoothed prediction into the code entry. Returns live progress info."""
    with state_lock:
        if not entry.get("active"):
            return None
        if now - entry["last_progress"] > ENTRY_TIMEOUT:
            stop_entry("Timed out. Press the button to try again", "bad")
            changed = True
        else:
            changed = False
            top = int(np.argmax(probs))
            seen = top if probs[top] >= MIN_CONFIDENCE else None

            # After a digit is accepted, the same digit only counts again once
            # the hand has shown something else (or nothing) for a moment.
            block = entry["block"]
            if block is not None:
                if seen == block:
                    entry["release_since"] = None
                elif entry["release_since"] is None:
                    entry["release_since"] = now
                elif now - entry["release_since"] >= RELEASE_SECONDS:
                    entry["block"] = None

            if seen is not None and seen != entry["block"]:
                if seen == entry["candidate"]:
                    entry["last_agree"] = now
                elif entry["candidate"] is None or now - entry["last_agree"] > GRACE_SECONDS:
                    entry.update(candidate=seen, hold_start=now, last_agree=now)
            elif entry["candidate"] is not None and now - entry["last_agree"] > GRACE_SECONDS:
                entry["candidate"] = None

            if entry["candidate"] is not None and now - entry["hold_start"] >= HOLD_SECONDS:
                digit = entry["candidate"]
                entry["digits"].append(digit)
                entry.update(candidate=None, block=digit, release_since=None, last_progress=now)
                changed = True
                if len(entry["digits"]) < CODE_LENGTH:
                    event(f"Digit {len(entry['digits'])}: {digit}")
                elif "".join(map(str, entry["digits"])) == lock["code"]:
                    entry["active"] = False
                    unlock()
                    event("Correct code. Unlocked!", "ok")
                else:
                    entry["active"] = False
                    event("Wrong code. Press the button to try again", "bad")

        info = None
        if entry.get("active"):
            held = now - entry["hold_start"] if entry["candidate"] is not None else 0
            info = {"candidate": entry["candidate"], "progress": min(held / HOLD_SECONDS, 1.0),
                    "blocked": entry["block"],
                    "time_left": max(0.0, ENTRY_TIMEOUT - (now - entry["last_progress"]))}
    if changed:
        broadcast_status()
    return info


# ---------- data collection ----------

def scan_bursts():
    for path in IMAGES_DIR.glob("[0-5]/*.jpg"):
        parts = path.stem.split("_")
        if len(parts) == 3:
            key = (parts[0], parts[1])
            bursts[key] = bursts.get(key, 0) + 1


def on_collect_start(sid, data):
    try:
        label = int(data.get("label"))
        count = int(data.get("count", 40))
    except (TypeError, ValueError):
        return
    if not 0 <= label < finger_net.CLASSES:
        return
    now = time.monotonic()
    with state_lock:
        if entry.get("active"):
            stop_entry("Code entry cancelled for data collection", "info")
        collect.clear()
        collect.update(state="countdown", label=str(label), count=max(1, min(count, 200)), saved=0,
                       burst=new_burst_id(), next=now + COUNTDOWN_SECONDS)
    broadcast_status()


def new_burst_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S%f")[:-3]   # to the millisecond


def on_capture_hold(sid, data):
    """A 0-5 key (or on-screen button) is held: take a photo now, then one every
    BURST_INTERVAL until it's released. The page repeats this message while the
    key is down, so a lost release message can't leave the camera shooting."""
    try:
        label = int(data.get("label"))
    except (TypeError, ValueError):
        return
    if not 0 <= label < finger_net.CLASSES:
        return
    now = time.monotonic()
    with state_lock:
        if collect["state"] == "holding" and collect["label"] == str(label):
            collect["beat"] = now
            return
        if collect["state"] in ("countdown", "capturing"):
            return                       # a timed burst is running
        if entry.get("active"):
            stop_entry("Code entry cancelled for data collection", "info")
        collect.clear()
        collect.update(state="holding", label=str(label), count=0, saved=0,
                       burst=new_burst_id(), next=now, beat=now)
    broadcast_status()


def on_capture_stop(sid, data):
    with state_lock:
        if collect["state"] != "holding":
            return
        collect.clear()
        collect["state"] = "idle"
    broadcast_status()


def on_collect_cancel(sid, data):
    with state_lock:
        collect.clear()
        collect["state"] = "idle"
    broadcast_status()


def on_delete_burst(sid, data):
    label, burst = str(data.get("label", "")), str(data.get("burst", ""))
    if not (re.fullmatch(r"[0-5]", label) and BURST_RE.fullmatch(burst)):
        return
    with state_lock:
        for path in (IMAGES_DIR / label).glob(f"{label}_{burst}_*.jpg"):
            path.unlink()
        bursts.pop((label, burst), None)
    broadcast_status()


def handle_collect(small_bgr: np.ndarray, now: float):
    with state_lock:
        state = collect["state"]
        if state == "idle":
            return
        if state == "holding" and now - collect["beat"] > HOLD_BEAT_TIMEOUT:
            collect.clear()                 # the page stopped saying the key is held
            collect["state"] = "idle"
        elif now < collect["next"]:
            return
        else:
            if state == "countdown":
                collect["state"] = "capturing"
            label, burst, n = collect["label"], collect["burst"], collect["saved"]
            folder = IMAGES_DIR / label
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{label}_{burst}_{n:03d}.jpg"), small_bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            bursts[(label, burst)] = bursts.get((label, burst), 0) + 1
            collect["saved"] = n + 1
            collect["next"] = max(collect["next"] + BURST_INTERVAL, now)
            if collect["state"] == "capturing" and collect["saved"] >= collect["count"]:
                collect.clear()
                collect["state"] = "idle"
    broadcast_status()


# ---------- other web page actions ----------

def on_set_code(sid, data):
    code = str(data.get("code", ""))
    with state_lock:
        if lock["locked"]:
            event("Unlock the safe before changing the code", "bad")
        elif not re.fullmatch(rf"[0-5]{{{CODE_LENGTH}}}", code):
            event(f"The code must be {CODE_LENGTH} digits, each 0 to 5", "bad")
        else:
            lock["code"] = code
            save_lock_state()
            event("Code changed", "ok")
    broadcast_status()


web_ui.on_message("collect_start", on_collect_start)
web_ui.on_message("collect_cancel", on_collect_cancel)
web_ui.on_message("capture_hold", on_capture_hold)
web_ui.on_message("capture_stop", on_capture_stop)
web_ui.on_message("delete_burst", on_delete_burst)
web_ui.on_message("set_code", on_set_code)


def heat_key(layer: str, target) -> str:
    return f"{layer}:{'top' if target is None else target}"


def on_heatmap(sid, data):
    """A page's "Show what the AI sees" toggle. Each page asks for its own layer and
    answer, so two viewers never fight over the settings. While it's on, the page
    repeats this every 2 s, so a closed tab stops within HEATMAP_KEEPALIVE."""
    if data.get("off"):
        heat_requests.pop(sid, None)
        return
    layer = data.get("layer") if data.get("layer") in finger_net.GRADCAM_LAYERS else "coarse"
    target = data.get("target")
    target = target if isinstance(target, int) and 0 <= target < finger_net.CLASSES else None
    heat_requests[sid] = {"layer": layer, "target": target, "until": time.monotonic() + HEATMAP_KEEPALIVE}


def wanted_heatmaps(now: float) -> list[tuple[str, int | None]]:
    """The distinct (layer, answer) heatmaps open pages want right now, newest first."""
    for sid, r in list(heat_requests.items()):
        if r["until"] < now:
            heat_requests.pop(sid, None)
    newest = sorted(list(heat_requests.values()), key=lambda r: r["until"], reverse=True)
    out = []
    for r in newest:
        if (r["layer"], r["target"]) not in out:
            out.append((r["layer"], r["target"]))
    return out[:MAX_HEATMAPS]


web_ui.on_message("heatmap", on_heatmap)
web_ui.on_message("button", lambda sid, data: press_button())
web_ui.on_connect(lambda sid: broadcast_status())
web_ui.expose_api("GET", "/api/status", status)
web_ui.expose_api("GET", "/api/timing", lambda: timing_report())


# ---------- microcontroller ----------

Bridge.provide("button_pressed", press_button)


# ---------- camera loop ----------

def open_camera():
    global camera
    try:
        camera = Camera(resolution=(640, 480), fps=CAMERA_FPS)
        camera.start()
        logger.info(f"Camera started: {camera.name}")
    except Exception as e:
        camera = None
        logger.warning(f"Camera not available ({e}); retrying")


# ---------- pipeline timing (for the latency analysis; GET /api/timing) ----------

timings = {}                     # stage -> recent durations in ms
counts = {"frames": 0, "predictions": 0, "since": time.monotonic()}
last_frame_at = None


def record(stage: str, ms: float):
    timings.setdefault(stage, deque(maxlen=300)).append(ms)


def timing_report() -> dict:
    out = {}
    for stage, d in list(timings.items()):
        a = np.array(d)
        out[stage] = {"n": len(a), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
                      "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}
    secs = time.monotonic() - counts["since"]
    return {"now": time.time(), "stages": out, "predict_gap_ms": round(predict_gap * 1000, 1),
            "frames_per_s": round(counts["frames"] / secs, 2), "predictions_per_s": round(counts["predictions"] / secs, 2),
            "counted_seconds": round(secs, 1),
            "heatmaps_wanted": len(heat_requests)}


def ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def loop():
    global last_ui, last_predict, last_probs, predict_gap, last_cams, last_frame_at
    if camera is None:
        time.sleep(2)
        open_camera()
        return
    t0 = time.perf_counter()
    try:
        frame = camera.capture()
    except Exception as e:
        logger.warning(f"Camera read failed: {e}")
        time.sleep(0.5)
        return
    if frame is None:
        return
    captured_wall = time.time()                     # sent with the frame so viewers can measure delay
    t_frame = time.perf_counter()
    record("camera_wait", (t_frame - t0) * 1000)    # time blocked waiting for the next frame
    counts["frames"] += 1
    if last_frame_at is not None:
        record("frame_interval", (t_frame - last_frame_at) * 1000)
    last_frame_at = t_frame
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    now = time.monotonic()
    t1 = time.perf_counter()
    small_bgr = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    record("resize_160x120", ms_since(t1))
    handle_collect(small_bgr, now)

    probs, progress = None, None
    if counter is not None:
        if now - last_predict >= 0.9 * predict_gap:
            last_predict = now
            t1 = time.perf_counter()
            rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
            record("bgr_to_rgb", ms_since(t1))
            started = time.perf_counter()
            wanted = wanted_heatmaps(now)
            cams = {}
            for layer, target in wanted:
                t1 = time.perf_counter()
                p, cam, explained = counter.explain(rgb, layer, target)
                record(f"network_with_heatmap_{layer}", ms_since(t1))
                cams[heat_key(layer, target)] = (cam, explained, layer)
            if not wanted:
                t1 = time.perf_counter()
                p = counter.predict(rgb)
                record("network_predict", ms_since(t1))
            last_cams = cams
            counts["predictions"] += 1
            # Never let the network take more than ~40% of the time, whatever happens.
            predict_gap = max(1 / PREDICT_FPS, 2.5 * (time.perf_counter() - started))
            recent_probs.append(p)
            last_probs = np.mean(recent_probs, axis=0)
        probs = last_probs
        if probs is not None:
            t1 = time.perf_counter()
            progress = update_entry(probs, now)
            record("code_entry_logic", ms_since(t1))

    if now - last_ui >= 0.8 / UI_FPS:      # small slack so frame-time jitter never skips a frame
        last_ui = now
        t1 = time.perf_counter()
        ok, jpg = cv2.imencode(".jpg", cv2.resize(frame, UI_SIZE, interpolation=cv2.INTER_AREA),
                               [cv2.IMWRITE_JPEG_QUALITY, 70])
        b64 = base64.b64encode(jpg.tobytes()).decode() if ok else None
        record("video_jpeg_encode", ms_since(t1))
        record("video_frame_kb", len(b64) / 1024 if b64 else 0)
        with state_lock:
            countdown = (max(0.0, collect["next"] - now)
                         if collect["state"] == "countdown" else None)
        t1 = time.perf_counter()
        web_ui.send_message("tick", {
            "jpg": b64,
            "probs": [round(float(p), 3) for p in probs] if probs is not None else None,
            "entry": progress,
            "countdown": countdown,
            "cams": cam_messages(),
            "t_cap": captured_wall,
        })
        record("video_send_call", ms_since(t1))
    record("loop_work_total", ms_since(t_frame))


def cam_messages() -> dict | None:
    """Each wanted heatmap as a tiny grid of 0-255 numbers, keyed "layer:target";
    every page picks its own, then colours and stretches it."""
    if not last_cams:
        return None
    return {key: {"h": cam.shape[0], "w": cam.shape[1], "v": (cam * 255).astype(np.uint8).ravel().tolist(),
                  "target": explained, "layer": layer}
            for key, (cam, explained, layer) in last_cams.items()}


def load_model():
    global counter
    if not MODEL_PATH.exists():
        logger.warning("No finger_model.pt yet: collect photos, train on your laptop, then deploy")
        return
    try:
        counter = finger_net.FingerCounter(MODEL_PATH)
        logger.info(f"Loaded finger model: {counter.info}")
    except Exception as e:
        logger.warning(f"Couldn't load {MODEL_PATH.name}: {e}")


torch.set_num_threads(2)   # leave cores for the camera and web server
scan_bursts()
load_model()
open_camera()
logger.info(f"Lock is {'locked' if lock['locked'] else 'unlocked'}")
App.run(user_loop=loop)
