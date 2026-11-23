# torch must be imported before OpenCV (which the WebUI brick loads): OpenCV
# ships its own OpenBLAS, and if it loads first torch fails with
# "undefined symbol: sbgemm_".
try:
    import torch  # noqa: F401
except ImportError:
    pass

import json
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from fastapi.responses import FileResponse
from arduino.app_bricks.web_ui import WebUI
from arduino.app_utils import App, Bridge, Logger

from gait_model import AXES, CHANNELS, LABELS, SAMPLE_RATE_HZ, WINDOW, GaitModels

logger = Logger("gait-classifier")

try:
    import step_model
    import route_guide     # Burden -> Nolop guide, built on the step counter (guide.html)
except ImportError as e:   # torch not installed yet: the gait classifier still works
    step_model = route_guide = None
    logger.warning(f"Step counter unavailable: {e}")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STEPS_DIR = DATA_DIR / "steps"
DIST_DIR = DATA_DIR / "distance"
STEP_TESTS_DIR = DATA_DIR / "step_tests"       # test runs are never used for training
DIST_TESTS_DIR = DATA_DIR / "distance_tests"
STEP_MODEL_PATH = DATA_DIR / "step_model.pt"
FOLDERS = {**{l: l for l in LABELS}, "steps": "steps", "dist": "distance",   # file prefix -> folder
           "steptest": "step_tests", "disttest": "distance_tests"}
TAPPED = ("steps", "step_test")                         # recording kinds you tap during
OPEN_ENDED = ("steps", "step_test", "distance", "distance_test")

LIVE_STEP = SAMPLE_RATE_HZ // 2   # classify / count steps twice a second
SMOOTHING = 3                     # average votes over the last 3 windows (~1.5 s)
LOOP_SECONDS = 0.1
UI_SAMPLE_DECIMATION = 2          # send every 2nd sample (25 Hz) to the live plot
MAX_OPEN_RECORDING = 15 * 60 * SAMPLE_RATE_HZ   # step / distance recordings stop after 15 min
CADENCE_SECONDS = 6               # live cadence is averaged over the last 6 s

lock = threading.Lock()
live = deque(maxlen=WINDOW)       # newest samples for live classification
step_buffer = deque(maxlen=256)   # newest samples for the live step counter
new_since_classify = 0
new_since_steps = 0
ui_samples = []                   # samples waiting to be sent to the plot
sample_count = 0
imu_address = None                # I2C address reported by the sketch, 0 = not found
rate_hz = 0.0                     # measured sample rate

# kind: gait (fixed length, labelled) | steps (open-ended, with taps) | distance (open-ended, measured walk)
#       | step_test / distance_test (like steps / distance, but scored instead of trained on)
recording = {"state": "idle"}     # idle | countdown | recording
models = GaitModels()
model_lock = threading.Lock()    # retraining runs on web callback threads
recent_votes = {"model1": deque(maxlen=SMOOTHING), "model2": deque(maxlen=SMOOTHING)}

step_lock = threading.Lock()
step_counter = None               # trained step_model.StepCounter
training = {"state": "idle"}      # idle | training | error
calibration = {"calibrated": False}
walks = []                        # measured-distance walks with their step counts
tests = {"steps": [], "steps_summary": None, "distance": [], "distance_summary": None}
live_steps = {"total": 0.0, "meters": 0.0, "recent": deque()}


# ---------- recordings on disk ----------

def list_recordings() -> list[dict]:
    out = []
    for path in sorted(DATA_DIR.glob("*/*.csv")):
        if path.parent.name in LABELS:
            n = sum(1 for _ in path.open()) - 1
            out.append({"name": path.name, "label": path.parent.name, "seconds": round(n / SAMPLE_RATE_HZ, 1)})
    return out


def load_recordings() -> list[tuple[str, np.ndarray]]:
    out = []
    for label in LABELS:
        for path in sorted((DATA_DIR / label).glob("*.csv")):
            data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
            out.append((label, data))
    return out


def timestamp() -> str:
    return datetime.now().strftime('%Y%m%d-%H%M%S')


def save_recording(label: str, samples: list) -> str:
    folder = DATA_DIR / label
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{label}_{timestamp()}.csv"
    np.savetxt(folder / name, np.array(samples), delimiter=",", fmt="%.4f",
               header=",".join(CHANNELS), comments="")
    return name


def save_step_recording(samples: list, taps: list, folder=STEPS_DIR, prefix="steps") -> str:
    folder.mkdir(parents=True, exist_ok=True)
    tap_col = np.zeros((len(samples), 1))
    for t in taps:
        tap_col[min(t, len(samples) - 1)] += 1
    name = f"{prefix}_{timestamp()}.csv"
    np.savetxt(folder / name, np.hstack([np.array(samples), tap_col]), delimiter=",", fmt="%.4f",
               header=",".join(CHANNELS + ["tap"]), comments="")
    return name


def save_distance_walk(samples: list, meters: float, folder=DIST_DIR, prefix="dist") -> str:
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{timestamp()}.csv"
    np.savetxt(folder / name, np.array(samples), delimiter=",", fmt="%.4f",
               header=",".join(CHANNELS), comments="")
    (folder / name).with_suffix(".json").write_text(json.dumps({"meters": meters}))
    return name


def load_tapped(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return d[:, :6], np.repeat(np.arange(len(d)), d[:, 6].astype(int))


def load_step_recordings() -> list[tuple[np.ndarray, np.ndarray]]:
    return [load_tapped(path) for path in sorted(STEPS_DIR.glob("*.csv"))]


_step_info = {}   # (path, mtime) -> list entry, so status updates don't re-read big files


def list_step_recordings() -> list[dict]:
    out = []
    for path in sorted(STEPS_DIR.glob("*.csv")):
        key = (path, path.stat().st_mtime)
        if key not in _step_info:
            data, taps = load_tapped(path)
            _step_info[key] = {"name": path.name, "seconds": round(len(data) / SAMPLE_RATE_HZ, 1),
                               "taps": len(taps)}
        out.append(_step_info[key])
    return out


def find_recording(name: str) -> Path:
    if not re.fullmatch(r"[a-z]+_[0-9-]+\.csv", name) or name.split("_")[0] not in FOLDERS:
        raise HTTPException(404)
    path = DATA_DIR / FOLDERS[name.split("_")[0]] / name
    if not path.exists():
        raise HTTPException(404)
    return path


def retrain():
    recordings = load_recordings()
    with model_lock:
        report = models.train(recordings)
        for v in recent_votes.values():
            v.clear()
    logger.info(f"Trained: model1 {report.get('model1', {}).get('accuracy')}, "
                f"model2 {report.get('model2', {}).get('accuracy')}")


# ---------- step counter and distance ----------

def recalibrate():
    """Count steps in every measured walk with the current network and refit step length."""
    global calibration, walks
    with step_lock:
        counter = step_counter
    table = []
    for path in sorted(DIST_DIR.glob("*.csv")):
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        meters = json.loads(path.with_suffix(".json").read_text())["meters"]
        seconds = len(data) / SAMPLE_RATE_HZ
        steps = counter.count(data) if counter else None
        table.append({"name": path.name, "meters": meters, "seconds": round(seconds, 1),
                      "steps": round(steps, 1) if steps is not None else None,
                      "step_length": round(meters / steps, 3) if steps else None,
                      "cadence": round(steps / seconds, 2) if steps else None})
    walks = table
    calibration = step_model.fit_step_length([w for w in table if w["steps"]]) if counter else {"calibrated": False}
    rescore_tests()


def rescore_tests():
    """Score every test run with the current network and step length."""
    global tests
    with step_lock:
        counter = step_counter
    step_rows, dist_rows = [], []
    if counter:
        baseline = counter.report.get("baseline")
        for path in sorted(STEP_TESTS_DIR.glob("*.csv")):
            data, taps = load_tapped(path)
            step_rows.append({"name": path.name, "seconds": round(len(data) / SAMPLE_RATE_HZ, 1),
                              **step_model.score_step_test(counter, data, taps, baseline)})
    if counter and calibration.get("calibrated"):
        for path in sorted(DIST_TESTS_DIR.glob("*.csv")):
            data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
            meters = json.loads(path.with_suffix(".json").read_text())["meters"]
            steps, predicted = step_model.predict_distance(counter, calibration, data)
            dist_rows.append({"name": path.name, "meters": meters, "seconds": round(len(data) / SAMPLE_RATE_HZ, 1),
                              "steps": steps, "predicted": predicted, "error": predicted - meters,
                              "error_pct": (predicted - meters) / meters})
    tests = {"steps": [{k: v for k, v in r.items() if k != "segment_errors"} for r in step_rows],
             "steps_summary": step_test_summary(step_rows),
             "distance": dist_rows,
             "distance_summary": {"runs": len(dist_rows),
                                  "abs_pct": float(np.mean([abs(r["error_pct"]) for r in dist_rows])),
                                  "pct": step_model.summarize([r["error_pct"] for r in dist_rows]),
                                  "meters": step_model.summarize([r["error"] for r in dist_rows])}
             if dist_rows else None}


def step_test_summary(rows: list[dict]) -> dict | None:
    rows = [r for r in rows if r["true"]]
    if not rows:
        return None
    true = sum(r["true"] for r in rows)
    predicted = sum(r["predicted"] for r in rows)
    out = {"runs": len(rows), "true": true, "predicted": predicted, "overall_pct": (predicted - true) / true,
           "pct": step_model.summarize([r["error_pct"] for r in rows]),
           "segments": step_model.summarize([e for r in rows for e in r["segment_errors"]])}
    if all(r["baseline"] is not None for r in rows):
        out["baseline_pct"] = (sum(r["baseline"] for r in rows) - true) / true
    return out


def load_step_model():
    global step_counter
    if step_model and STEP_MODEL_PATH.exists():
        try:
            step_counter = step_model.StepCounter.load(STEP_MODEL_PATH)
            logger.info("Loaded step counter")
        except Exception as e:
            logger.warning(f"Couldn't load step counter: {e}")


def train_step_counter():
    """Runs on a background thread so the app keeps working while it trains."""
    global step_counter
    try:
        recordings = load_step_recordings()
        if not recordings:
            raise ValueError("Record some tapped walking first.")
        negatives = [d for label, d in load_recordings() if label in ("still", "bike")]

        def progress(fraction, loss):
            training.update(progress=fraction, loss=loss)
            web_ui.send_message("step_training", training)

        counter = step_model.train(recordings, negatives, progress)
        counter.save(STEP_MODEL_PATH)
        with step_lock:
            step_counter = counter
        training.clear()
        training["state"] = "idle"
        logger.info(f"Step counter trained: {counter.report}")
    except Exception as e:
        logger.exception("Step counter training failed")
        training.clear()
        training.update(state="error", error=str(e))
    recalibrate()
    broadcast_status()


def update_live_steps(window: np.ndarray, new: int, now: float):
    """Add the steps in the newest samples. The network needs some look-ahead,
    so we count the samples that arrived LIVE_DELAY samples ago (~1 s lag)."""
    delay = step_model.LIVE_DELAY
    new = min(new, len(window) - delay - 32)
    if new <= 0:
        return
    with step_lock:
        if step_counter is None:
            return
        density = step_counter.density(window)
    added = float(density[len(density) - delay - new:len(density) - delay].sum())

    recent = live_steps["recent"]
    recent.append((now, added))
    while recent and now - recent[0][0] > CADENCE_SECONDS:
        recent.popleft()
    span = min(CADENCE_SECONDS, max(now - live_steps.get("since", now), 0.5))
    cadence = sum(a for _, a in recent) / span
    length = step_model.step_length(calibration, cadence)
    live_steps["total"] += added
    live_steps["meters"] += added * length
    if guide:
        guide.on_steps(added)
    web_ui.send_message("steps", {"total": live_steps["total"], "meters": live_steps["meters"],
                                  "cadence": cadence * 60, "step_length": length,
                                  "calibrated": calibration.get("calibrated", False)})


# ---------- web UI ----------

web_ui = WebUI()
guide = route_guide.RouteGuide(DATA_DIR / "route", web_ui.send_message, logger,
                               step_ready=lambda: step_counter is not None) if route_guide else None


def status() -> dict:
    rec = {k: v for k, v in recording.items() if k not in ("samples", "taps")}
    if recording["state"] == "countdown":
        rec["seconds_left"] = max(0.0, recording["starts_at"] - time.time())
    elif recording["state"] == "recording":
        rec["elapsed"] = len(recording["samples"]) / SAMPLE_RATE_HZ
        rec["progress"] = len(recording["samples"]) / recording["needed"]
        rec["taps"] = len(recording.get("taps", []))
        if "start_total" in recording:   # what the live counter has seen since the start
            rec["model_steps"] = live_steps["total"] - recording["start_total"]
            rec["model_meters"] = live_steps["meters"] - recording["start_meters"]
    return {
        "labels": LABELS,
        "axes": AXES,
        "recording": rec,
        "recordings": list_recordings(),
        "model": models.report,
        "imu_address": imu_address,
        "rate_hz": rate_hz,
        "steps": {
            "available": step_model is not None,
            "model": step_counter.report if step_counter else None,
            "training": training,
            "recordings": list_step_recordings(),
            "walks": walks,
            "calibration": calibration,
            "tests": tests,
        },
    }


def broadcast_status():
    web_ui.send_message("status", status())


def start_recording(**fields):
    with lock:
        if recording["state"] != "idle":
            return
        recording.clear()
        recording.update(fields, samples=[])
        if recording["state"] == "recording":
            mark_start()
    broadcast_status()


def mark_start():
    """Remember the live counter's position so a test can show the model's count so far."""
    recording.update(start_total=live_steps["total"], start_meters=live_steps["meters"])


def on_start_recording(sid, data):
    label = data.get("label")
    if label not in LABELS:
        return
    seconds = min(max(float(data.get("seconds", 30)), 5), 300)
    countdown = min(max(float(data.get("countdown", 5)), 0), 60)
    start_recording(kind="gait", state="countdown", label=label, seconds=seconds,
                    needed=int(seconds * SAMPLE_RATE_HZ), starts_at=time.time() + countdown)


def on_start_step_recording(sid, data):
    kind = "step_test" if data and data.get("test") else "steps"
    if kind == "step_test" and step_counter is None:
        return
    start_recording(kind=kind, state="countdown", starts_at=time.time() + 3,
                    needed=MAX_OPEN_RECORDING, taps=[])


def on_start_distance_walk(sid, data):
    meters = float(data.get("meters", 0))
    kind = "distance_test" if data.get("test") else "distance"
    if not 5 <= meters <= 5000 or (kind == "distance_test" and not calibration.get("calibrated")):
        return
    start_recording(kind=kind, state="recording", meters=meters, needed=MAX_OPEN_RECORDING)


def on_step_tap(sid, data):
    with lock:
        if recording.get("kind") in TAPPED and recording["state"] == "recording":
            recording["taps"].append(len(recording["samples"]))


def on_stop_recording(sid, data):
    """Ends an open-ended recording; the loop saves it."""
    with lock:
        if recording["state"] == "recording" and recording.get("kind") in OPEN_ENDED:
            recording["needed"] = len(recording["samples"])


def on_cancel_recording(sid, data):
    with lock:
        recording.clear()
        recording["state"] = "idle"
    broadcast_status()


def on_delete_recording(sid, data):
    path = find_recording(data.get("name", ""))
    path.unlink()
    path.with_suffix(".json").unlink(missing_ok=True)
    if path.parent.name in LABELS:
        retrain()
    elif path.parent == DIST_DIR:
        recalibrate()
    elif path.parent in (STEP_TESTS_DIR, DIST_TESTS_DIR):
        rescore_tests()
    broadcast_status()


def on_settings(sid, data):
    if "k" in data:
        models.k = min(max(int(data["k"]), 1), 25)
    if data.get("axis") in AXES + ["auto"]:
        models.axis_setting = data["axis"]
    retrain()
    broadcast_status()


def on_train_steps(sid, data):
    if step_model is None or training["state"] == "training":
        return
    training.clear()
    training.update(state="training", progress=0.0, loss=None)
    broadcast_status()
    threading.Thread(target=train_step_counter, daemon=True).start()


def on_reset_steps(sid, data):
    live_steps.update(total=0.0, meters=0.0, since=time.time())
    live_steps["recent"].clear()
    web_ui.send_message("steps", {"total": 0, "meters": 0, "cadence": 0, "step_length": 0,
                                  "calibrated": calibration.get("calibrated", False)})


web_ui.on_message("start_recording", on_start_recording)
web_ui.on_message("start_step_recording", on_start_step_recording)
web_ui.on_message("start_distance_walk", on_start_distance_walk)
web_ui.on_message("step_tap", on_step_tap)
web_ui.on_message("stop_recording", on_stop_recording)
web_ui.on_message("cancel_recording", on_cancel_recording)
web_ui.on_message("delete_recording", on_delete_recording)
web_ui.on_message("settings", on_settings)
web_ui.on_message("train_steps", on_train_steps)
web_ui.on_message("reset_steps", on_reset_steps)
def on_connect(sid):
    broadcast_status()
    if guide:
        guide.push_status()


web_ui.on_connect(on_connect)
if guide:
    guide.register(web_ui)
web_ui.expose_api("GET", "/api/status", status)
web_ui.expose_api("GET", "/api/download/{name}", lambda name: FileResponse(find_recording(name), filename=name))


# ---------- sensor input from the sketch ----------

def on_imu_sample(ax, ay, az, gx, gy, gz):
    global new_since_classify, new_since_steps, sample_count
    s = (ax, ay, az, gx, gy, gz)
    with lock:
        live.append(s)
        step_buffer.append(s)
        new_since_classify += 1
        new_since_steps += 1
        sample_count += 1
        if sample_count % UI_SAMPLE_DECIMATION == 0:
            ui_samples.append(s)
        if recording["state"] == "recording" and len(recording["samples"]) < recording["needed"]:
            recording["samples"].append(s)
    if guide:
        guide.on_sample(s)


def on_imu_status(address):
    global imu_address
    if address == imu_address:
        return
    imu_address = address
    if address == 0:
        logger.warning("MPU-6050 not found on I2C (check SDA/SCL/3.3V/GND wiring)")
    else:
        logger.info(f"MPU-6050 found at I2C address 0x{address:02x}")


Bridge.provide("imu_sample", on_imu_sample)
Bridge.provide("imu_status", on_imu_status)


# ---------- main loop ----------

def classify_window(window: np.ndarray):
    with model_lock:
        if not models.trained:
            return
        result = models.classify(window)
        pred = {"peak": result["peak"], "axis": models.axis}
        for name in ("model1", "model2"):
            recent_votes[name].append(result[name])
            votes = np.mean(recent_votes[name], axis=0)
            pred[name] = {"label": LABELS[int(votes.argmax())],
                          "votes": {l: float(v) for l, v in zip(LABELS, votes)}}
    web_ui.send_message("prediction", pred)


def save_finished(rec: dict):
    kind = rec["kind"]
    if kind == "gait":
        name = save_recording(rec["label"], rec["samples"])
        retrain()
    elif kind == "steps":
        name = save_step_recording(rec["samples"], rec["taps"])
    elif kind == "distance":
        name = save_distance_walk(rec["samples"], rec["meters"])
        recalibrate()
    elif kind == "step_test":
        name = save_step_recording(rec["samples"], rec["taps"], STEP_TESTS_DIR, "steptest")
        rescore_tests()
        report_test("steps", name)
    else:
        name = save_distance_walk(rec["samples"], rec["meters"], DIST_TESTS_DIR, "disttest")
        rescore_tests()
        report_test("distance", name)
    logger.info(f"Saved {name}")


def report_test(kind: str, name: str):
    """Show the result of the test run that just finished."""
    row = next((r for r in tests[kind] if r["name"] == name), None)
    if row:
        web_ui.send_message("test_result", {"kind": kind, **row})


last_rate_check = (time.time(), 0)
last_status_push = 0.0


def loop():
    global new_since_classify, new_since_steps, ui_samples, last_rate_check, last_status_push, rate_hz
    now = time.time()
    finished = None
    window = None
    step_window = None

    with lock:
        if ui_samples:
            web_ui.send_message("samples", ui_samples)
            ui_samples = []

        if recording["state"] == "countdown" and now >= recording["starts_at"]:
            recording["state"] = "recording"
            recording["samples"] = []
            mark_start()
        elif recording["state"] == "recording" and len(recording["samples"]) >= recording["needed"]:
            finished = dict(recording)
            recording.clear()
            recording["state"] = "idle"

        if models.trained and len(live) == WINDOW and new_since_classify >= LIVE_STEP:
            new_since_classify = 0
            window = np.array(live)

        if new_since_steps >= LIVE_STEP and len(step_buffer) == step_buffer.maxlen:
            step_window, new_steps = np.array(step_buffer), new_since_steps
            new_since_steps = 0

    if finished:
        if finished["samples"]:
            save_finished(finished)
        broadcast_status()
    elif recording["state"] != "idle" and now - last_status_push > 0.5:
        broadcast_status()   # countdown / progress updates
        last_status_push = now

    if window is not None:
        classify_window(window)
    if step_window is not None and step_counter is not None:
        update_live_steps(step_window, new_steps, now)

    t0, n0 = last_rate_check
    if now - t0 >= 2:
        rate_hz = (sample_count - n0) / (now - t0)
        web_ui.send_message("rate", {"hz": rate_hz, "imu_address": imu_address})
        last_rate_check = (now, sample_count)

    time.sleep(LOOP_SECONDS)


DATA_DIR.mkdir(parents=True, exist_ok=True)
retrain()
load_step_model()
if step_model:
    recalibrate()
live_steps["since"] = time.time()
App.run(user_loop=loop)
