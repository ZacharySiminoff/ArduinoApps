"""Camera + person detection.

Pure helpers (parse_detections, Tracker) have no board imports so they can be
tested on a laptop. VisionWorker owns the camera (one process, one owner) and
runs capture -> detect in its own thread, keeping only the newest snapshot.

Every snapshot carries the monotonic time its frame was captured. Anything
that moves the dog must check freshness (snapshot.age) and never act on old
detections.

Image convention: normalized coordinates 0..1, x right, y down. cx is the
box center, so cx > 0.5 means the target is right of center.
"""
import base64
import threading
import time
from dataclasses import dataclass, field


# ---------------- pure helpers ----------------

def parse_detections(out, width, height):
    """ObjectDetection.detect() output -> list of dicts with normalized boxes.

    The brick reports confidence as a percentage string ("87.50") and boxes in
    input-image pixels (x1, y1, x2, y2).
    """
    dets = []
    if not out or "detection" not in out:
        return dets
    for d in out["detection"]:
        try:
            label = str(d.get("class_name"))
            conf = float(d.get("confidence", 0)) / 100.0
            x1, y1, x2, y2 = (float(v) for v in d.get("bounding_box_xyxy"))
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((max(0.0, min(1.0, x1 / width)), max(0.0, min(1.0, x2 / width))))
        y1, y2 = sorted((max(0.0, min(1.0, y1 / height)), max(0.0, min(1.0, y2 / height))))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        dets.append({
            "label": label,
            "conf": conf,
            "box": (x1, y1, x2, y2),
            "cx": (x1 + x2) / 2,
            "cy": (y1 + y2) / 2,
            "area": (x2 - x1) * (y2 - y1),
            "height": y2 - y1,
        })
    return dets


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    """Pick one target of `label` and stick with it.

    Acquire: largest box with conf >= acquire_conf.
    Keep: the box that best overlaps the last one (or whose center is close),
    with conf >= keep_conf. Don't switch just because another box is bigger.
    Lose: no match for longer than lost_after seconds.
    """

    def __init__(self, label="person", acquire_conf=0.5, keep_conf=0.35,
                 min_iou=0.2, max_center_jump=0.25, lost_after=0.5):
        self.label = label
        self.acquire_conf = acquire_conf
        self.keep_conf = keep_conf
        self.min_iou = min_iou
        self.max_center_jump = max_center_jump
        self.lost_after = lost_after
        self.target = None      # last matched detection dict
        self.seen_at = None     # capture time of last match
        self.ambiguous = False

    def reset(self):
        self.target, self.seen_at, self.ambiguous = None, None, False

    def update(self, dets, t):
        """Feed one frame's detections (captured at time t). Returns target or None."""
        cands = [d for d in dets if d["label"] == self.label]
        self.ambiguous = False
        if self.target is not None:
            matches = []
            for d in cands:
                if d["conf"] < self.keep_conf:
                    continue
                o = iou(d["box"], self.target["box"])
                jump = abs(d["cx"] - self.target["cx"]) + abs(d["cy"] - self.target["cy"])
                if o >= self.min_iou or jump <= self.max_center_jump:
                    matches.append((o, -jump, d))
            if matches:
                matches.sort(key=lambda m: (m[0], m[1]), reverse=True)
                if len(matches) > 1 and matches[0][0] - matches[1][0] < 0.1:
                    self.ambiguous = True   # two people overlap the old box: identity unclear
                self.target, self.seen_at = matches[0][2], t
                return self.target
            if t - self.seen_at > self.lost_after:
                self.reset()
            return None
        strong = [d for d in cands if d["conf"] >= self.acquire_conf]
        if strong:
            self.target, self.seen_at = max(strong, key=lambda d: d["area"]), t
            return self.target
        return None


# ---------------- camera worker (board only) ----------------

@dataclass
class Snapshot:
    captured_at: float              # time.monotonic() when the frame was grabbed
    detected_at: float
    detections: list = field(default_factory=list)
    width: int = 0
    height: int = 0
    preview_jpg: str = None         # base64, small, for the web page

    @property
    def age(self):
        return time.monotonic() - self.captured_at

    @property
    def latency(self):
        return self.detected_at - self.captured_at


class VisionWorker:
    def __init__(self, logger, resolution=(640, 480), confidence=0.3,
                 detect_size=(320, 240), preview_size=(320, 240), on_snapshot=None,
                 workers=1):
        self.workers = workers
        self.cam_lock = threading.Lock()
        self.publish_lock = threading.Lock()
        self._threads = []
        self.detect_size = detect_size
        self.logger = logger
        self.resolution = resolution
        self.confidence = confidence
        self.preview_size = preview_size
        self.on_snapshot = on_snapshot
        self.lock = threading.Lock()
        self.latest = None
        self.camera = None
        self.detector = None
        self.fps = 0.0
        self.detect_ms = None
        self.error = None
        self._stop = threading.Event()
        self._paused = threading.Event()   # set while the LLM needs the CPU

    def start(self):
        for i in range(self.workers):
            t = threading.Thread(target=self._run, args=(i,), name=f"vision{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def pause(self, on=True):
        """Stop running detection (frees ~1 CPU core). Snapshots go stale, so
        nothing that needs vision will move while paused."""
        if on:
            self._paused.set()
        else:
            self._paused.clear()

    @property
    def paused(self):
        return self._paused.is_set()

    def stop(self):
        self._stop.set()

    def snapshot(self):
        with self.lock:
            return self.latest

    def _ensure_open(self):
        """Open camera + detector once (shared by all workers). Returns True if ready."""
        with self.cam_lock:
            if self.camera is not None:
                return True
            try:
                from arduino.app_bricks.object_detection import ObjectDetection
                from arduino.app_peripherals.camera import Camera
                if self.detector is None:
                    self.detector = ObjectDetection()
                cam = Camera(resolution=self.resolution, fps=30)
                cam.start()
                self.camera = cam
                self.error = None
                self.logger.info(f"camera started: {cam.name}")
                return True
            except Exception as e:
                self.error = f"camera: {e}"
                self.logger.warning(f"camera not available ({e}); retrying")
        time.sleep(2)
        return False

    def _run(self, index):
        """One worker: grab the newest frame, detect, publish if newer than what's out."""
        import cv2
        time.sleep(0.25 * index)   # stagger workers so results arrive evenly
        while not self._stop.is_set():
            if self._paused.is_set():
                time.sleep(0.05)
                continue
            if not self._ensure_open():
                continue
            try:
                with self.cam_lock:
                    frame = self.camera.capture()
                    captured_at = time.monotonic()
                if frame is None:
                    continue
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                h, w = frame.shape[:2]
                small = cv2.resize(frame, self.detect_size, interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    continue
                t0 = time.monotonic()
                out = self.detector.detect(jpg.tobytes(), confidence=self.confidence)
                detected_at = time.monotonic()
                dets = parse_detections(out, *self.detect_size)
                if self.preview_size != self.detect_size:
                    small = cv2.resize(frame, self.preview_size, interpolation=cv2.INTER_AREA)
                ok, pjpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                snap = Snapshot(captured_at, detected_at, dets, w, h,
                                base64.b64encode(pjpg.tobytes()).decode() if ok else None)
                with self.publish_lock:      # one at a time, oldest results dropped
                    prev = self.latest
                    if prev is not None and captured_at <= prev.captured_at:
                        continue
                    self.detect_ms = (detected_at - t0) * 1000
                    if prev is not None:
                        dt = captured_at - prev.captured_at
                        if dt > 0:
                            self.fps = 0.8 * self.fps + 0.2 / dt if self.fps else 1 / dt
                    with self.lock:
                        self.latest = snap
                    self.error = None
                    if self.on_snapshot:
                        self.on_snapshot(snap)
            except Exception as e:
                self.error = f"vision: {e}"
                self.logger.warning(f"vision step failed: {e}")
                time.sleep(0.5)
