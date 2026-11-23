"""Live route guide from Burden to Nolop: expert walks, DAgger runs and
guiding, driven by the step counter (see route_policy.py for the model).

Three kinds of run, all started from the guide page (guide.html):

  demo    expert walk. You tap an instruction only where it changes, not
          on every step: Forward / Upstairs / Downstairs when what you're
          doing changes, Left / Right once at each corner (then you carry
          on as before). The guide just follows your taps. Every counted
          step is saved as a training example.
  dagger  the trained guide gives the instructions, and you keep tapping
          the correct ones as on an expert walk. Saved and added to the
          training data.
  guide   the trained guide gives the instructions; nothing is saved.

Demo and DAgger runs start with your first tap and end when you tap
"Arrived". Every saved run triggers a quick retrain (~20 s on the board);
the slower leave-one-out scoring only runs when asked for on the page.

Taps carry the phone's own time. Over a patchy connection they can reach
the board many seconds late (taps were seen arriving in bursts after ~20 s
stalls on campus Wi-Fi), so when a walk is saved every tap is put back at
the moment it was made and the labels are redone (relabel()). The phone also
sends its clock every 2 s so the board knows the offset between the clocks.

Files in data/route/: <kind>_<time>.csv holds the raw IMU samples plus a
"tap" column (instruction number + 1 where you tapped, else 0), so runs can
be re-processed later; <kind>_<time>.json holds the per-step decisions the
policy trains on.
"""
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from fastapi.responses import FileResponse

import route_policy as rp

START, END = "Burden", "Nolop"
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
SAMPLE_RATE_HZ = 50
MAX_SAMPLES = 40 * 60 * SAMPLE_RATE_HZ        # runs stop recording raw samples after 40 min
DOUBLE_TAP = 1.5                              # s: the same turn tapped again this soon counts once
VERSION = 2                                   # 1: Forward was tapped again after every turn
NAME_RE = re.compile(r"(demo|dagger)_\d{8}-\d{6}(-\d+)?\.(csv|json)")


def name_of(cmd: int):
    return rp.COMMANDS[cmd] if cmd != rp.NONE else None


class RouteGuide:
    def __init__(self, folder: Path, send, logger, step_ready):
        self.folder = folder
        self.policy_path = folder / "policy.pt"
        self.send = send
        self.logger = logger
        self.step_ready = step_ready          # () -> bool: is the step counter trained?
        self.lock = threading.RLock()
        self.run = None
        self.training = {"state": "idle"}
        self.policy = None
        folder.mkdir(parents=True, exist_ok=True)
        if self.policy_path.exists():
            try:
                self.policy = rp.RoutePolicy.load(self.policy_path)
                logger.info(f"Loaded route policy: {self.policy.report.get('route')}")
            except Exception as e:
                logger.warning(f"Couldn't load route policy: {e}")

    # ---------- web ----------

    def register(self, web_ui):
        web_ui.on_message("route_start", lambda sid, d: self.start(d.get("mode")))
        web_ui.on_message("route_tap", lambda sid, d: self.tap(d.get("cmd"), d.get("t")))
        web_ui.on_message("route_clock", lambda sid, d: self.clock(d.get("t")))
        web_ui.on_message("route_stop", lambda sid, d: self.stop())
        web_ui.on_message("route_cancel", lambda sid, d: self.cancel())
        web_ui.on_message("route_train", lambda sid, d: self.train_async(score_it=bool(d.get("score"))))
        web_ui.on_message("route_delete", lambda sid, d: self.delete(d.get("name", "")))
        web_ui.expose_api("GET", "/api/route/status", self.status)
        web_ui.expose_api("GET", "/api/route/download/{name}",
                          lambda name: FileResponse(self.path_for(name), filename=name))

    def status(self) -> dict:
        runs, route = self.list_runs()
        return {
            "start": START, "end": END, "commands": rp.COMMANDS,
            "step_ready": bool(self.step_ready()),
            "policy": self.policy.report if self.policy else None,
            "training": self.training,
            "runs": runs,
            "route": route,
            "run": self.live(),
        }

    def push_status(self):
        self.send("route_status", self.status())

    def live(self) -> dict | None:
        with self.lock:
            run = self.run
            if run is None:
                return None
            t = run["tracker"]
            started = run["started_at"] is not None
            seq = run["expert_seq"]
            return {
                "mode": run["mode"], "started": started,
                "elapsed": time.time() - run["started_at"] if started else 0,
                "steps": t.total, "since": t.since,
                # the guide: how many instructions it has given, the last one, what you should be doing
                "g": t.g, "last": name_of(t.cmd), "doing": name_of(t.mode),
                "next": name_of(t.route[t.g]) if run["mode"] != "demo" and not t.finished else None,
                # the expert's taps, the same way
                "e": len(seq), "expert_last": name_of(seq[-1]) if seq else None,
                "expert_doing": name_of(rp.mode_after(seq, len(seq))),
                "p": run["p"], "arrived": run["arrived"],
            }

    def push_live(self):
        self.send("route_live", self.live())

    # ---------- runs ----------

    def start(self, mode):
        with self.lock:
            if self.run is not None or mode not in ("demo", "dagger", "guide") or not self.step_ready():
                return
            if mode != "demo" and self.policy is None:
                return
            policy = self.policy if mode != "demo" else None
            route = list(policy.route) if policy else []   # a demo's route grows with the taps
            self.run = {"mode": mode, "policy": policy, "tracker": rp.Tracker(route), "started_at": None,
                        "progress": 0.0, "samples": [], "taps": [], "decisions": [], "events": [],
                        "expert_seq": [], "last_tap": (None, 0.0), "p": None, "arrived": False,
                        "offset": float("inf")}
            if mode == "guide":
                self._begin()
        self.push_status()

    def _begin(self, now=None):
        """Start counting from here; decide the first instruction (step 0)."""
        self.run["started_at"] = now or time.time()
        self._decide()

    def clock(self, t):
        """The phone's clock (ms). The smallest (board - phone) difference seen is
        the clock offset plus the fastest delivery, i.e. the best estimate."""
        if not isinstance(t, (int, float)):
            return
        with self.lock:
            if self.run is not None:
                self.run["offset"] = min(self.run["offset"], time.time() - t / 1000)

    def tap(self, cmd, t=None):
        """An expert tap on an instruction button (demo and DAgger runs). t is
        the phone's time of the tap in ms."""
        if cmd not in rp.COMMANDS:
            return
        cmd = rp.COMMANDS.index(cmd)
        finished = None
        self.clock(t)
        with self.lock:
            run = self.run
            if run is None or run["mode"] == "guide":
                return
            if run["started_at"] is None and cmd == rp.ARRIVE:
                return
            now = time.time()
            first = run["started_at"] is None
            phone = t / 1000 if isinstance(t, (int, float)) else None
            run["taps"].append({"arrived": now - (run["started_at"] or now), "phone": phone, "cmd": cmd})
            last_cmd, last_at = run["last_tap"]
            run["last_tap"] = (cmd, now)
            if cmd in rp.TURNS and cmd == last_cmd and now - last_at < DOUBLE_TAP:
                return
            if rp.accepts(run["expert_seq"], cmd):   # e.g. Forward while already going forward: no-op
                run["expert_seq"].append(cmd)
                if run["mode"] == "demo":
                    run["tracker"].route.append(cmd)
            if first:
                self._begin(now)
            elif cmd == rp.ARRIVE:
                # one last decision, on the step onto the finish
                run["tracker"].step()
                self._decide()
                finished, self.run = run, None
        if finished:
            self._save(finished)
            self.push_status()
            self.train_async()
        else:
            self.push_live()

    def on_sample(self, s):
        with self.lock:
            run = self.run
            if run is not None and run["started_at"] is not None and len(run["samples"]) < MAX_SAMPLES:
                run["samples"].append(s)

    def on_steps(self, added: float):
        """Called about twice a second with the steps the live counter just added."""
        ended = False
        with self.lock:
            run = self.run
            if run is None or run["started_at"] is None:
                return
            run["progress"] += added
            t = run["tracker"]
            while run["progress"] >= t.total + 1 and self.run is run:
                t.step()
                self._decide()
            ended = self.run is not run
        if ended:
            self.push_status()
        self.send("route_live", self.live() if not ended else {"mode": "guide", "arrived": True})

    def _decide(self):
        """One decision of the guide at the current counted step."""
        run = self.run
        t = run["tracker"]
        state = t.state()
        e = len(run["expert_seq"])
        before = t.g
        if run["mode"] == "demo":
            while t.g < e:
                t.advance()
        else:
            run["p"] = run["policy"].p_advance(state)
            if run["p"] > 0.5:
                t.advance()
        if run["mode"] != "guide":
            run["decisions"].append({**state, "e": e, "time": round(time.time() - run["started_at"], 3),
                                     **({"p": round(run["p"], 4)} if run["p"] is not None else {})})
        if t.g != before:
            run["events"].append((len(run["samples"]), t.cmd))
        if run["mode"] == "guide" and t.cmd == rp.ARRIVE:
            run["arrived"] = True
            self.run = None

    def stop(self):
        """Stop guiding (guide runs). Demo and DAgger runs end with 'Arrived'."""
        with self.lock:
            if self.run is not None and self.run["mode"] == "guide":
                self.run = None
        self.push_status()

    def cancel(self):
        with self.lock:
            self.run = None
        self.push_status()

    # ---------- files ----------

    def _save(self, run):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name, n = f"{run['mode']}_{stamp}.csv", 1
        while (self.folder / name).exists():          # two runs saved within one second
            n += 1
            name = f"{run['mode']}_{stamp}-{n}.csv"
        relabel(run)
        samples = np.array(run["samples"], dtype=float).reshape(-1, 6)
        tap_col = np.zeros((len(samples), 1))
        for tp in run["taps"]:
            if len(samples):
                tap_col[min(int(tp["at"] * SAMPLE_RATE_HZ), len(samples) - 1)] = tp["cmd"] + 1
        np.savetxt(self.folder / name, np.hstack([samples, tap_col]), delimiter=",", fmt="%.4f",
                   header=",".join(CHANNELS + ["tap"]), comments="")
        meta = {
            "version": VERSION, "kind": run["mode"], "start": START, "end": END, "commands": rp.COMMANDS,
            "seconds": round(time.time() - run["started_at"], 1),
            "steps": run["tracker"].total,
            "sequence": [rp.COMMANDS[c] for c in run["expert_seq"]],
            # every tap: seconds from the start (when it was made), instruction, how late it reached the board
            "taps": [[round(tp["at"], 2), rp.COMMANDS[tp["cmd"]], round(tp["delay"], 2)] for tp in run["taps"]],
            "max_tap_delay": round(max([tp["delay"] for tp in run["taps"]], default=0.0), 2),
            "guide_events": [[i, rp.COMMANDS[c]] for i, c in run["events"]],
            # one per counted step: the guide's state (g, since, total) and how many
            # instructions the expert had given (e); the label is e > g
            "decisions": run["decisions"],
        }
        if run["mode"] == "dagger":
            meta["guide_route"] = [rp.COMMANDS[c] for c in run["policy"].route]
        (self.folder / name).with_suffix(".json").write_text(json.dumps(meta))
        self.logger.info(f"Saved route run {name}: {meta['steps']} steps, {len(meta['sequence'])} instructions, "
                         f"taps up to {meta['max_tap_delay']} s late")

    def load_runs(self) -> list[dict]:
        runs = []
        for path in sorted(self.folder.glob("*.json")):
            if not NAME_RE.fullmatch(path.name):
                continue
            try:
                meta = json.loads(path.read_text())
                run = {"name": path.with_suffix(".csv").name, "kind": meta["kind"],
                       "sequence": [rp.COMMANDS.index(c) for c in meta["sequence"]],
                       "decisions": meta["decisions"], "seconds": meta["seconds"], "steps": meta["steps"],
                       "max_tap_delay": meta.get("max_tap_delay")}
                if "guide_route" in meta:
                    run["guide_route"] = [rp.COMMANDS.index(c) for c in meta["guide_route"]]
                if meta.get("version", 1) < 2:
                    upgrade(run)
                runs.append(run)
            except Exception as e:
                self.logger.warning(f"Skipping {path.name}: {e}")
        return runs

    def list_runs(self) -> tuple[list[dict], list[str] | None]:
        """Rows for the page, and the route the runs agree on."""
        runs = self.load_runs()
        try:
            route = rp.canonical_route(runs)
            usable = {r["name"] for r in rp.matching(runs, route)}
        except ValueError:
            route, usable = None, set()
        rows = []
        for r in runs:
            row = {"name": r["name"], "kind": r["kind"], "seconds": r["seconds"], "steps": r["steps"],
                   "max_tap_delay": r.get("max_tap_delay"),
                   "used": r["name"] in usable, "sequence": [rp.COMMANDS[c] for c in r["sequence"]]}
            dec = r["decisions"]
            if r["kind"] == "dagger" and len(dec) > 1:
                # after each decision, was the guide at the same point of the route as you?
                row["agreement"] = float(np.mean([b["g"] == a["e"] for a, b in zip(dec, dec[1:])]))
            rows.append(row)
        return rows, [rp.COMMANDS[c] for c in route] if route else None

    def path_for(self, name: str) -> Path:
        if not NAME_RE.fullmatch(name) or not (self.folder / name).exists():
            raise HTTPException(404)
        return self.folder / name

    def delete(self, name: str):
        if not NAME_RE.fullmatch(name):
            return
        for p in (self.folder / name).with_suffix(".csv"), (self.folder / name).with_suffix(".json"):
            p.unlink(missing_ok=True)
        self.train_async()

    # ---------- training ----------

    def train_async(self, score_it=False):
        with self.lock:
            if self.training["state"] == "training":
                self.training["again"] = True    # data changed mid-training: go again after
                self.training["score"] = self.training.get("score") or score_it
                return
            self.training = {"state": "training", "progress": 0.0, "score": score_it}
        self.push_status()
        threading.Thread(target=self._train, daemon=True).start()

    def _train(self):
        """Retrain on every saved walk. If the walks change while it trains,
        the result is thrown away and it trains again."""
        while True:
            def progress(fraction, loss):
                self.training.update(progress=fraction, loss=loss)
                self.send("route_training", self.training)

            def fitted(policy):
                # usable straight away; the leave-one-out scores follow
                with self.lock:
                    if self.training.get("again"):
                        return
                    self.policy = policy
                    policy.save(self.policy_path)
                self.push_status()

            runs = self.load_runs()
            policy, error = None, None
            try:
                if any(r["kind"] == "demo" for r in runs):
                    policy = rp.train(runs, progress, fitted, score_it=self.training.get("score", False))
            except Exception as e:
                self.logger.exception("Route policy training failed")
                error = str(e)
            with self.lock:
                if self.training.get("again"):
                    self.training = {"state": "training", "progress": 0.0, "score": self.training.get("score")}
                    continue
                if error is None:
                    self.policy = policy
                    if policy:
                        policy.save(self.policy_path)
                        self.logger.info(f"Route policy trained: {policy.report.get('bc')}")
                    else:
                        self.policy_path.unlink(missing_ok=True)
                self.training = {"state": "error", "error": error} if error else {"state": "idle"}
                break
        self.push_status()


def upgrade(run):
    """Convert a walk saved before turns became one-off instructions. Back
    then Forward was tapped again after every turn; those taps are dropped,
    and the counts in each step (e, g, since) are redone to match."""
    def renumber(seq):
        keep = rp.keep_mask(seq)
        count = np.concatenate([[0], np.cumsum(keep)]).astype(int)
        return [c for c, k in zip(seq, keep) if k], count

    run["sequence"], e_count = renumber(run["sequence"])
    if run["kind"] == "dagger":
        run["guide_route"], g_count = renumber(run["guide_route"])
    else:
        g_count = e_count                 # on an expert walk the guide follows the taps
    dec = run["decisions"] = [dict(d) for d in run["decisions"]]
    for d in dec:
        d["e"] = int(e_count[min(d["e"], len(e_count) - 1)])
        d["g"] = int(g_count[min(d["g"], len(g_count) - 1)])
    last_advance = 0                      # "since" restarts at the step where the guide moved on
    for i, d in enumerate(dec):
        d["since"] = d["total"] - last_advance
        if i + 1 < len(dec) and dec[i + 1]["g"] > d["g"]:
            last_advance = d["total"]


def relabel(run):
    """Put every tap back at the moment it was made (phone clock + offset),
    then redo the instruction sequence and each step's label from those
    times. A delayed tap would otherwise teach the guide to be late."""
    start, offset = run["started_at"], run["offset"]
    for tp in run["taps"]:
        at = tp["arrived"]
        if tp["phone"] is not None and offset != float("inf"):
            at = min(max(tp["phone"] + offset - start, 0.0), at)   # never before the start, never after it arrived
        tp["at"], tp["delay"] = at, tp["arrived"] - at
    seq, times, last = [], [], (None, float("-inf"))
    for tp in sorted(run["taps"], key=lambda tp: tp["at"]):
        c, double = tp["cmd"], tp["cmd"] in rp.TURNS and tp["cmd"] == last[0] and tp["at"] - last[1] < DOUBLE_TAP
        last = (c, tp["at"])
        if not double and rp.accepts(seq, c):
            seq.append(c)
            times.append(tp["at"])
    for d in run["decisions"]:
        d["e"] = sum(t <= d["time"] + 1e-3 for t in times)   # decision times are rounded to ms
    if run["mode"] == "demo":                 # on an expert walk the guide just follows the taps
        g, last_advance = 0, 0
        for d in run["decisions"]:
            d["g"], d["since"] = g, d["total"] - last_advance
            if d["e"] > g:
                g, last_advance = d["e"], d["total"]
    run["expert_seq"] = seq
