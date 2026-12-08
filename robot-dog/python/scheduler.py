"""Scheduler: the only owner of the active plan and step. Pure Python.

Command lifecycle (published on the response topic as JSON):
  accepted -> running (per step) -> succeeded | failed | cancelled
  rejected (busy, invalid plan, disarmed, unsupported, ...)

Modes (for status): disarmed, idle, planning, executing, stopped.

Rules:
  - One command at a time; a new one while busy is rejected.
  - A failed step halts the plan and zeroes motion; later steps (including a
    planned "I'm done" report) never run.
  - cancel() (STOP) zeroes motion immediately.
"""
import json
import time

from plan import needs_motion
from steps import make_step


class Scheduler:
    def __init__(self, publish, respond, default_report_topic, logger=None, display=None):
        """publish(topic, text): send to any (validated) topic.
        respond(dict): send a lifecycle event to the response topic."""
        self.publish = publish
        self.respond = respond
        self.display = display      # display(text, now) -> time it finishes showing
        self.default_topic = default_report_topic
        self.logger = logger
        self.cmd = None             # {"id", "text", "source", "steps"}
        self.index = 0
        self.step = None
        self.planning = None        # {"id", "text", "since"} while a planner runs
        self.last = None            # summary of the last finished command
        self.next_id = 1

    # ---- state ----
    @property
    def busy(self):
        return self.cmd is not None or self.planning is not None

    def mode(self, armed, stopped):
        if stopped:
            return "stopped"
        if self.planning:
            return "planning"
        if self.cmd:
            return "executing"
        return "idle" if armed else "disarmed"

    def status(self):
        s = {"command_id": None, "command": None, "skill": None, "step": None, "total_steps": None}
        if self.cmd:
            s.update(command_id=self.cmd["id"], command=self.cmd["text"],
                     skill=self.step.name if self.step else None,
                     step=self.index + 1, total_steps=len(self.cmd["steps"]),
                     step_progress=self.step.progress() if self.step else None)
        elif self.planning:
            s.update(command_id=self.planning["id"], command=self.planning["text"])
        s["last_result"] = self.last
        return s

    def new_id(self):
        i = str(self.next_id)
        self.next_id += 1
        return i

    def _log(self, msg):
        if self.logger:
            self.logger.info(msg)

    def _event(self, cid, text, result, **extra):
        ev = {"command_id": cid, "command": text, "result": result, **extra}
        self._log(f"command {cid} {result}: {json.dumps(extra)[:300]}")
        try:
            self.respond(ev)
        except Exception as e:  # noqa: BLE001
            self._log(f"response publish failed: {e}")
        return ev

    # ---- planning (the planner itself runs elsewhere, maybe in a thread) ----
    def begin_planning(self, text, source="mqtt"):
        cid = self.new_id()
        self.planning = {"id": cid, "text": text, "source": source, "since": time.monotonic()}
        return cid

    def end_planning(self):
        p, self.planning = self.planning, None
        return p

    def reject(self, cid, text, reason, **extra):
        self.last = {"command_id": cid, "result": "rejected", "reason": reason}
        return self._event(cid, text, "rejected", reason=reason, **extra)

    # ---- execution ----
    def start(self, cid, text, steps, world, now, armed, source="mqtt", info=None):
        """Start a validated plan. Returns False (and publishes rejected) if it can't run."""
        if self.cmd is not None:
            self.reject(cid, text, "busy")
            return False
        info = info or {}
        if needs_motion(steps) and not armed:
            self.reject(cid, text, "disarmed: motors must be armed locally first", plan=steps, **info)
            return False
        self.cmd = {"id": cid, "text": text, "source": source, "steps": steps}
        self.index = 0
        self._event(cid, text, "accepted", plan=steps, **info)
        self._start_step(world, now)
        return True

    def _start_step(self, world, now):
        args = self.cmd["steps"][self.index]
        self.step = make_step(args, self.publish, self.default_topic, self.display)
        self.step.start(world, now)
        self._event(self.cmd["id"], self.cmd["text"], "running", step=self.index + 1,
                    total_steps=len(self.cmd["steps"]), skill=args["skill"])

    def _finish_cmd(self, result, **extra):
        c = self.cmd
        self.cmd, self.step = None, None
        self.last = {"command_id": c["id"], "result": result, **extra}
        self._event(c["id"], c["text"], result, **extra)

    def tick(self, world, now, armed):
        """Advance the active step. Returns (forward, turn)."""
        if self.cmd is None:
            return 0.0, 0.0
        st = self.step
        if st.motion and not armed:
            st.cancel("disarmed", world, now)
        fwd, turn = (0.0, 0.0) if st.done else st.tick(world, now)
        if not st.done:
            return (fwd, turn) if st.motion else (0.0, 0.0)
        n = len(self.cmd["steps"])
        if not st.ok:
            self._finish_cmd("failed", failed_step=self.index + 1, skill=st.name, reason=st.reason,
                             completed_steps=self.index, total_steps=n, data=st.data)
            return 0.0, 0.0
        self.index += 1
        if self.index >= n:
            self._finish_cmd("succeeded", completed_steps=n, total_steps=n, data=st.data)
            return 0.0, 0.0
        self._start_step(world, now)
        return 0.0, 0.0

    def cancel(self, reason, world, now):
        """Stop everything now. Safe to call any time."""
        if self.planning:
            p = self.end_planning()
            self.last = {"command_id": p["id"], "result": "cancelled", "reason": reason}
            self._event(p["id"], p["text"], "cancelled", reason=reason)
        if self.cmd is not None:
            if self.step and not self.step.done:
                self.step.cancel(reason, world, now)
            self._finish_cmd("cancelled", reason=reason, completed_steps=self.index,
                             total_steps=len(self.cmd["steps"]))
