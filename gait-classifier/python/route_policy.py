"""Route guide policy: behaviour cloning and DAgger on top of the step counter.

The guide never looks at raw IMU data, which is noisy. All it knows is what
the trained step counter reports, turned into three numbers at every counted
step:

  g      how many of the route's instructions it has given so far
  since  steps since it gave the current instruction
  total  steps since leaving the start (Burden)

The route is the sequence of instructions the expert tapped on the way, e.g.
forward, left, upstairs, right, forward, ..., arrived. That sequence comes
straight from the expert walks. Forward / upstairs / downstairs say what to
keep doing, so tapping one only counts when it changes what you're doing.
Left and right are one-off instructions given at the corner; afterwards you
carry on as before (forward, or upstairs on a stair landing). What the network learns is
WHEN to give the next one: at every counted step it outputs the probability
that the expert would move on to the next instruction now. Over 0.5 it does.

Why "when" and not "which": an earlier version let the network pick any
instruction at every step. Under DAgger it learned to take instructions back
and repeat them, because the step counter can't tell "the guide was early"
from "the corner is really here". Walking the fixed sequence, the guide can
be early or late but can't flicker, skip or go backwards.

Behaviour cloning: on an expert walk the guide simply follows the expert's
taps, so each counted step gives one (state, "next now?") pair.

DAgger: a cloned policy has only seen states produced by the expert's own
timing. Once it is a few steps late on one instruction, "since" is off for
the next one too, and it ends up in states it has never seen. In a DAgger run
the trained policy does the guiding, so the states are the ones IT produces,
while the expert keeps tapping what the instruction should be. At each step
the label is "advance" if the expert is further along the route than the
guide, else "wait". Those pairs are added to the data set and the policy is
retrained. "Advance" is a rare label, so plain cloning tends to move on a
step or two late; the overdue states a late guide visits are exactly what
DAgger labels, which pulls the timing back in (seen in simulated walks).
"""
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COMMANDS = ["forward", "left", "right", "up", "down", "arrive"]
ARRIVE = COMMANDS.index("arrive")
NONE = -1                     # nothing shown yet
MAX_SEG = 48                  # longest route (in instructions) the policy can handle
SINCE_SCALE = 50.0            # feature scaling (steps)
TOTAL_SCALE = 500.0
HIDDEN = 64
ITERATIONS = 500              # final policy (no better past ~400 in simulated walks)
EVAL_ITERATIONS = 400         # each leave-one-run-out fold
ON_TIME = 3                   # within +-3 steps of the expert counts as on time
WAY_OFF = 15                  # further off than this (or never given) counts as way off
N_FEATURES = MAX_SEG + 2

MODES = {COMMANDS.index(c) for c in ("forward", "up", "down")}   # last until the next one
TURNS = {COMMANDS.index(c) for c in ("left", "right")}           # one-off, at the corner


def mode_after(route, g: int) -> int:
    """What the walker is doing after the first g instructions: the last
    forward / upstairs / downstairs given (turns don't change it)."""
    return next((c for c in reversed(route[:g]) if c in MODES), NONE)


def accepts(seq, cmd: int) -> bool:
    """Does tapping cmd add an instruction? A turn always does; forward /
    upstairs / downstairs only if it changes what you're doing."""
    return cmd not in MODES or mode_after(seq, len(seq)) != cmd


def keep_mask(taps) -> list[bool]:
    """Which instructions of an old-style sequence (where Forward was tapped
    again after every turn) are still instructions under the rules above."""
    out, keep = [], []
    for c in taps:
        keep.append(accepts(out, c))
        if keep[-1]:
            out.append(c)
    return keep


class Tracker:
    """The guide's state, updated once per counted step."""

    def __init__(self, route):
        self.route = list(route)
        self.g, self.since, self.total = 0, 0, 0

    @property
    def cmd(self) -> int:
        """The last instruction given."""
        return self.route[self.g - 1] if self.g else NONE

    @property
    def mode(self) -> int:
        return mode_after(self.route, self.g)

    @property
    def finished(self) -> bool:
        return self.g >= len(self.route)

    def state(self) -> dict:
        return {"g": self.g, "since": self.since, "total": self.total}

    def step(self):
        self.total += 1
        self.since += 1

    def advance(self):
        if not self.finished:
            self.g += 1
            self.since = 0


def features(states) -> np.ndarray:
    x = np.zeros((len(states), N_FEATURES), dtype=np.float32)
    for i, s in enumerate(states):
        x[i, min(s["g"], MAX_SEG - 1)] = 1
        x[i, -2] = s["since"] / SINCE_SCALE
        x[i, -1] = s["total"] / TOTAL_SCALE
    return x


class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RoutePolicy:
    def __init__(self, net: PolicyNet, route: list[int], report: dict | None = None):
        self.net = net.eval()
        self.route = list(route)
        self.report = report or {}
        # one decision at a time is ~100x faster in numpy than through torch on the board
        self.layers = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                       for m in net.net if isinstance(m, nn.Linear)]

    def p_advance(self, state: dict) -> float:
        if state["g"] >= len(self.route):
            return 0.0
        h = features([state])[0]
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return float(1 / (1 + np.exp(-h[0])))

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "route": self.route, "report": self.report}, path)

    @classmethod
    def load(cls, path) -> "RoutePolicy":
        ck = torch.load(path, weights_only=False)
        net = PolicyNet()
        net.load_state_dict(ck["state"])
        return cls(net, ck["route"], ck["report"])


# ---------- the route ----------

def canonical_route(runs) -> list[int]:
    """The instruction sequence most expert walks agree on (latest wins a tie)."""
    seqs = [tuple(r["sequence"]) for r in runs if r["kind"] == "demo" and r["sequence"]]
    if not seqs:
        raise ValueError("Record an expert walk first.")
    counts = Counter(seqs)
    best = max(counts.values())
    return list(next(s for s in reversed(seqs) if counts[s] == best))


def matching(runs, route) -> list[dict]:
    """Runs usable for training with this route: the expert tapped the same
    sequence, and for DAgger runs the guide was also walking this route."""
    return [r for r in runs if r["sequence"] == route and r.get("guide_route", route) == route]


# ---------- training ----------

def fit(runs, iterations: int, progress=None) -> PolicyNet:
    """Train on every (state, expert says advance?) pair from every run. This is
    the aggregated data set: expert walks plus all DAgger runs."""
    decisions = [d for r in runs for d in r["decisions"]]
    x = torch.from_numpy(features(decisions))
    y = torch.tensor([float(d["e"] > d["g"]) for d in decisions])
    torch.manual_seed(0)
    net = PolicyNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations)
    for it in range(1, iterations + 1):
        loss = F.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if progress and it % 50 == 0:
            progress(it, loss.item())
    return net.eval()


def train(all_runs, progress=None, fitted=None, score_it=True) -> RoutePolicy:
    """all_runs: list of {"name", "kind", "sequence", "decisions", ...}. Picks
    the route, fits the policy on every matching run, then (if score_it)
    scores it by leaving each run out in turn. fitted(policy) is called before
    scoring, so the policy can be used while the (much slower) scoring runs."""
    started = time.time()
    route = canonical_route(all_runs)
    if len(route) > MAX_SEG:
        raise ValueError(f"The route has {len(route)} instructions; at most {MAX_SEG} are supported.")
    runs = matching(all_runs, route)
    folds = len(runs) if len(runs) >= 2 and score_it else 0
    work = ITERATIONS + folds * EVAL_ITERATIONS
    done = [0]

    def tick(base):
        return (lambda it, loss: progress((base + it) / work, loss)) if progress else None

    decisions = [d for r in runs for d in r["decisions"]]
    policy = RoutePolicy(fit(runs, ITERATIONS, tick(0)), route)
    policy.report = summary = dict(
        trained=True,
        route=[COMMANDS[c] for c in route],
        demo_runs=sum(r["kind"] == "demo" for r in runs),
        dagger_runs=sum(r["kind"] == "dagger" for r in runs),
        ignored_runs=[r["name"] for r in all_runs if r not in runs],
        decisions=len(decisions),
        folds=0, scoring=bool(folds), can_score=len(runs) >= 2,
        train_seconds=round(time.time() - started, 1),
    )
    if fitted:
        fitted(policy)
    done[0] = ITERATIONS
    if folds:
        policy.report = {**summary, **evaluate(runs, route, tick, done), "scoring": False,
                         "train_seconds": round(time.time() - started, 1)}
    return policy


# ---------- closed-loop evaluation ----------

def expert_steps(run) -> list[int]:
    """The step at which the expert gave each instruction of the route."""
    out = []
    for d in run["decisions"]:
        while len(out) < d["e"]:
            out.append(d["total"])
    return out


def rollout(advance, route, n_steps: int) -> list[int]:
    """Let a policy guide on its own for n_steps counted steps, feeding its own
    timing back into its state, as it does live. advance(state) -> bool.
    Returns the step at which it gave each instruction."""
    tracker, out = Tracker(route), []
    for k in range(n_steps):
        if k:
            tracker.step()
        if not tracker.finished and advance(tracker.state()):
            tracker.advance()
            out.append(k)
    return out


def score(guide, expert) -> dict:
    """Compare when the guide and the expert gave each instruction."""
    offsets = [g - e for g, e in zip(guide, expert)]
    near = [o for o in offsets if abs(o) <= WAY_OFF]
    return {"instructions": len(expert), "on_time": int(sum(abs(o) <= ON_TIME for o in near)),
            "way_off": len(expert) - len(near), "offsets": near}


def timetable(runs, route):
    """Baseline with no learning and no feedback: at step k, be as far along
    the route as the median training walk was at step k."""
    progress = []
    for r in runs:
        e = {d["total"]: d["e"] for d in r["decisions"]}
        progress.append([e[k] for k in range(max(e) + 1)])

    def advance(state):
        k = state["total"]
        target = np.median([p[k] if k < len(p) else len(route) for p in progress])
        return state["g"] < target
    return advance


def total(rows, key) -> dict:
    s = {f: sum(r[key][f] for r in rows) for f in ("instructions", "on_time", "way_off")}
    offsets = [o for r in rows for o in r[key]["offsets"]]
    s["on_time_rate"] = s["on_time"] / s["instructions"] if s["instructions"] else None
    s["mean_abs_offset"] = float(np.mean(np.abs(offsets))) if offsets else None
    s["mean_offset"] = float(np.mean(offsets)) if offsets else None
    return s


def evaluate(runs, route, tick=None, done=None) -> dict:
    """Leave-one-run-out: train on every other run, then let the policy guide
    through the held-out run's steps by itself and compare with the expert."""
    rows = []
    for i, held in enumerate(runs):
        rest = [r for j, r in enumerate(runs) if j != i]
        true = expert_steps(held)
        if not true:
            continue
        n_steps = max(d["total"] for d in held["decisions"]) + 1
        policy = RoutePolicy(fit(rest, EVAL_ITERATIONS, tick(done[0]) if tick else None), route)
        if done:
            done[0] += EVAL_ITERATIONS
        bc = score(rollout(lambda s: policy.p_advance(s) > 0.5, route, n_steps), true)
        tt = score(rollout(timetable(rest, route), route, n_steps), true)
        rows.append({"name": held["name"], "kind": held["kind"], "bc": bc, "timetable": tt})
    return {"folds": len(rows), "bc": total(rows, "bc"), "timetable": total(rows, "timetable"),
            "runs": [{"name": r["name"], "kind": r["kind"], "instructions": r["bc"]["instructions"],
                      "on_time": r["bc"]["on_time"], "way_off": r["bc"]["way_off"],
                      "timetable_on_time": r["timetable"]["on_time"]} for r in rows]}
