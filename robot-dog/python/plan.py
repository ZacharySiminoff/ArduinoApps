"""Plan schema + semantic validation. Pure Python.

A plan is {"steps": [ {"skill": ..., <args>}, ... ]} or
{"steps": [], "reason": "unsupported" | "clarify"}.

Validation fails closed: unknown skills/keys, wrong types (bools are not
numbers), out-of-range values, bad topics, too many steps or too long a plan
are rejected, never silently fixed.
"""
import math
import re

MAX_STEPS = 4
MAX_PLAN_SECONDS = 60.0

TARGETS = ("person",)          # "ball" only once a detector can see balls
DIRECTIONS = ("left", "right")

_TOPIC_RE = re.compile(r"^[A-Za-z0-9_\-./]{1,100}$")


class PlanError(ValueError):
    pass


def _int(v, lo, hi, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or isinstance(v, float) and (
            not math.isfinite(v) or v != int(v)):
        raise PlanError(f"{name} must be a whole number")
    v = int(v)
    if not lo <= v <= hi:
        raise PlanError(f"{name} must be {lo}..{hi}")
    return v


def _num(v, lo, hi, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise PlanError(f"{name} must be a number")
    if not lo <= v <= hi:
        raise PlanError(f"{name} must be {lo}..{hi}")
    return float(v)


def _enum(v, options, name):
    if v not in options:
        raise PlanError(f"{name} must be one of {', '.join(options)}")
    return v


def _text(v, lo, hi, name):
    if not isinstance(v, str):
        raise PlanError(f"{name} must be text")
    v = v.strip()
    if not lo <= len(v) <= hi:
        raise PlanError(f"{name} must be {lo}..{hi} characters")
    return v


def make_topic_check(forbidden):
    """Topic validator: literal topic, no wildcards/$SYS, not one of ours we listen on."""
    forbidden = set(forbidden)

    def check(v, name="topic"):
        if not isinstance(v, str) or not _TOPIC_RE.match(v) or v.startswith("$") \
                or "//" in v or v.startswith("/") or v.endswith("/"):
            raise PlanError(f"{name} is not an allowed topic")
        if v in forbidden:
            raise PlanError(f"{name} cannot be a command topic")
        return v
    return check


# skill -> {arg: (required, validator(value, topic_check)) }, and estimated seconds
SKILLS = {
    "spin": {"args": {"direction": (True, lambda v, t: _enum(v, DIRECTIONS, "direction")),
                      "turns": (True, lambda v, t: _int(v, 1, 2, "turns"))},
             "seconds": lambda a: 10.0 * a["turns"]},
    "find": {"args": {"target": (True, lambda v, t: _enum(v, TARGETS, "target"))},
             "seconds": lambda a: 30.0},
    "approach": {"args": {"target": (True, lambda v, t: _enum(v, TARGETS, "target"))},
                 "seconds": lambda a: 15.0},
    "follow": {"args": {"target": (True, lambda v, t: _enum(v, TARGETS, "target")),
                        "seconds": (True, lambda v, t: _num(v, 1, 15, "seconds"))},
               "seconds": lambda a: a["seconds"]},
    "stay": {"args": {"seconds": (True, lambda v, t: _num(v, 1, 30, "seconds"))},
             "seconds": lambda a: a["seconds"]},
    "display": {"args": {"text": (True, lambda v, t: _text(v, 1, 40, "text"))},
                "seconds": lambda a: 1.5 + 0.5 * len(a["text"])},
    "report": {"args": {"message": (True, lambda v, t: _text(v, 1, 200, "message")),
                        "topic": (False, lambda v, t: t(v))},
               "seconds": lambda a: 0.0},
    "report_yaw": {"args": {"topic": (False, lambda v, t: t(v))},
                   "seconds": lambda a: 0.0},
    "report_seen": {"args": {"topic": (False, lambda v, t: t(v))},
                    "seconds": lambda a: 0.0},
    "stop": {"args": {}, "seconds": lambda a: 0.0},
}

MOTION_SKILLS = {"spin", "find", "approach", "follow"}


def validate_plan(obj, topic_check):
    """Return (steps, reason). steps == [] means no action; reason explains.
    Raises PlanError if the plan is malformed or unsafe."""
    if not isinstance(obj, dict) or "steps" not in obj:
        raise PlanError("plan must be an object with 'steps'")
    extra = set(obj) - {"steps", "reason"}
    if extra:
        raise PlanError(f"unknown plan fields: {', '.join(sorted(extra))}")
    steps = obj["steps"]
    if not isinstance(steps, list):
        raise PlanError("steps must be a list")
    if not steps:
        reason = obj.get("reason")
        if reason not in ("unsupported", "clarify"):
            raise PlanError("empty plan needs reason 'unsupported' or 'clarify'")
        return [], reason
    if len(steps) > MAX_STEPS:
        raise PlanError(f"at most {MAX_STEPS} steps")

    out, total = [], 0.0
    for i, st in enumerate(steps, 1):
        if not isinstance(st, dict):
            raise PlanError(f"step {i} must be an object")
        name = st.get("skill")
        if name not in SKILLS:
            raise PlanError(f"step {i}: unknown skill {name!r}")
        spec = SKILLS[name]["args"]
        unknown = set(st) - {"skill"} - set(spec)
        if unknown:
            raise PlanError(f"step {i} ({name}): unknown fields {', '.join(sorted(unknown))}")
        clean = {"skill": name}
        for arg, (required, check) in spec.items():
            if arg not in st:
                if required:
                    raise PlanError(f"step {i} ({name}): missing {arg}")
                continue
            try:
                clean[arg] = check(st[arg], topic_check)
            except PlanError as e:
                raise PlanError(f"step {i} ({name}): {e}")
        total += SKILLS[name]["seconds"](clean)
        out.append(clean)

    if any(s["skill"] == "stop" for s in out) and len(out) > 1:
        raise PlanError("stop must be on its own")
    if total > MAX_PLAN_SECONDS:
        raise PlanError(f"plan too long (~{total:.0f} s > {MAX_PLAN_SECONDS:.0f} s)")
    return out, None


def needs_motion(steps):
    return any(s["skill"] in MOTION_SKILLS for s in steps)


_QUOTE_RE = re.compile(r"[\"“”]([^\"“”]+)[\"“”]")


def check_grounded(steps, text):
    """Reject plan details the user never said (models invent topics/messages).

    - Every report topic must appear literally in the command text.
    - If the command quotes text, every report message must be one of the quotes.
    Raises PlanError.
    """
    lowered = text.lower()
    quotes = [q.strip() for q in _QUOTE_RE.findall(text)]
    for i, s in enumerate(steps, 1):
        topic = s.get("topic")
        if topic is not None and not re.search(r"(?<![\w/.-])" + re.escape(topic.lower()) + r"(?![\w/-])",
                                               lowered):
            raise PlanError(f"step {i} ({s['skill']}): topic {topic!r} was not in the command")
        if s["skill"] == "report" and quotes and s["message"] not in quotes:
            raise PlanError(f"step {i} (report): message doesn't match the quoted text")
        if s["skill"] == "display":
            if quotes and s["text"] not in quotes:
                raise PlanError(f"step {i} (display): text doesn't match the quoted text")
            if not quotes and s["text"].lower() not in lowered:
                raise PlanError(f"step {i} (display): text {s['text']!r} was not in the command")
