"""Keyword planner: text -> plan dict. A stand-in for the on-device LLM
(milestone M3: test the whole MQTT -> plan -> skills path without a model),
and a fallback later. Output still goes through plan.validate_plan.
"""
import re

_NUM_WORDS = {"one": 1, "once": 1, "a": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3,
              "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "fifteen": 15, "twenty": 20, "thirty": 30}

_SPLIT_RE = re.compile(r"\s*(?:,\s*and then|,\s*then|,\s*and\b|,|\band then\b|\bthen\b|\bafter that\b|;|\.(?=\s|$))\s*",
                       re.I)


# greetings / politeness on their own ("hey buddy, ...", "..., please")
_FILLER_RE = re.compile(r"^\W*(?:(?:hey|hi|hello|ok|okay|yo|please|good|boy|girl|buddy|doggy|doggo|pup|puppy|"
                        r"dog|now|so|well|alright)\W*)+$", re.I)


def _number(text, default=None):
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        v = float(m.group(1))
        return int(v) if v == int(v) else v
    for w, v in _NUM_WORDS.items():
        if re.search(rf"\b{w}\b", text):
            return v
    return default


def _topic(text):
    m = re.search(r"\b(?:on|to|in)\s+(?:the\s+)?(?:topic|channel)\s+[\"']?([^\s\"']+)[\"']?", text, re.I)
    if not m:
        m = re.search(r"\b(?:topic|channel)\s+[\"']?([^\s\"']+)[\"']?", text, re.I)
    return m.group(1).rstrip(".,!?") if m else None


def _quoted(text):
    m = re.search(r"[\"“']([^\"”']+)[\"”']", text)
    return m.group(1) if m else None


def _target(c):
    if re.search(r"\b(ball|toy)\b", c):
        return "ball"     # rejected by the validator until a ball detector exists
    return "person"


def _clause(c):
    raw = c
    c = c.lower().strip()
    if not c:
        return None
    topic = _topic(raw)
    if re.search(r"\b(yaw|heading|angle|orientation)\b", c):
        st = {"skill": "report_yaw"}
        return {**st, "topic": topic} if topic else st
    if re.search(r"\bwhat (do|can) you see\b|\bwhat'?s in front\b|\bwhat are you looking at\b", c):
        st = {"skill": "report_seen"}
        return {**st, "topic": topic} if topic else st
    if re.search(r"\b(show|display|screen|leds?|matrix)\b", c) and not re.search(r"\bshow me\b", c):
        txt = _quoted(raw)
        if txt is None:
            m = re.search(r"\b(?:show|display|write|put)\s+(.+?)(?:\s+(?:on|to)\s+(?:your|the)\s+"
                          r"(?:screen|display|leds?|matrix|lights?))?$", raw, re.I)
            txt = m.group(1).strip().rstrip(".!?") if m else None
        return {"skill": "display", "text": txt} if txt else {"clarify": True}
    if re.search(r"\b(tell|say|report|send|publish|post|message)\b", c):
        msg = _quoted(raw)
        if msg is None:
            m = re.search(r"\b(?:tell\s+(?:me|us|them|him|her)|say|report|send|publish|post)\s+(?:that\s+)?(.+)", raw,
                          re.I)
            msg = m.group(1) if m else None
            if msg and topic:
                msg = re.split(r"\s+(?:on|to|in)\s+(?:the\s+)?(?:topic|channel)\b", msg, flags=re.I)[0]
        if not msg:
            return {"clarify": True}
        st = {"skill": "report", "message": msg.strip().rstrip(".")}
        return {**st, "topic": topic} if topic else st
    if re.search(r"\b(spin|turn around|circle|circles|rotate|twirl)\b", c):
        direction = "right" if re.search(r"\b(right|clockwise)\b", c) and "counter" not in c \
            and "anti" not in c else "left"
        return {"skill": "spin", "direction": direction, "turns": _number(c, 1)}
    if re.search(r"\bfollow\b", c):
        return {"skill": "follow", "target": _target(c), "seconds": _number(c, 10)}
    if re.search(r"\b(find|look for|search|seek|where is|where's)\b", c):
        return {"skill": "find", "target": _target(c)}
    if re.search(r"\b(approach|come|go to|walk to|drive to|get closer)\b", c):
        return {"skill": "approach", "target": _target(c)}
    if re.search(r"\b(stay|sit|wait|hold still|lie down|don't move)\b", c):
        return {"skill": "stay", "seconds": _number(c, 5)}
    return None


def plan_command(text):
    """Return a plan dict (not yet validated)."""
    text = (text or "").strip()
    if not text:
        return {"steps": [], "reason": "clarify"}
    # don't split inside quotes
    quoted = {}

    def stash(m):
        key = f"\x00{len(quoted)}\x00"
        quoted[key] = m.group(0)
        return key
    masked = re.sub(r"[\"“][^\"”]*[\"”]", stash, text)
    steps = []
    for part in _SPLIT_RE.split(masked):
        # "find a person and approach them": split on 'and' only between two actions
        for sub in re.split(r"\s+and\s+(?=(?:approach|come|follow|spin|turn|find|tell|say|report|stay|sit)\b)",
                            part, flags=re.I):
            for k, v in quoted.items():
                sub = sub.replace(k, v)
            if not sub.strip() or _FILLER_RE.match(sub):
                continue
            st = _clause(sub)
            if st is None:
                return {"steps": [], "reason": "unsupported"}
            if st.get("clarify"):
                return {"steps": [], "reason": "clarify"}
            steps.append(st)
    return {"steps": steps} if steps else {"steps": [], "reason": "unsupported"}
