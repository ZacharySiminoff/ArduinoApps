"""On-device LLM planner: natural language -> plan.

Talks to the llama.cpp server the arduino:llm brick starts
(OpenAI-compatible, http://llamacpp-models-runner:9999/v1).

The model writes a short one-line plan in a tiny language, constrained by a
grammar, e.g.

    find person ; approach person ; spin left 1 ; say "I am done!" to fred

which is ~4x fewer tokens than JSON (generation is only ~3 tokens/s on this
CPU). parse_dsl() turns it into the plan dict that plan.validate_plan()
checks. The grammar only fixes the *shape*: numbers and targets are left open
on purpose, so "spin 500 times" comes out as "spin left 500" and gets
rejected by the validator instead of being silently squeezed into range.
"""
import json
import re
import time
import urllib.error
import urllib.request

BASE_URL = "http://llamacpp-models-runner:9999/v1"
DEFAULT_MODEL = "gemma-3-1b-it-Q4_0"

SYSTEM_PROMPT = """You control a small robot dog with two wheels and a camera. Turn the user's command into a plan line.

Plan language (steps separated by " ; ", in the order asked):
spin left N / spin right N   turn in place N times (clockwise = right, counterclockwise = left, default left 1)
find person                  look around for a person
approach person              go up to the person ("come here", "come", "go to them")
follow person N              follow the person for N seconds (default 10)
stay N                       sit still for N seconds (default 5)
say "TEXT"                   send a message; TEXT = the words the user wants said
show "TEXT"                  write TEXT on the dog's LED screen (screen, display, matrix, lights)
yaw                          report the dog's heading / angle / yaw
see                          report what the camera sees
Add "to TOPIC" after say / yaw / see ONLY if the user names a topic or channel.
NONE unsupported             if the dog can't do it (it has no arms or mouth, cannot drive a distance, cannot change motor settings)
NONE clarify                 if the command is unclear

Copy numbers exactly as the user gives them, even if they are large."""

FEW_SHOT = [
    ("turn left", "spin left 1"),
    ("spin to the right three times", "spin right 3"),
    ("turn around twice", "spin left 2"),
    ("do two circles to the right", "spin right 2"),
    ("do a clockwise circle", "spin right 1"),
    ("come", "approach person"),
    ("walk over to me", "approach person"),
    ("search for a human", "find person"),
    ("follow me around for 6 seconds", "follow person 6"),
    ("follow him", "follow person 10"),
    ("wait", "stay 5"),
    ("lie down for 20 seconds", "stay 20"),
    ("which way are you facing?", "yaw"),
    ("tell me what is in front of you", "see"),
    ("what's that over there?", "see"),
    ("report your yaw on topic abc/def", "yaw to abc/def"),
    ('say "hello world"', 'say "hello world"'),
    ("show hello on your screen", 'show "hello"'),
    ('display "GO TEAM" on the leds', 'show "GO TEAM"'),
    ("write hi on your display then spin left", 'show "hi" ; spin left 1'),
    ('find someone, go to them and then say "hi there" on topic bob',
     'find person ; approach person ; say "hi there" to bob'),
    ("spin right once, then tell me you finished", 'spin right 1 ; say "I finished"'),
    ("bark at the mailman", "NONE unsupported"),
    ("fly to the moon", "NONE unsupported"),
    ("go forward 3 feet", "NONE unsupported"),
    ("blorp", "NONE clarify"),
]

GRAMMAR = r'''
root   ::= none | step (" ; " step){0,5}
none   ::= "NONE " ("unsupported" | "clarify")
step   ::= spin | find | appr | follow | stay | say | show | yaw | see
spin   ::= "spin " ("left" | "right") " " num
find   ::= "find " word
appr   ::= "approach " word
follow ::= "follow " word " " num
stay   ::= "stay " num
say    ::= "say \"" [^"\n]{1,200} "\"" to?
show   ::= "show \"" [^"\n]{1,60} "\""
yaw    ::= "yaw" to?
see    ::= "see" to?
to     ::= " to " [A-Za-z0-9_/.$#+-]{1,100}
num    ::= [0-9]{1,5}
word   ::= [a-z]{1,20}
'''

_STEP_RES = [
    (re.compile(r"^spin (left|right) (\d+)$"), lambda m: {"skill": "spin", "direction": m[1], "turns": int(m[2])}),
    (re.compile(r"^find ([a-z]+)$"), lambda m: {"skill": "find", "target": m[1]}),
    (re.compile(r"^approach ([a-z]+)$"), lambda m: {"skill": "approach", "target": m[1]}),
    (re.compile(r"^follow ([a-z]+) (\d+)$"), lambda m: {"skill": "follow", "target": m[1], "seconds": int(m[2])}),
    (re.compile(r"^stay (\d+)$"), lambda m: {"skill": "stay", "seconds": int(m[1])}),
    (re.compile(r'^say "([^"\n]+)"(?: to (\S+))?$'),
     lambda m: {"skill": "report", "message": m[1], **({"topic": m[2]} if m[2] else {})}),
    (re.compile(r'^show "([^"\n]+)"$'), lambda m: {"skill": "display", "text": m[1]}),
    (re.compile(r"^yaw(?: to (\S+))?$"), lambda m: {"skill": "report_yaw", **({"topic": m[1]} if m[1] else {})}),
    (re.compile(r"^see(?: to (\S+))?$"), lambda m: {"skill": "report_seen", **({"topic": m[1]} if m[1] else {})}),
]


def parse_dsl(line):
    """Plan line -> plan dict (unvalidated). Raises ValueError on anything unexpected."""
    line = line.strip()
    m = re.match(r"^NONE (unsupported|clarify)$", line)
    if m:
        return {"steps": [], "reason": m[1]}
    steps = []
    for part in line.split(" ; "):
        for rx, build in _STEP_RES:
            mm = rx.match(part.strip())
            if mm:
                steps.append(build(mm))
                break
        else:
            raise ValueError(f"can't parse step {part!r}")
    return {"steps": steps}


def to_dsl(plan):
    """Plan dict -> plan line (for few-shot formatting and logs)."""
    if not plan["steps"]:
        return f"NONE {plan.get('reason', 'unsupported')}"
    out = []
    for s in plan["steps"]:
        k, to = s["skill"], f" to {s['topic']}" if s.get("topic") else ""
        out.append({"spin": lambda: f"spin {s['direction']} {s['turns']}",
                    "find": lambda: f"find {s['target']}",
                    "approach": lambda: f"approach {s['target']}",
                    "follow": lambda: f"follow {s['target']} {s['seconds']:g}",
                    "stay": lambda: f"stay {s['seconds']:g}",
                    "report": lambda: f'say "{s["message"]}"{to}',
                    "display": lambda: f'show "{s["text"]}"',
                    "report_yaw": lambda: f"yaw{to}",
                    "report_seen": lambda: f"see{to}"}[k]())
    return " ; ".join(out)


def build_messages(text):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in FEW_SHOT:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": text})
    return msgs


class LlmPlanner:
    def __init__(self, model=DEFAULT_MODEL, base_url=BASE_URL, timeout=90, max_tokens=80):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.last_stats = None

    def _post(self, path, body):
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    def plan(self, text):
        """Return (plan_dict, raw_line). Raises on transport errors or unparsable output."""
        t0 = time.monotonic()
        out = self._post("/chat/completions", {
            "model": self.model,
            "messages": build_messages(text[:500]),
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "grammar": GRAMMAR,
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        })
        raw = (out["choices"][0]["message"]["content"] or "").strip()
        timings = out.get("timings", {})
        self.last_stats = {"seconds": round(time.monotonic() - t0, 2),
                           "prompt_tokens": out.get("usage", {}).get("prompt_tokens"),
                           "completion_tokens": out.get("usage", {}).get("completion_tokens"),
                           "prompt_cached": timings.get("cache_n"),
                           "prompt_tps": round(timings.get("prompt_per_second", 0), 1),
                           "gen_tps": round(timings.get("predicted_per_second", 0), 1)}
        return parse_dsl(raw), raw

    def warm_up(self):
        """Load the model and cache the long prompt so real commands only process the new words."""
        normal, self.timeout = self.timeout, 300   # first load + long prompt can take minutes
        try:
            self.plan("stay")
            return True
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
            return False
        finally:
            self.timeout = normal
