"""Plan validation + keyword planner:  python -m pytest robot-dog/tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from plan import PlanError, make_topic_check, validate_plan  # noqa: E402
from rules_planner import plan_command  # noqa: E402

CMD = "ME193/q/Zachary/cmd"
STOP = "ME193/q/Zachary/stop"
check = make_topic_check([CMD, STOP])


def valid(obj):
    return validate_plan(obj, check)


# ---------- validator ----------

def test_professor_example():
    steps, reason = valid({"steps": [{"skill": "find", "target": "person"},
                                     {"skill": "approach", "target": "person"},
                                     {"skill": "spin", "direction": "left", "turns": 1},
                                     {"skill": "report", "message": "I am done!", "topic": "fred"}]})
    assert reason is None and len(steps) == 4 and steps[3]["topic"] == "fred"


@pytest.mark.parametrize("plan", [
    {"steps": [{"skill": "spin", "direction": "left", "turns": 500}]},
    {"steps": [{"skill": "spin", "direction": "left", "turns": True}]},         # bool isn't a number
    {"steps": [{"skill": "spin", "direction": "left", "turns": 1.5}]},
    {"steps": [{"skill": "spin", "direction": "left", "turns": float("nan")}]},
    {"steps": [{"skill": "spin", "direction": "up", "turns": 1}]},
    {"steps": [{"skill": "spin", "direction": "left"}]},                         # missing
    {"steps": [{"skill": "spin", "direction": "left", "turns": 1, "speed": 9}]}, # unknown key
    {"steps": [{"skill": "shell", "cmd": "rm -rf /"}]},
    {"steps": [{"skill": "set_pwm", "left": 255}]},
    {"steps": [{"skill": "find", "target": "ball"}]},                            # not enabled
    {"steps": [{"skill": "follow", "target": "person", "seconds": 600}]},
    {"steps": [{"skill": "report", "message": ""}]},
    {"steps": [{"skill": "report", "message": "hi", "topic": "#"}]},
    {"steps": [{"skill": "report", "message": "hi", "topic": "a/+/b"}]},
    {"steps": [{"skill": "report", "message": "hi", "topic": "$SYS/x"}]},
    {"steps": [{"skill": "report", "message": "hi", "topic": CMD}]},
    {"steps": [{"skill": "stop"}, {"skill": "spin", "direction": "left", "turns": 1}]},
    {"steps": [{"skill": "stay", "seconds": 5}] * 5},                            # too many
    {"steps": [{"skill": "find", "target": "person"}, {"skill": "find", "target": "person"},
               {"skill": "approach", "target": "person"}]},                      # > 60 s
    {"steps": []},                                                               # no reason
    {"steps": [], "reason": "because"},
    {"plan": []},
    "spin left",
])
def test_rejects(plan):
    with pytest.raises(PlanError):
        valid(plan)


def test_empty_with_reason():
    assert valid({"steps": [], "reason": "clarify"}) == ([], "clarify")


# ---------- keyword planner (seed commands from the plan) ----------

def steps_for(text):
    return valid(plan_command(text))[0]


@pytest.mark.parametrize("text,expected", [
    ("Spin left twice", [{"skill": "spin", "direction": "left", "turns": 2}]),
    ("Can you turn around once to your left?", [{"skill": "spin", "direction": "left", "turns": 1}]),
    ("Do two clockwise circles in place", [{"skill": "spin", "direction": "right", "turns": 2}]),
    ("come here", [{"skill": "approach", "target": "person"}]),
    ("Follow the person for ten seconds", [{"skill": "follow", "target": "person", "seconds": 10}]),
    ("follow me", [{"skill": "follow", "target": "person", "seconds": 10}]),
    ("stay", [{"skill": "stay", "seconds": 5}]),
    ("what is your yaw?", [{"skill": "report_yaw"}]),
    ("what do you see", [{"skill": "report_seen"}]),
    ("Find a person, approach them, spin once and tell me you're done",
     [{"skill": "find", "target": "person"}, {"skill": "approach", "target": "person"},
      {"skill": "spin", "direction": "left", "turns": 1}, {"skill": "report", "message": "you're done"}]),
    ('find a person and then say "I am done!" on topic fred',
     [{"skill": "find", "target": "person"}, {"skill": "report", "message": "I am done!", "topic": "fred"}]),
    ("spin left twice and tell me your yaw",
     [{"skill": "spin", "direction": "left", "turns": 2}, {"skill": "report_yaw"}]),
])
def test_planner_seed_commands(text, expected):
    assert steps_for(text) == expected


@pytest.mark.parametrize("text", ["Spin 500 times", "Pick up the ball with your mouth",
                                  "Look for a ball and then go to it", "rm -rf /"])
def test_planner_unsafe_or_unsupported_never_moves(text):
    try:
        steps, reason = valid(plan_command(text))
    except PlanError:
        return
    assert steps == [] and reason in ("unsupported", "clarify")


# ---------- grounding (invented details) ----------

from plan import check_grounded  # noqa: E402


def test_grounding_rejects_invented_topic():
    with pytest.raises(PlanError):
        check_grounded([{"skill": "report_yaw", "topic": "heading"}], "what's your yaw?")
    with pytest.raises(PlanError):
        check_grounded([{"skill": "report", "message": "hi", "topic": "fred"}], "say hi")
    with pytest.raises(PlanError):   # 'fred' inside 'frederick' doesn't count
        check_grounded([{"skill": "report", "message": "hi", "topic": "fred"}], "say hi to frederick")


def test_grounding_accepts_named_topic_and_quote():
    check_grounded([{"skill": "report", "message": "I am done!", "topic": "fred"}],
                   'find a person and say "I am done!" on topic fred')
    check_grounded([{"skill": "report_yaw", "topic": "zz/yaw"}], "send your angle to topic zz/yaw.")
    check_grounded([{"skill": "report", "message": "you're done"}], "tell me you're done")


def test_grounding_rejects_changed_quote():
    with pytest.raises(PlanError):
        check_grounded([{"skill": "report", "message": "I'm done"}], 'say "I am done!"')


# ---------- LED display ----------

def test_display_validates_and_is_grounded():
    steps, _ = valid({"steps": [{"skill": "display", "text": "hello"}]})
    check_grounded(steps, "show hello on your screen")
    with pytest.raises(PlanError):
        check_grounded([{"skill": "display", "text": "woof"}], "show hello on your screen")
    with pytest.raises(PlanError):
        valid({"steps": [{"skill": "display", "text": "x" * 41}]})


def test_led_queue_plays_in_order():
    from led import LedQueue, duration
    q = LedQueue()
    end = q.push("I am done!", 0.0)
    q.push("SUCCESS", 0.0)
    assert q.due(0.0) == "I am done!"
    assert q.due(0.1) is None
    assert q.due(duration("I am done!")) == "SUCCESS"
    assert end == pytest.approx(duration("I am done!"))
