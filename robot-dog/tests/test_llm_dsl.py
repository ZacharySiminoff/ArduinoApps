"""Plan-line parsing for the LLM planner (no model needed)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from llm_planner import FEW_SHOT, parse_dsl, to_dsl  # noqa: E402
from plan import PlanError, make_topic_check, validate_plan  # noqa: E402

check = make_topic_check(["ME193/q/Zachary/cmd", "ME193/q/Zachary/stop"])


def test_parse_professor_example():
    p = parse_dsl('find person ; approach person ; spin left 1 ; say "I am done!" to fred')
    assert validate_plan(p, check)[0] == [
        {"skill": "find", "target": "person"}, {"skill": "approach", "target": "person"},
        {"skill": "spin", "direction": "left", "turns": 1},
        {"skill": "report", "message": "I am done!", "topic": "fred"}]


def test_parse_none():
    assert parse_dsl("NONE unsupported") == {"steps": [], "reason": "unsupported"}


@pytest.mark.parametrize("line", ["spin left 500", "find ball", "follow person 99", "stay 0",
                                  'say "x" to #', "yaw to $SYS/x", "yaw to ME193/q/Zachary/cmd",
                                  "spin left 1 ; spin left 1 ; spin left 1 ; spin left 1 ; spin left 1"])
def test_out_of_range_reaches_validator_and_is_rejected(line):
    with pytest.raises(PlanError):
        validate_plan(parse_dsl(line), check)


@pytest.mark.parametrize("line", ["spin up 1", "dance", "spin left", 'say "unterminated', ""])
def test_garbage_raises(line):
    with pytest.raises(ValueError):
        parse_dsl(line)


@pytest.mark.parametrize("q,a", FEW_SHOT)
def test_few_shot_examples_round_trip(q, a):
    assert to_dsl(parse_dsl(a)) == a
