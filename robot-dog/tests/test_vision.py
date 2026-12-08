"""Off-board tests for vision.py helpers:  python3 -m pytest robot-dog/tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from vision import Tracker, iou, parse_detections  # noqa: E402


def raw(label, conf_pct, box):
    return {"class_name": label, "confidence": f"{conf_pct:.2f}", "bounding_box_xyxy": box}


def det(label, conf, x1, y1, x2, y2):
    return parse_detections({"detection": [raw(label, conf * 100, (x1 * 640, y1 * 480, x2 * 640, y2 * 480))]},
                            640, 480)[0]


def test_parse_normalizes_and_converts_percent():
    d = parse_detections({"detection": [raw("person", 87.5, (64, 48, 320, 480))]}, 640, 480)
    assert len(d) == 1
    assert d[0]["conf"] == 0.875
    assert d[0]["box"] == (0.1, 0.1, 0.5, 1.0)
    assert d[0]["cx"] == 0.3


def test_parse_skips_garbage_and_empty():
    assert parse_detections(None, 640, 480) == []
    assert parse_detections({}, 640, 480) == []
    out = {"detection": [{"class_name": "person"},
                         raw("person", 50, (10, 10, 10, 50)),       # zero width
                         raw("person", 50, (-100, 0, 900, 480))]}   # clipped to frame
    d = parse_detections(out, 640, 480)
    assert len(d) == 1 and d[0]["box"] == (0.0, 0.0, 1.0, 1.0)


def test_iou():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert iou((0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)) == 0.0


def test_acquires_largest_confident_person():
    t = Tracker()
    small = det("person", 0.9, 0.1, 0.1, 0.2, 0.3)
    big = det("person", 0.6, 0.5, 0.1, 0.9, 0.9)
    weak_huge = det("person", 0.3, 0.0, 0.0, 1.0, 1.0)
    chair = det("chair", 0.99, 0.0, 0.0, 1.0, 1.0)
    assert t.update([small, big, weak_huge, chair], 0.0) is big


def test_keeps_target_when_bigger_person_appears():
    t = Tracker()
    a = det("person", 0.8, 0.1, 0.2, 0.3, 0.8)
    t.update([a], 0.0)
    a2 = det("person", 0.8, 0.12, 0.2, 0.32, 0.8)
    b = det("person", 0.95, 0.5, 0.0, 1.0, 1.0)
    assert t.update([a2, b], 0.1) is a2


def test_brief_miss_then_lost():
    t = Tracker(lost_after=0.5)
    a = det("person", 0.8, 0.1, 0.2, 0.3, 0.8)
    t.update([a], 0.0)
    assert t.update([], 0.3) is None and t.target is not None
    assert t.update([], 0.6) is None and t.target is None


def test_reacquire_requires_acquire_conf():
    t = Tracker(acquire_conf=0.5)
    assert t.update([det("person", 0.4, 0.1, 0.1, 0.5, 0.9)], 0.0) is None


def test_ambiguous_when_two_overlap_equally():
    t = Tracker()
    t.update([det("person", 0.8, 0.3, 0.2, 0.7, 0.9)], 0.0)
    l = det("person", 0.8, 0.25, 0.2, 0.65, 0.9)
    r = det("person", 0.8, 0.35, 0.2, 0.75, 0.9)
    t.update([l, r], 0.1)
    assert t.ambiguous
