import pytest

from vision_intelligence.nms import non_max_suppression
from vision_intelligence.types import Detection, iou


def det(x, y, conf, cls=0, label="person"):
    return Detection(x, y, x + 100, y + 100, conf, cls, label)


def test_iou_known_values():
    a = det(0, 0, 0.9)
    assert iou(a, det(0, 0, 0.5)) == pytest.approx(1.0)
    assert iou(a, det(300, 0, 0.5)) == 0.0
    # half-overlap in x: inter=50*100, union=150*100 -> 1/3
    assert iou(a, det(50, 0, 0.5)) == pytest.approx(1 / 3, abs=1e-6)


def test_nms_suppresses_lower_conf_overlap_keeps_highest():
    dets = [det(10, 10, 0.6), det(0, 0, 0.95), det(5, 5, 0.7)]
    kept = non_max_suppression(dets, iou_threshold=0.45)
    assert len(kept) == 1 and kept[0].confidence == 0.95


def test_nms_keeps_disjoint_boxes():
    kept = non_max_suppression([det(0, 0, 0.9), det(300, 0, 0.8)], 0.45)
    assert len(kept) == 2


def test_nms_class_aware_vs_agnostic():
    dets = [det(0, 0, 0.95, 0, "person"), det(0, 0, 0.9, 1, "bicycle")]
    assert len(non_max_suppression(dets, 0.45, class_aware=True)) == 2
    assert len(non_max_suppression(dets, 0.45, class_aware=False)) == 1


def test_detection_validation():
    with pytest.raises(ValueError):
        Detection(10, 10, 5, 20, 0.5, 0, "person")  # x2 < x1
    with pytest.raises(ValueError):
        Detection(0, 0, 10, 10, 1.5, 0, "person")  # conf > 1


def test_nms_threshold_validation_and_empty():
    with pytest.raises(ValueError):
        non_max_suppression([], iou_threshold=2.0)
    assert non_max_suppression([], 0.45) == []
