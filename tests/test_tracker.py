"""Tracking tests: identity must persist across frames and brief occlusions."""

from vision_intelligence.tracker import IoUTracker
from vision_intelligence.types import Detection


def person(x, y=100.0, conf=0.9):
    return Detection(x, y, x + 50, y + 100, conf, 0, "person")


def test_same_object_keeps_id_while_moving():
    trk = IoUTracker(iou_threshold=0.3, max_age=5)
    ids = []
    for step in range(6):
        tracks = trk.update([person(100 + step * 8)])  # moves 8px/frame
        assert len(tracks) == 1
        ids.append(tracks[0].track_id)
    assert len(set(ids)) == 1, f"ID switched during smooth motion: {ids}"
    assert trk.unique_counts == {"person": 1}


def test_two_people_keep_distinct_ids():
    trk = IoUTracker(iou_threshold=0.3, max_age=5)
    for step in range(5):
        tracks = trk.update([person(50 + step * 5), person(400 - step * 5)])
    assert len(tracks) == 2
    assert trk.unique_counts == {"person": 2}


def test_track_coasts_through_occlusion_then_recovers_same_id():
    trk = IoUTracker(iou_threshold=0.3, max_age=5)
    first_id = trk.update([person(100)])[0].track_id
    for _ in range(3):  # occluded: no detections
        tracks = trk.update([])
    assert len(tracks) == 1 and tracks[0].track_id == first_id  # still coasting
    tracks = trk.update([person(112)])  # reappears nearby
    assert tracks[0].track_id == first_id
    assert trk.unique_counts == {"person": 1}


def test_track_expires_after_max_age():
    trk = IoUTracker(iou_threshold=0.3, max_age=2)
    trk.update([person(100)])
    for _ in range(4):
        tracks = trk.update([])
    assert tracks == []
    # A later appearance nearby is a NEW object — honest counting, no resurrection.
    trk.update([person(100)])
    assert trk.unique_counts == {"person": 2}


def test_class_mismatch_never_matches():
    trk = IoUTracker(iou_threshold=0.3, max_age=5)
    trk.update([person(100)])
    bike = Detection(100, 100, 150, 200, 0.9, 1, "bicycle")
    tracks = trk.update([bike])
    assert trk.unique_counts == {"person": 1, "bicycle": 1}
    assert {t.label for t in tracks} == {"person", "bicycle"}


def test_kalman_velocity_learned():
    trk = IoUTracker(iou_threshold=0.2, max_age=5)
    for step in range(8):
        tracks = trk.update([person(100 + step * 10)])
    assert tracks[0].velocity[0] > 5.0  # ~10 px/frame, learned not hardcoded


def test_empty_frames_and_detections():
    trk = IoUTracker()
    assert trk.update([]) == []
    assert trk.update([person(0, 0)]).__len__() == 1
