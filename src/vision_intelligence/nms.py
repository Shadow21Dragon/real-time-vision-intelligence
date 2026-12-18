"""Non-Maximum Suppression (NMS).

Object detectors emit several overlapping boxes per real object (different
anchors / grid cells fire on the same object). NMS keeps the highest-confidence
box and suppresses lower-confidence boxes that overlap it too much
(IoU > threshold). This implementation is class-aware by default: a person box
never suppresses a bicycle box, even if they overlap.
"""

from __future__ import annotations

from .types import Detection, iou


def non_max_suppression(
    detections: list[Detection],
    iou_threshold: float = 0.45,
    class_aware: bool = True,
) -> list[Detection]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        suppressed = False
        for chosen in kept:
            if class_aware and chosen.class_id != cand.class_id:
                continue
            if iou(chosen, cand) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept
