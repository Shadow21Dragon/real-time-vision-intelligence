"""Core data types shared across detection, tracking, and export."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """A single object detection in one frame, in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(f"Invalid box: ({self.x1},{self.y1})-({self.x2},{self.y2})")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0,1], got {self.confidence}")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_xywh(self) -> tuple[float, float, float, float]:
        """(center-x, center-y, width, height) — the Kalman's state layout."""
        cx, cy = self.center
        return (cx, cy, self.width, self.height)


@dataclass
class Track:
    """A detection associated with a persistent identity across frames."""

    track_id: int
    detection: Detection
    age: int = 0  # frames since last matched to a detection
    hits: int = 1  # total frames matched
    velocity: tuple[float, float] = (0.0, 0.0)  # px/frame in x/y, set by Kalman

    @property
    def label(self) -> str:
        return self.detection.label

    @property
    def class_id(self) -> int:
        return self.detection.class_id


def iou(a: Detection, b: Detection) -> float:
    """Intersection-over-Union of two boxes. 0 if disjoint, 1 if identical."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = a.width * a.height
    area_b = b.width * b.height
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
