"""Multi-object tracking: constant-velocity Kalman filter + IoU association.

Why Kalman + IoU instead of a learned tracker (DeepSORT/ByteTrack)?
- SORT (Simple Online and Realtime Tracking, Bewley et al. 2016) showed that
  a good detector + Kalman motion model + Hungarian assignment on IoU matches
  far more complex trackers on MOT benchmarks, at a fraction of the cost.
- It has no appearance model, so it cannot re-identify an object after long
  occlusion by clothing colour — that is a documented limitation here.
- It is implemented from scratch with NumPy so every line is defensible in an
  interview, and it needs no extra learned weights to download.

Matching is class-aware: a track only associates with detections of its class.
Unmatched tracks 'coast' on their Kalman prediction for up to ``max_age``
frames (occlusion / missed detection), then are deleted. Unmatched detections
spawn new tracks. Unique track ids ever created per class = the people/object
count — counting detections per frame would double-count the same object.
"""

from __future__ import annotations

import logging

import numpy as np

from .types import Detection, Track, iou

logger = logging.getLogger(__name__)


class KalmanBoxTracker:
    """Tracks one object with a constant-velocity Kalman filter.

    State x = [cx, cy, w, h, vx, vy, vw, vh]^T; measurement z = [cx, cy, w, h].
    """

    def __init__(
        self, detection: Detection, process_noise: float = 1.0, measurement_noise: float = 10.0
    ) -> None:
        cx, cy, w, h = detection.to_xywh()
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], dtype=float)
        self.P = np.eye(8) * 10.0
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0  # position += velocity * dt (dt = 1 frame)
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)
        self.Q = np.eye(8) * process_noise
        self.R = np.eye(4) * measurement_noise

    def predict(self) -> Detection:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self._as_detection()

    def update(self, detection: Detection) -> None:
        z = np.array(detection.to_xywh(), dtype=float)
        y = z - self.H @ self.x  # innovation
        S = self.H @ self.P @ self.H.T + self.R  # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def _as_detection(self) -> Detection:
        cx, cy, w, h = (max(float(v), 1.0) for v in self.x[:4])
        return Detection(
            cx - w / 2,
            cy - h / 2,
            cx + w / 2,
            cy + h / 2,
            confidence=1.0,
            class_id=-1,
            label="track",
        )

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[4]), float(self.x[5])


class IoUTracker:
    """Associates detections to tracks frame-by-frame (SORT-style)."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30, min_hits: int = 1) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in [0, 1]")
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._next_id = 1
        self._tracks: dict[int, Track] = {}
        self._filters: dict[int, KalmanBoxTracker] = {}
        self._unique_counts: dict[str, int] = {}

    # -- public API ---------------------------------------------------------
    def update(self, detections: list[Detection]) -> list[Track]:
        """Match detections to existing tracks; return confirmed live tracks."""
        predicted = {tid: f.predict() for tid, f in self._filters.items()}
        matches, unmatched_tracks, unmatched_dets = self._associate(predicted, detections)

        for tid, det_idx in matches.items():
            det = detections[det_idx]
            self._filters[tid].update(det)
            trk = self._tracks[tid]
            trk.detection = det
            trk.age = 0
            trk.hits += 1
            trk.velocity = self._filters[tid].velocity

        for tid in unmatched_tracks:
            trk = self._tracks[tid]
            trk.age += 1
            # Coast on the Kalman prediction so the box follows the object
            # through a brief occlusion instead of freezing in place.
            pred = predicted[tid]
            trk.detection = Detection(
                pred.x1,
                pred.y1,
                pred.x2,
                pred.y2,
                confidence=trk.detection.confidence,
                class_id=trk.class_id,
                label=trk.label,
            )
            if trk.age > self.max_age:
                del self._tracks[tid]
                del self._filters[tid]
                logger.debug("Track %d ended after %d missed frames", tid, trk.age)

        for det_idx in unmatched_dets:
            det = detections[det_idx]
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = Track(track_id=tid, detection=det)
            self._filters[tid] = KalmanBoxTracker(det)
            self._unique_counts[det.label] = self._unique_counts.get(det.label, 0) + 1
            logger.debug("Track %d started: %s (%.2f)", tid, det.label, det.confidence)

        return [t for t in self._tracks.values() if t.hits >= self.min_hits]

    @property
    def unique_counts(self) -> dict[str, int]:
        """Total distinct objects ever tracked, per class label."""
        return dict(self._unique_counts)

    @property
    def active_count(self) -> int:
        return len(self._tracks)

    # -- association --------------------------------------------------------
    def _associate(self, predicted: dict[int, Detection], detections: list[Detection]):
        tids = list(predicted)
        if not tids or not detections:
            return {}, list(tids), list(range(len(detections)))

        # Cost matrix: negative IoU (Hungarian minimises cost), gated by class.
        cost = np.full((len(tids), len(detections)), 1e6)
        for i, tid in enumerate(tids):
            for j, det in enumerate(detections):
                if self._tracks[tid].class_id == det.class_id:
                    cost[i, j] = 1.0 - iou(predicted[tid], det)

        matches: dict[int, int] = {}
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        try:
            from scipy.optimize import linear_sum_assignment

            rows, cols = linear_sum_assignment(cost)
            pairs = zip(rows.tolist(), cols.tolist())
        except ImportError:  # scipy is optional; greedy fallback keeps module usable
            flat = sorted(
                (cost[i, j], i, j)
                for i in range(cost.shape[0])
                for j in range(cost.shape[1])
                if cost[i, j] < 1e5
            )
            pairs = [(i, j) for _, i, j in flat]

        for i, j in pairs:
            if cost[i, j] > 1.0 - self.iou_threshold:
                continue
            if i in matched_tracks or j in matched_dets:
                continue
            matches[tids[i]] = j
            matched_tracks.add(i)
            matched_dets.add(j)

        unmatched_tracks = [tids[i] for i in range(len(tids)) if i not in matched_tracks]
        unmatched_dets = [j for j in range(len(detections)) if j not in matched_dets]
        return matches, unmatched_tracks, unmatched_dets
