"""End-to-end pipeline: frame source -> detect -> NMS -> track -> count/export.

The pipeline takes an iterable of frames, so the same code path serves a
webcam, a video file, a single image, and (in tests) a list of synthetic
frames. Display is optional and isolated in `run()` so headless tests never
need a GUI.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .csv_export import CsvExporter
from .detector import Detector
from .drawing import draw_hud, draw_tracks
from .metrics import LatencyMeter
from .nms import non_max_suppression
from .tracker import IoUTracker

logger = logging.getLogger(__name__)


@dataclass
class RunSummary:
    frames_processed: int = 0
    total_detections: int = 0
    unique_counts: dict[str, int] = field(default_factory=dict)
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_fps: float = 0.0
    csv_rows: int = 0

    def as_dict(self) -> dict:
        return {**self.__dict__}


def iter_frames(source: str, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield frames from a webcam index ('0', 'webcam'), a video path, or an image path."""
    if source in ("webcam", "0") or (
        source.isdigit() and len(source) <= 2 and not Path(source).exists()
    ):
        cap = cv2.VideoCapture(int(source) if source.isdigit() else 0)
        label = f"webcam({source})"
    else:
        cap = cv2.VideoCapture(source)
        label = source
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open frame source: {label!r}. "
            "Check the path, or use --source webcam for a camera."
        )
    count = 0
    try:
        while max_frames is None or count < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield frame
            count += 1
    finally:
        cap.release()


class VisionPipeline:
    def __init__(
        self, detector: Detector, settings: Settings, exporter: CsvExporter | None = None
    ) -> None:
        self.detector = detector
        self.settings = settings.validate()
        self.tracker = IoUTracker(iou_threshold=settings.track_iou, max_age=settings.max_age)
        self.meter = LatencyMeter()
        self.exporter = exporter

    def process_frame(self, frame: np.ndarray, frame_index: int):
        """Detect + NMS + track one frame. Returns (tracks, annotated_frame)."""
        start = time.perf_counter()
        detections = self.detector.detect(frame)
        detections = [d for d in detections if d.confidence >= self.settings.confidence]
        if self.settings.classes:
            detections = [d for d in detections if d.label in self.settings.classes]
        detections = non_max_suppression(detections, self.settings.iou_threshold)
        tracks = self.tracker.update(detections)
        self.meter.record(start)
        annotated = draw_tracks(frame, tracks)
        annotated = draw_hud(
            annotated, self.tracker.unique_counts, self.meter.fps, self.meter.ema_ms, frame_index
        )
        if self.exporter:
            self.exporter.write_frame(frame_index, tracks)
        return tracks, annotated

    def run(
        self,
        frames: Iterable[np.ndarray],
        show: bool = False,
        output_video: str | None = None,
        max_frames: int | None = None,
    ) -> RunSummary:
        summary = RunSummary()
        writer = None
        try:
            for idx, frame in enumerate(frames):
                if max_frames is not None and idx >= max_frames:
                    break
                _tracks, annotated = self.process_frame(frame, idx)
                summary.frames_processed += 1
                summary.total_detections += len(_tracks)
                if writer is None and output_video:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        output_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h)
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open output video: {output_video}")
                if writer is not None:
                    writer.write(annotated)
                if show:
                    cv2.imshow("Real-Time Vision Intelligence (q to quit)", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Quit requested by user at frame %d", idx)
                        break
        finally:
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        summary.unique_counts = self.tracker.unique_counts
        summary.mean_latency_ms = round(self.meter.mean_ms, 3)
        summary.p95_latency_ms = round(self.meter.p95_ms, 3)
        summary.mean_fps = round(self.meter.fps, 2)
        summary.csv_rows = self.exporter.rows if self.exporter else 0
        logger.info("Run complete: %s", summary.as_dict())
        return summary
