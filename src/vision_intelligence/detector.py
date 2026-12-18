"""Detector abstraction.

`Detector` is a protocol: anything that maps a frame (H×W×3 BGR ndarray) to a
list of `Detection`s. `YOLODetector` is the production implementation
(Ultralytics YOLOv8/v11); tests inject a scripted fake detector, so the
tracking/counting pipeline is testable without torch or model weights.
"""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from .types import Detection

logger = logging.getLogger(__name__)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class YOLODetector:
    """YOLO detector backed by Ultralytics. Imported lazily so that the rest
    of the package (tracker, NMS, tests) works without torch installed."""

    def __init__(
        self,
        model: str = "yolov8n.pt",
        confidence: float = 0.25,
        device: str = "",
        classes: list[str] | None = None,
        iou: float = 0.45,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Install with: "
                "pip install -e '.[yolo]'  (pulls in torch) or use a "
                "custom Detector implementation."
            ) from exc
        self._model = YOLO(model)
        self._confidence = confidence
        self._device = device or None
        self._iou = iou
        self._class_filter: set[str] | None = set(classes) if classes else None
        self.names: dict[int, str] = dict(self._model.names)
        logger.info("Loaded YOLO model '%s' (%d classes)", model, len(self.names))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        results = self._model.predict(
            frame, conf=self._confidence, iou=self._iou, device=self._device, verbose=False
        )
        detections: list[Detection] = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = self.names.get(cls_id, str(cls_id))
                if self._class_filter and label not in self._class_filter:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=float(box.conf[0]),
                        class_id=cls_id,
                        label=label,
                    )
                )
        return detections


class ScriptedDetector:
    """Deterministic fake detector for tests/demos: returns scripted
    detections per call, cycling through the script. No model needed."""

    def __init__(self, script: list[list[Detection]]) -> None:
        if not script:
            raise ValueError("script must contain at least one frame")
        self._script = script
        self._call = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        dets = self._script[min(self._call, len(self._script) - 1)]
        self._call += 1
        return list(dets)
