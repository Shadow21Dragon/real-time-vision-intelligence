"""CSV export of per-frame tracked detections."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Self

from .types import Track

logger = logging.getLogger(__name__)

FIELDS = ["frame", "track_id", "class_id", "label", "confidence", "x1", "y1", "x2", "y2"]


class CsvExporter:
    """Appends one row per (frame, track). Open once, write many, close."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=FIELDS)
        self._writer.writeheader()
        self.rows = 0

    def write_frame(self, frame_index: int, tracks: list[Track]) -> None:
        for trk in tracks:
            d = trk.detection
            self._writer.writerow(
                {
                    "frame": frame_index,
                    "track_id": trk.track_id,
                    "class_id": d.class_id,
                    "label": d.label,
                    "confidence": f"{d.confidence:.4f}",
                    "x1": f"{d.x1:.1f}",
                    "y1": f"{d.y1:.1f}",
                    "x2": f"{d.x2:.1f}",
                    "y2": f"{d.y2:.1f}",
                }
            )
            self.rows += 1

    def close(self) -> None:
        self._fh.close()
        logger.info("Wrote %d detection rows to %s", self.rows, self.path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
