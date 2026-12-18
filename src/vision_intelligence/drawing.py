"""Annotation: bounding boxes, track ids, HUD (counts + FPS + latency)."""

from __future__ import annotations

import cv2
import numpy as np

from .types import Track

# Stable BGR colour per class_id so a class keeps one colour across frames.
_PALETTE = [
    (255, 180, 0),
    (0, 200, 120),
    (70, 130, 255),
    (220, 80, 200),
    (0, 200, 255),
    (120, 255, 120),
    (255, 120, 80),
    (180, 180, 255),
]


def colour_for(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[abs(class_id) % len(_PALETTE)]


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
    out = frame.copy()
    for trk in tracks:
        d = trk.detection
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
        colour = colour_for(d.class_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        text = f"#{trk.track_id} {d.label} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(y1 - th - 8, 0)), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(
            out,
            text,
            (x1 + 2, max(y1 - 4, th + 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return out


def draw_hud(
    frame: np.ndarray,
    unique_counts: dict[str, int],
    fps: float,
    latency_ms: float,
    frame_index: int,
) -> np.ndarray:
    out = frame.copy()
    lines = [f"frame {frame_index}  fps {fps:.1f}  {latency_ms:.1f} ms"]
    total = sum(unique_counts.values())
    lines.append(f"unique objects: {total}  {unique_counts}")
    y = 24
    for line in lines:
        cv2.rectangle(out, (8, y - 18), (8 + 12 * len(line), y + 6), (20, 20, 20), -1)
        cv2.putText(
            out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        y += 26
    return out
