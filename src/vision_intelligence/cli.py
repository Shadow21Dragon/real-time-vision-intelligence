"""Command-line entry point.

Examples:
  python -m vision_intelligence run --source webcam --classes person --show
  python -m vision_intelligence run --source video.mp4 --model yolov8s.pt \
      --confidence 0.4 --output outputs/result.mp4 --csv outputs/detections.csv
  python -m vision_intelligence run --source image.jpg   # single image, prints summary
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

from .config import load_settings
from .csv_export import CsvExporter
from .detector import YOLODetector
from .logging_config import setup_logging
from .pipeline import VisionPipeline, iter_frames

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vision-intelligence", description="Real-time YOLO detection, tracking and counting"
    )
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run detection/tracking on a source")
    run.add_argument(
        "--source", required=True, help="webcam index (e.g. 0), video path, or image path"
    )
    run.add_argument("--config", default=None, help="YAML config file")
    run.add_argument("--model", default=None, help="YOLO weights, e.g. yolov8n.pt / yolov8s.pt")
    run.add_argument("--confidence", type=float, default=None)
    run.add_argument("--iou", type=float, default=None, help="NMS IoU threshold")
    run.add_argument(
        "--classes",
        default=None,
        help="comma-separated labels to keep, e.g. person,car (default: all)",
    )
    run.add_argument("--device", default=None, help="e.g. cpu, 0 (default: auto)")
    run.add_argument("--show", action="store_true", help="display annotated frames (GUI)")
    run.add_argument("--output", default=None, help="annotated output video path (.mp4)")
    run.add_argument("--csv", default=None, help="detections CSV path")
    run.add_argument("--max-frames", type=int, default=None)
    return p


def _frames_for(source: str, max_frames: int | None):
    path = Path(source)
    if path.exists() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"Could not read image: {source}")
        yield frame
    else:
        yield from iter_frames(source, max_frames=max_frames)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    if args.command == "run":
        settings = load_settings(
            args.config,
            model=args.model,
            confidence=args.confidence,
            iou_threshold=args.iou,
            device=args.device,
            classes=args.classes.split(",") if args.classes else None,
        )
        detector = YOLODetector(
            model=settings.model,
            confidence=settings.confidence,
            device=settings.device,
            classes=settings.classes,
            iou=settings.iou_threshold,
        )
        exporter = CsvExporter(args.csv) if args.csv else None
        pipeline = VisionPipeline(detector, settings, exporter=exporter)
        try:
            summary = pipeline.run(
                _frames_for(args.source, args.max_frames),
                show=args.show,
                output_video=args.output,
                max_frames=args.max_frames,
            )
        finally:
            if exporter:
                exporter.close()
        print(json.dumps(summary.as_dict(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
