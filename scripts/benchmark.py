"""Benchmark detection+tracking latency/FPS on an image or video file.

Usage:
  python scripts/benchmark.py --source path/to/video.mp4 --model yolov8n.pt --warmup 5
  python scripts/benchmark.py --source sample.jpg          # image looped N times

Reports per-stage timings separately (detection vs tracking+NMS+draw) so a
slow FPS number can be attributed instead of guessed. CPU/GPU, model size and
image resolution all change results — always read them with the machine spec
printed at the end. No numbers are hard-coded; everything here is measured.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from vision_intelligence.config import Settings
from vision_intelligence.detector import YOLODetector
from vision_intelligence.nms import non_max_suppression
from vision_intelligence.tracker import IoUTracker


def load_frame(source: str):
    path = Path(source)
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f"Could not read image {source}")
        return frame, True
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {source}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No frames in video {source}")
    return frame, False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--confidence", type=float, default=0.25)
    ap.add_argument("--device", default="")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    frame, _ = load_frame(args.source)
    settings = Settings(model=args.model, confidence=args.confidence, device=args.device)
    detector = YOLODetector(model=args.model, confidence=args.confidence, device=args.device)
    tracker = IoUTracker()

    detect_ms, rest_ms = [], []
    for i in range(args.warmup + args.frames):
        t0 = time.perf_counter()
        dets = detector.detect(frame)
        t1 = time.perf_counter()
        dets = non_max_suppression(dets, settings.iou_threshold)
        tracker.update(dets)
        t2 = time.perf_counter()
        if i >= args.warmup:
            detect_ms.append((t1 - t0) * 1000)
            rest_ms.append((t2 - t1) * 1000)

    total = [a + b for a, b in zip(detect_ms, rest_ms)]

    def stats(xs):
        return f"mean {statistics.mean(xs):.1f} ms | p50 {statistics.median(xs):.1f} ms | p95 {sorted(xs)[int(0.95 * len(xs))]:.1f} ms"

    print(f"model={args.model} device={args.device or 'auto'} frames={args.frames}")
    print(f"frame size: {frame.shape[1]}x{frame.shape[0]}")
    print(f"detection:      {stats(detect_ms)}")
    print(f"nms+tracking:   {stats(rest_ms)}")
    print(f"end-to-end:     {stats(total)}  -> ~{1000 / statistics.mean(total):.1f} FPS")
    print(f"unique counts:  {tracker.unique_counts}")
    print(f"machine: {platform.system()} {platform.machine()} | python {platform.python_version()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
