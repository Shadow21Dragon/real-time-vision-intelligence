"""Real-time YOLO object detection, Kalman/IoU tracking, and counting."""

from .config import Settings, load_settings
from .csv_export import CsvExporter
from .detector import Detector, ScriptedDetector, YOLODetector
from .metrics import LatencyMeter
from .nms import non_max_suppression
from .pipeline import VisionPipeline
from .tracker import IoUTracker
from .types import Detection, Track

__version__ = "1.0.0"
__all__ = [
    "CsvExporter",
    "Detection",
    "Detector",
    "IoUTracker",
    "LatencyMeter",
    "ScriptedDetector",
    "Settings",
    "Track",
    "VisionPipeline",
    "YOLODetector",
    "load_settings",
    "non_max_suppression",
]
