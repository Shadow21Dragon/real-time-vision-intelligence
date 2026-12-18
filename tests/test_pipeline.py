"""Pipeline tests use a ScriptedDetector on synthetic frames — no model, no
webcam, no display needed. This tests the real tracking/counting/CSV path."""

import csv

import numpy as np
import pytest

from vision_intelligence.config import Settings, load_settings
from vision_intelligence.csv_export import CsvExporter
from vision_intelligence.detector import ScriptedDetector
from vision_intelligence.pipeline import VisionPipeline
from vision_intelligence.types import Detection


def person(x, conf=0.9):
    return Detection(x, 50, x + 60, 170, conf, 0, "person")


def blank():
    return np.zeros((240, 640, 3), dtype=np.uint8)


def test_pipeline_counts_unique_people_not_per_frame_detections():
    # One person visible for 5 frames must count ONCE, not 5 times.
    script = [[person(100 + i * 6)] for i in range(5)]
    pipe = VisionPipeline(ScriptedDetector(script), Settings(confidence=0.25))
    summary = pipe.run([blank() for _ in script])
    assert summary.frames_processed == 5
    assert summary.unique_counts == {"person": 1}
    assert summary.total_detections == 5
    assert summary.mean_latency_ms >= 0 and summary.mean_fps > 0


def test_confidence_and_class_filters_applied():
    script = [[person(100, conf=0.3), Detection(300, 50, 360, 110, 0.99, 2, "car")]]
    pipe = VisionPipeline(ScriptedDetector(script), Settings(confidence=0.5, classes=["person"]))
    summary = pipe.run([blank()])
    assert summary.unique_counts == {}  # person below conf; car filtered by class


def test_csv_export_rows_match_tracks(tmp_path):
    script = [[person(100)], [person(106)], [person(112)]]
    csv_path = tmp_path / "detections.csv"
    with CsvExporter(csv_path) as exp:
        pipe = VisionPipeline(ScriptedDetector(script), Settings(), exporter=exp)
        summary = pipe.run([blank() for _ in script])
    rows = list(csv.DictReader(csv_path.open()))
    assert summary.csv_rows == 3 and len(rows) == 3
    assert {r["track_id"] for r in rows} == {"1"}  # same identity all frames
    assert rows[0]["label"] == "person" and float(rows[0]["confidence"]) == 0.9


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(confidence=1.5).validate()
    with pytest.raises(ValueError):
        load_settings(confidence=-0.1)
    with pytest.raises(ValueError):
        load_settings(bogus_key=1)


def test_settings_yaml_and_override_precedence(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("confidence: 0.6\nmodel: yolov8s.pt\nclasses: [person]\n")
    s = load_settings(cfg, confidence=0.3)  # CLI override wins over YAML
    assert (s.confidence, s.model) == (0.3, "yolov8s.pt")
    assert s.classes == ["person"]


def test_annotated_frame_shape_and_boxes_drawn():
    script = [[person(100)]]
    pipe = VisionPipeline(ScriptedDetector(script), Settings())
    tracks, annotated = pipe.process_frame(blank(), 0)
    assert annotated.shape == (240, 640, 3)
    assert len(tracks) == 1 and int(annotated[50, 100].sum()) > 0


def test_scripted_detector_requires_nonempty_script():
    with pytest.raises(ValueError):
        ScriptedDetector([])
