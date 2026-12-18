"""Configuration: dataclass + optional YAML file + CLI overrides."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Settings:
    model: str = "yolov8n.pt"  # any Ultralytics-supported weight / .pt path
    confidence: float = 0.25  # min detection confidence kept
    iou_threshold: float = 0.45  # NMS suppression threshold
    track_iou: float = 0.3  # min IoU to associate det <-> track
    max_age: int = 30  # frames a track may coast unmatched
    classes: list[str] | None = None  # e.g. ["person"]; None = all COCO classes
    device: str = ""  # "" = auto (cuda if available else cpu)
    output_dir: str = "outputs"

    def validate(self) -> Settings:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in [0, 1]")
        if not 0.0 <= self.track_iou <= 1.0:
            raise ValueError("track_iou must be in [0, 1]")
        if self.max_age < 0:
            raise ValueError("max_age must be >= 0")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Settings:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**data).validate()


def load_settings(path: str | Path | None = None, **overrides) -> Settings:
    """Defaults <- YAML file (if given) <- explicit overrides (CLI wins)."""
    base = Settings.from_yaml(path) if path else Settings()
    known = {f.name for f in fields(Settings)}
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in known:
            raise ValueError(f"Unknown setting: {key}")
        setattr(base, key, value)
    return base.validate()
