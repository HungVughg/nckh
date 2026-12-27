"""Configuration loading helpers for YAML research configs."""

from pathlib import Path
from typing import Any, Dict, List
import yaml


def load_yaml_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file safely."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in YAML config {path}, got {type(data).__name__}")
    return data


def get_landmark_names(project_config_path: str | Path = "configs/project.yaml") -> List[str]:
    """Return the canonical ordered list of 23 CSXA V3.0 anatomical landmarks."""
    cfg = load_yaml_config(project_config_path)
    names = cfg["landmarks"]["names"]
    expected = int(cfg["landmarks"]["num_keypoints"])
    if len(names) != expected:
        raise ValueError(f"Expected {expected} landmark names, found {len(names)}")
    return list(names)
