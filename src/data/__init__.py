"""Data EDA, validation, LabelMe-to-YOLO conversion, splitting, and synthetic mock generation."""

from .csxa_io import (
    FilenameMetadata,
    LabelMeParseResult,
    get_image_size,
    load_labelme_keypoints,
    load_metadata_excel,
    parse_csxa_filename,
)
from .validator import ValidationReport, save_validation_report, validate_dataset
from .converter import (
    compute_spine_bbox,
    create_stratified_splits,
    export_yolo_dataset,
    keypoints_to_yolo_pose_line,
    yolo_pose_line_to_pixels,
)
from .mock_generator import generate_mock_csxa_dataset
from .excel_verifier import save_excel_consistency_report, verify_excel_consistency

__all__ = [
    "FilenameMetadata",
    "LabelMeParseResult",
    "get_image_size",
    "load_labelme_keypoints",
    "load_metadata_excel",
    "parse_csxa_filename",
    "ValidationReport",
    "validate_dataset",
    "save_validation_report",
    "compute_spine_bbox",
    "keypoints_to_yolo_pose_line",
    "yolo_pose_line_to_pixels",
    "create_stratified_splits",
    "export_yolo_dataset",
    "generate_mock_csxa_dataset",
    "verify_excel_consistency",
    "save_excel_consistency_report",
]
