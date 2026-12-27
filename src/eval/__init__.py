"""Evaluation metrics (MRE, SDR, PCK, MAE, RMSE, ICC, Bland-Altman) and ablation reporting."""

from .ablation import (
    FullModelEvaluation,
    aggregate_multi_seed_metrics,
    build_ablation_comparison_table,
    categorize_best_and_failure_cases,
    evaluate_prediction_bundle,
    export_paper_tables,
    plot_ablation_comparison,
)
from .angle_metrics import (
    CobbAngleEvalResult,
    compute_cobb_angle_metrics,
    compute_icc_2_1,
    paired_significance_test,
    plot_correlation_and_bland_altman,
)
from .landmark_metrics import (
    LandmarkEvalResult,
    compute_landmark_metrics,
    plot_per_landmark_errors,
    save_landmark_eval_report,
)
from .benchmark import (
    benchmark_gcn_latency,
    benchmark_yolo_latency,
    estimate_gcn_complexity,
    export_efficiency_table,
)

__all__ = [
    "LandmarkEvalResult",
    "compute_landmark_metrics",
    "plot_per_landmark_errors",
    "save_landmark_eval_report",
    "CobbAngleEvalResult",
    "compute_icc_2_1",
    "paired_significance_test",
    "compute_cobb_angle_metrics",
    "plot_correlation_and_bland_altman",
    "FullModelEvaluation",
    "evaluate_prediction_bundle",
    "aggregate_multi_seed_metrics",
    "build_ablation_comparison_table",
    "export_paper_tables",
    "plot_ablation_comparison",
    "categorize_best_and_failure_cases",
    "estimate_gcn_complexity",
    "benchmark_gcn_latency",
    "benchmark_yolo_latency",
    "export_efficiency_table",
]
