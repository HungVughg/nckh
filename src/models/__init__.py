"""YOLO11-Pose wrapper, 23-node anatomical graph, GCN refiner, and hybrid end-to-end pipeline."""

from .anatomical_graph import (
    NUM_CSXA_NODES,
    build_adjacency_matrix,
    build_node_features_numpy,
    denormalize_spine_coordinates,
    get_anatomical_edges,
    get_bone_length_pairs,
    normalize_spine_coordinates,
    numpy_graph_propagate,
    plot_anatomical_graph_and_adjacency,
)
from .gcn_refiner import (
    TORCH_AVAILABLE,
    augment_train_with_leakfree_noise,
    compute_node_feature_dim,
    inject_realistic_pose_noise,
    load_gcn_checkpoint,
    predict_with_gcn_refiner,
    save_gcn_checkpoint,
    train_gcn_refiner,
)
from .hybrid_pipeline import (
    HybridPrediction,
    HybridYOLO11PoseGCN,
    draw_hybrid_clinical_overlay,
)
from .yolo_pose import (
    PosePrediction,
    YOLO11PoseModel,
    merge_experiment_config,
    plot_yolo_training_curves,
)

__all__ = [
    "NUM_CSXA_NODES",
    "get_anatomical_edges",
    "get_bone_length_pairs",
    "build_adjacency_matrix",
    "normalize_spine_coordinates",
    "denormalize_spine_coordinates",
    "build_node_features_numpy",
    "numpy_graph_propagate",
    "plot_anatomical_graph_and_adjacency",
    "TORCH_AVAILABLE",
    "compute_node_feature_dim",
    "inject_realistic_pose_noise",
    "train_gcn_refiner",
    "predict_with_gcn_refiner",
    "save_gcn_checkpoint",
    "load_gcn_checkpoint",
    "HybridPrediction",
    "HybridYOLO11PoseGCN",
    "draw_hybrid_clinical_overlay",
    "PosePrediction",
    "YOLO11PoseModel",
    "merge_experiment_config",
    "plot_yolo_training_curves",
]
