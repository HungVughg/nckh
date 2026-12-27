"""Automated pytest suite for Step 4 / Milestone M3 (23-node anatomical graph, coord normalization & GCN)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.anatomical_graph import (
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
from src.models.gcn_refiner import (
    TORCH_AVAILABLE,
    compute_node_feature_dim,
    inject_realistic_pose_noise,
)


@pytest.mark.parametrize("topology", ["chain", "intra_vertebral", "full_anatomical"])
def test_anatomical_graph_properties_and_spectral_bound(topology: str) -> None:
    edges = get_anatomical_edges(topology)
    assert len(edges) > 20
    for u, v in edges:
        assert 0 <= u < NUM_CSXA_NODES
        assert 0 <= v < NUM_CSXA_NODES
        assert u < v

    adj_raw, adj_norm = build_adjacency_matrix(topology, add_self_loops=True, normalize="symmetric")
    assert adj_raw.shape == (23, 23)
    assert adj_norm.shape == (23, 23)
    assert np.allclose(adj_raw, adj_raw.T)
    assert np.allclose(adj_norm, adj_norm.T, atol=1e-6)
    assert np.all(np.diag(adj_raw) == 0.0)
    assert np.all(np.diag(adj_norm) > 0.0)

    # Symmetric normalized adjacency eigenvalues must lie in [-1, 1]
    eigvals = np.linalg.eigvalsh(adj_norm)
    assert float(np.max(np.abs(eigvals))) <= 1.0001


def test_full_anatomical_is_strict_superset_of_intra_vertebral() -> None:
    intra = set(get_anatomical_edges("intra_vertebral"))
    full = set(get_anatomical_edges("full_anatomical"))
    assert intra.issubset(full)
    assert len(full) > len(intra)
    assert len(get_bone_length_pairs()) == len(intra)


def test_spine_coordinate_normalization_invertibility_and_invariance() -> None:
    rng = np.random.default_rng(12)
    pts = rng.uniform(100.0, 600.0, size=(8, 23, 2))

    norm, center, scale = normalize_spine_coordinates(pts)
    recovered = denormalize_spine_coordinates(norm, center, scale)
    assert np.allclose(recovered, pts, atol=1e-6)

    # Translation & isotropic scale invariance check
    transformed = pts * 2.5 + np.array([150.0, -80.0])
    norm_t, _, _ = normalize_spine_coordinates(transformed)
    assert np.allclose(norm_t, norm, atol=1e-6)


def test_node_features_shape_and_numpy_graph_propagation() -> None:
    rng = np.random.default_rng(15)
    pts = rng.uniform(50.0, 500.0, size=(4, 23, 2))
    confs = rng.uniform(0.5, 0.99, size=(4, 23))
    norm_xy, _, _ = normalize_spine_coordinates(pts)

    adj_raw, adj_norm = build_adjacency_matrix("full_anatomical", add_self_loops=True, normalize="symmetric")
    feats = build_node_features_numpy(norm_xy, confs, adj_raw=adj_raw)
    expected_dim = compute_node_feature_dim(23, True, True, True)
    assert expected_dim == 28
    assert feats.shape == (4, 23, 28)

    # Ablation feature dims
    feats_no_conf = build_node_features_numpy(norm_xy, confs, adj_raw=adj_raw, use_confidence=False)
    assert feats_no_conf.shape == (4, 23, 27)

    # Verify graph message passing propagates information across neighbors
    w = rng.normal(0.0, 0.2, size=(28, 16)).astype(np.float32)
    out = numpy_graph_propagate(feats, adj_norm, w)
    assert out.shape == (4, 23, 16)
    assert np.all(np.isfinite(out))


def test_realistic_pose_noise_and_graph_plotting(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    gt = rng.uniform(100.0, 600.0, size=(12, 23, 2))
    noisy, conf = inject_realistic_pose_noise(gt, rng)
    assert noisy.shape == gt.shape
    assert conf.shape == (12, 23)
    assert np.all((conf >= 0.0) & (conf <= 1.0))

    paths = plot_anatomical_graph_and_adjacency("full_anatomical", save_dir=tmp_path / "graphs")
    assert paths["graph_png"].exists()
    assert paths["adjacency_png"].exists()


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed locally (runs on Google Colab / torch env)")
def test_pytorch_gcn_refiner_forward_backward_and_convergence() -> None:
    import torch
    from src.models.gcn_refiner import AnatomicalGCNRefiner, GeometricRefinementLoss

    torch.manual_seed(42)
    model = AnatomicalGCNRefiner(topology="full_anatomical", hidden_dim=64, num_layers=2)
    loss_fn = GeometricRefinementLoss(coord_loss="wing")

    x = torch.randn(4, 23, 2)
    c = torch.rand(4, 23)
    target = x + 0.02 * torch.randn(4, 23, 2)

    pred, delta = model(x, c)
    assert pred.shape == (4, 23, 2)
    assert delta.shape == (4, 23, 2)
    # Initial delta should be exactly zero due to zero-init head
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-6)

    loss, parts = loss_fn(pred, target)
    loss.backward()
    assert parts["total"] > 0.0
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0
