"""23-node anatomical graph construction, adjacency normalization, coordinate standardization & visualization (M3)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.visualization import VERTEBRA_COLORS, VERTEBRA_GROUPS

NUM_CSXA_NODES = 23

# Vertebra index mapping matching CSXA V3.0 (Fig. 2) and configs/project.yaml:
# C2: 0=BL, 1=BR, 2=Centroid
# C3: 3=TL, 4=TR, 5=BL, 6=BR
# C4: 7=TL, 8=TR, 9=BL, 10=BR
# C5: 11=TL, 12=TR, 13=BL, 14=BR
# C6: 15=TL, 16=TR, 17=BL, 18=BR
# C7: 19=TL, 20=TR, 21=BL, 22=BR


def get_intra_vertebral_edges() -> List[Tuple[int, int]]:
    """Return edges encoding rigid anatomical geometry inside each vertebra (C2 triangle + C3-C7 quads + diagonals)."""
    edges: List[Tuple[int, int]] = [
        (0, 1),  # C2 inferior endplate
        (0, 2),  # C2 BL - centroid
        (1, 2),  # C2 BR - centroid
    ]
    for base in (3, 7, 11, 15, 19):  # C3, C4, C5, C6, C7
        tl, tr, bl, br = base, base + 1, base + 2, base + 3
        edges.extend(
            [
                (tl, tr),  # superior endplate
                (bl, br),  # inferior endplate
                (tl, bl),  # anterior wall
                (tr, br),  # posterior wall
                (tl, br),  # structural diagonal 1 (prevents shear collapse)
                (tr, bl),  # structural diagonal 2
            ]
        )
    return edges


def get_inter_vertebral_edges() -> List[Tuple[int, int]]:
    """Return edges encoding intervertebral disc alignment across adjacent vertebrae C2<->C3<->...<->C7."""
    edges: List[Tuple[int, int]] = [
        # C2 <-> C3 disc interface
        (0, 3),  # anterior
        (1, 4),  # posterior
        (0, 4),  # cross-disc shear stabilization
        (1, 3),
        (2, 3),  # C2 centroid -> C3 superior endplate
        (2, 4),
    ]
    # Adjacent pairs: (C3->C4), (C4->C5), (C5->C6), (C6->C7)
    for upper_base in (3, 7, 11, 15):
        u_bl, u_br = upper_base + 2, upper_base + 3
        l_tl, l_tr = upper_base + 4, upper_base + 5
        edges.extend(
            [
                (u_bl, l_tl),  # anterior longitudinal ligament path
                (u_br, l_tr),  # posterior longitudinal ligament path
                (u_bl, l_tr),  # cross-disc diagonal 1
                (u_br, l_tl),  # cross-disc diagonal 2
            ]
        )
    return edges


def get_anatomical_edges(topology: str = "full_anatomical") -> List[Tuple[int, int]]:
    """Return canonical deduplicated undirected edge list for one of 3 research topologies.

    Topologies (for Milestone M3 & Month 5 Ablation Study):
        - 'chain': Minimal anterior/posterior vertical chains + C2/C7 endplates.
        - 'intra_vertebral': Only intra-body edges (perimeter + diagonals) without disc links.
        - 'full_anatomical': Proposed complete graph (intra-vertebral + inter-vertebral disc links).
    """
    topo = topology.strip().lower()
    if topo == "chain":
        raw_edges = [
            (0, 1),
            (0, 2),
            (1, 2),
            # Anterior vertical chain
            (0, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 13), (13, 15), (15, 17), (17, 19), (19, 21),
            # Posterior vertical chain
            (1, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 16), (16, 18), (18, 20), (20, 22),
            # C7 inferior endplate
            (21, 22),
        ]
    elif topo == "intra_vertebral":
        raw_edges = get_intra_vertebral_edges()
    elif topo == "full_anatomical":
        raw_edges = get_intra_vertebral_edges() + get_inter_vertebral_edges()
    else:
        raise ValueError(f"Unknown topology '{topology}'. Expected one of: chain, intra_vertebral, full_anatomical")

    unique_edges = sorted({(min(u, v), max(u, v)) for u, v in raw_edges if u != v})
    return unique_edges


def get_bone_length_pairs() -> List[Tuple[int, int]]:
    """Return rigid intra-vertebral landmark pairs whose lengths are preserved by Geometric Consistency Loss."""
    return sorted({(min(u, v), max(u, v)) for u, v in get_intra_vertebral_edges()})


def build_adjacency_matrix(
    topology: str = "full_anatomical",
    num_nodes: int = NUM_CSXA_NODES,
    add_self_loops: bool = True,
    normalize: str = "symmetric",
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct raw adjacency A and normalized adjacency A_norm of shape (23, 23).

    For 'symmetric' (Kipf & Welling, 2017): A_norm = D^(-1/2) * (A + I) * D^(-1/2).
    For 'row': A_norm = D^(-1) * (A + I).
    """
    edges = get_anatomical_edges(topology)
    adj_raw = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for u, v in edges:
        if not (0 <= u < num_nodes and 0 <= v < num_nodes):
            raise ValueError(f"Edge ({u}, {v}) out of bounds for {num_nodes} nodes")
        adj_raw[u, v] = 1.0
        adj_raw[v, u] = 1.0

    adj_hat = adj_raw.copy()
    if add_self_loops:
        adj_hat += np.eye(num_nodes, dtype=np.float32)

    deg = np.sum(adj_hat, axis=1)
    if normalize == "symmetric":
        deg_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
        d_mat = np.diag(deg_inv_sqrt)
        adj_norm = (d_mat @ adj_hat @ d_mat).astype(np.float32)
    elif normalize == "row":
        deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)
        adj_norm = (np.diag(deg_inv) @ adj_hat).astype(np.float32)
    elif normalize == "none":
        adj_norm = adj_hat.astype(np.float32)
    else:
        raise ValueError(f"Unknown normalize='{normalize}'. Expected: symmetric, row, none")

    return adj_raw, adj_norm


def normalize_spine_coordinates(
    keypoints_xy: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize 23 keypoints to zero-mean, unit-RMS-radius coordinates (translation & scale invariant).

    Supports shape (23, 2) or batched (B, 23, 2).
    Returns: (norm_xy, center, scale) enabling exact inverse denormalization.
    """
    pts = np.asarray(keypoints_xy, dtype=np.float64)
    single = pts.ndim == 2
    if single:
        pts = pts[None, :, :]
    if pts.ndim != 3 or pts.shape[2] != 2:
        raise ValueError(f"Expected keypoints of shape (23, 2) or (B, 23, 2), got {pts.shape}")

    center = np.mean(pts, axis=1, keepdims=True)  # (B, 1, 2)
    centered = pts - center
    # RMS radial distance from spine centroid (smooth, rotation-invariant scale)
    scale = np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=1, keepdims=True))[:, :, None]  # (B, 1, 1)
    scale = np.maximum(scale, eps)
    norm_xy = centered / scale

    if single:
        return norm_xy[0], center[0], scale[0]
    return norm_xy, center, scale


def denormalize_spine_coordinates(
    norm_xy: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Invert normalize_spine_coordinates back to exact original pixel space."""
    return np.asarray(norm_xy, dtype=np.float64) * np.asarray(scale, dtype=np.float64) + np.asarray(
        center, dtype=np.float64
    )


def build_node_features_numpy(
    norm_xy: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    adj_raw: Optional[np.ndarray] = None,
    use_confidence: bool = True,
    use_relative_coords: bool = True,
    use_node_identity: bool = True,
) -> np.ndarray:
    """Assemble node feature tensor of shape (B, 23, F) from normalized coordinates and optional signals.

    Feature channels (default all True -> F = 28):
      - [x_norm, y_norm]: 2
      - [confidence]: 1 (if use_confidence)
      - [x_norm - mean_neighbor_x, y_norm - mean_neighbor_y]: 2 (if use_relative_coords)
      - [one_hot(23)]: 23 (if use_node_identity)
    """
    coords = np.asarray(norm_xy, dtype=np.float32)
    if coords.ndim == 2:
        coords = coords[None, :, :]
    bsz, n_nodes, _ = coords.shape

    feats: List[np.ndarray] = [coords]

    if use_confidence:
        if confidences is None:
            conf = np.ones((bsz, n_nodes, 1), dtype=np.float32)
        else:
            conf = np.asarray(confidences, dtype=np.float32)
            if conf.ndim == 1:
                conf = conf[None, :, None]
            elif conf.ndim == 2:
                conf = conf[:, :, None]
        feats.append(conf)

    if use_relative_coords:
        if adj_raw is None:
            adj_raw, _ = build_adjacency_matrix("full_anatomical", num_nodes=n_nodes, add_self_loops=False, normalize="none")
        deg = np.maximum(np.sum(adj_raw, axis=1, keepdims=True), 1.0)
        row_norm = (adj_raw / deg).astype(np.float32)  # (N, N)
        nb_mean = np.einsum("ij,bjc->bic", row_norm, coords)
        rel = coords - nb_mean
        feats.append(rel)

    if use_node_identity:
        eye = np.eye(n_nodes, dtype=np.float32)[None, :, :]
        eye_batched = np.repeat(eye, bsz, axis=0)
        feats.append(eye_batched)

    return np.concatenate(feats, axis=-1).astype(np.float32)


def numpy_graph_propagate(node_features: np.ndarray, adj_norm: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Reference single-layer GCN message passing in NumPy: H' = ReLU(A_norm @ H @ W)."""
    agg = np.einsum("ij,bjf->bif", adj_norm, node_features)
    out = np.einsum("bif,fo->bio", agg, weight)
    return np.maximum(out, 0.0)


def _canonical_schematic_positions() -> np.ndarray:
    """Generate clean canonical 2D layout of 23 cervical landmarks for paper graph diagrams."""
    pos = np.zeros((23, 2), dtype=np.float64)
    # Mild physiological lordotic curve (facing left, y increases downward like X-ray)
    ys = np.linspace(0.0, 5.5, 6)
    xs = -0.35 * np.sin(np.pi * np.linspace(0.0, 1.0, 6))
    hw, hh = 0.42, 0.30

    # C2
    pos[0] = [xs[0] - hw, ys[0] + hh]
    pos[1] = [xs[0] + hw, ys[0] + hh]
    pos[2] = [xs[0], ys[0] - 0.12]
    # C3..C7
    for i in range(1, 6):
        base = 3 + (i - 1) * 4
        cx, cy = xs[i], ys[i]
        pos[base + 0] = [cx - hw, cy - hh]
        pos[base + 1] = [cx + hw, cy - hh]
        pos[base + 2] = [cx - hw, cy + hh]
        pos[base + 3] = [cx + hw, cy + hh]
    return pos


def plot_anatomical_graph_and_adjacency(
    topology: str = "full_anatomical",
    save_dir: str | Path = "reports/m3_graph",
    sample_keypoints: Optional[np.ndarray] = None,
) -> Dict[str, Path]:
    """Render publication-ready 23-node anatomical graph diagram and 23x23 normalized adjacency heatmap."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    edges = get_anatomical_edges(topology)
    intra_set = {(min(u, v), max(u, v)) for u, v in get_intra_vertebral_edges()}
    _, adj_norm = build_adjacency_matrix(topology, add_self_loops=True, normalize="symmetric")

    pts = sample_keypoints if sample_keypoints is not None else _canonical_schematic_positions()

    # 1. Graph diagram
    fig, ax = plt.subplots(figsize=(6.2, 8.2), dpi=150)
    for u, v in edges:
        is_intra = (min(u, v), max(u, v)) in intra_set
        ax.plot(
            [pts[u, 0], pts[v, 0]],
            [pts[u, 1], pts[v, 1]],
            color="#334155" if is_intra else "#E11D48",
            linewidth=1.6 if is_intra else 1.2,
            linestyle="-" if is_intra else "--",
            alpha=0.85 if is_intra else 0.7,
            zorder=2,
        )

    for v_name, idxs in VERTEBRA_GROUPS.items():
        color = VERTEBRA_COLORS[v_name]
        v_pts = pts[idxs]
        ax.scatter(v_pts[:, 0], v_pts[:, 1], s=190, c=color, edgecolors="black", linewidths=1.0, zorder=4, label=v_name)
        for idx in idxs:
            ax.text(
                pts[idx, 0],
                pts[idx, 1],
                str(idx),
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="white",
                zorder=5,
            )

    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(
        f"23-Node Cervical Spine Anatomical Graph\nTopology: {topology} ({len(edges)} undirected edges)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    plt.tight_layout()
    graph_path = out_dir / f"graph_23nodes_{topology}.png"
    fig.savefig(graph_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Normalized adjacency matrix heatmap
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
    im = ax.imshow(adj_norm, cmap="viridis", vmin=0.0, vmax=float(np.max(adj_norm)))
    ax.set_xticks(range(23))
    ax.set_yticks(range(23))
    ax.set_xticklabels(range(23), fontsize=7.5)
    ax.set_yticklabels(range(23), fontsize=7.5)
    ax.set_xlabel("Node Index (0=C2 BL ... 22=C7 BR)")
    ax.set_ylabel("Node Index")
    ax.set_title(f"Normalized Adjacency Matrix $\\tilde{{D}}^{{-1/2}}\\tilde{{A}}\\tilde{{D}}^{{-1/2}}$ ({topology})", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    adj_path = out_dir / f"adjacency_matrix_{topology}.png"
    fig.savefig(adj_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"graph_png": graph_path, "adjacency_png": adj_path}
