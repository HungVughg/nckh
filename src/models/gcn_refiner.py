"""Pure-PyTorch Residual Anatomical GCN Refiner & Geometric Consistency Loss for 23 CSXA landmarks (Milestone M3)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .anatomical_graph import (
    NUM_CSXA_NODES,
    build_adjacency_matrix,
    build_node_features_numpy,
    denormalize_spine_coordinates,
    get_bone_length_pairs,
    normalize_spine_coordinates,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def compute_node_feature_dim(
    num_nodes: int = NUM_CSXA_NODES,
    use_confidence: bool = True,
    use_relative_coords: bool = True,
    use_node_identity: bool = True,
) -> int:
    """Compute exact per-node input channel dimension for the configured feature ablation."""
    dim = 2  # normalized (x, y)
    if use_confidence:
        dim += 1
    if use_relative_coords:
        dim += 2
    if use_node_identity:
        dim += num_nodes
    return dim


if TORCH_AVAILABLE:

    class AnatomicalGraphConvBlock(nn.Module):
        """Residual Graph Convolution block with learnable edge-importance weighting (ST-GCN inspired)."""

        def __init__(self, hidden_dim: int, num_nodes: int = NUM_CSXA_NODES, dropout: float = 0.1) -> None:
            super().__init__()
            self.lin_neighbor = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.lin_self = nn.Linear(hidden_dim, hidden_dim, bias=True)
            self.edge_importance = nn.Parameter(torch.ones(num_nodes, num_nodes))
            self.norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
            # x: (B, N, C), adj_norm: (N, N)
            eff_adj = adj_norm * self.edge_importance
            neighbor_msg = torch.einsum("ij,bjc->bic", eff_adj, self.lin_neighbor(x))
            self_msg = self.lin_self(x)
            out = self.norm(neighbor_msg + self_msg)
            out = F.gelu(out)
            out = self.dropout(out)
            return x + out

    class AnatomicalGCNRefiner(nn.Module):
        """Residual 23-node GCN refining coarse YOLO11-Pose coordinates via anatomical graph propagation."""

        def __init__(
            self,
            topology: str = "full_anatomical",
            num_nodes: int = NUM_CSXA_NODES,
            hidden_dim: int = 128,
            num_layers: int = 3,
            dropout: float = 0.1,
            use_confidence: bool = True,
            use_relative_coords: bool = True,
            use_node_identity: bool = True,
            max_offset_scale: float = 0.15,
            add_self_loops: bool = True,
            normalize: str = "symmetric",
        ) -> None:
            super().__init__()
            self.topology = topology
            self.num_nodes = num_nodes
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.dropout = dropout
            self.use_confidence = use_confidence
            self.use_relative_coords = use_relative_coords
            self.use_node_identity = use_node_identity
            self.max_offset_scale = float(max_offset_scale)

            adj_raw, adj_norm = build_adjacency_matrix(
                topology=topology,
                num_nodes=num_nodes,
                add_self_loops=add_self_loops,
                normalize=normalize,
            )
            self.register_buffer("adj_raw", torch.from_numpy(adj_raw))
            self.register_buffer("adj_norm", torch.from_numpy(adj_norm))

            in_dim = compute_node_feature_dim(
                num_nodes=num_nodes,
                use_confidence=use_confidence,
                use_relative_coords=use_relative_coords,
                use_node_identity=use_node_identity,
            )
            self.in_dim = in_dim
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                [AnatomicalGraphConvBlock(hidden_dim, num_nodes=num_nodes, dropout=dropout) for _ in range(num_layers)]
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 2),
            )
            # Initialize final layer near zero so initial prediction starts cleanly at YOLO's output!
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def get_hparams(self) -> Dict[str, Any]:
            return {
                "topology": self.topology,
                "num_nodes": self.num_nodes,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "use_confidence": self.use_confidence,
                "use_relative_coords": self.use_relative_coords,
                "use_node_identity": self.use_node_identity,
                "max_offset_scale": self.max_offset_scale,
            }

        def build_features(self, norm_xy: torch.Tensor, confidences: Optional[torch.Tensor] = None) -> torch.Tensor:
            """Differentiably assemble (B, 23, F) node feature tensor in PyTorch."""
            bsz, n_nodes, _ = norm_xy.shape
            feats: List[torch.Tensor] = [norm_xy]

            if self.use_confidence:
                if confidences is None:
                    conf = torch.ones((bsz, n_nodes, 1), dtype=norm_xy.dtype, device=norm_xy.device)
                else:
                    conf = confidences.unsqueeze(-1) if confidences.ndim == 2 else confidences
                feats.append(conf)

            if self.use_relative_coords:
                deg = torch.clamp(self.adj_raw.sum(dim=1, keepdim=True), min=1.0)
                row_norm = self.adj_raw / deg
                nb_mean = torch.einsum("ij,bjc->bic", row_norm, norm_xy)
                feats.append(norm_xy - nb_mean)

            if self.use_node_identity:
                eye = torch.eye(n_nodes, dtype=norm_xy.dtype, device=norm_xy.device).unsqueeze(0).expand(bsz, -1, -1)
                feats.append(eye)

            return torch.cat(feats, dim=-1)

        def forward(
            self,
            norm_xy: torch.Tensor,
            confidences: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Forward pass predicting refined normalized coordinates and residual offsets (delta_xy).

            Args:
                norm_xy: Coarse normalized coordinates, shape (B, 23, 2).
                confidences: Optional YOLO keypoint confidences, shape (B, 23) or (B, 23, 1).
            Returns:
                refined_norm_xy: shape (B, 23, 2)
                delta_xy: shape (B, 23, 2)
            """
            h = self.build_features(norm_xy, confidences)
            h = self.input_proj(h)
            for blk in self.blocks:
                h = blk(h, self.adj_norm)
            raw_delta = self.head(h)
            delta_xy = self.max_offset_scale * torch.tanh(raw_delta)
            refined_norm_xy = norm_xy + delta_xy
            return refined_norm_xy, delta_xy

    class GeometricRefinementLoss(nn.Module):
        """Combined Coordinate (Wing / Smooth L1) + Vertebral Bone-Length + C2-C7 Cobb Angle Loss."""

        def __init__(
            self,
            coord_loss: str = "wing",
            coord_weight: float = 1.0,
            bone_length_weight: float = 0.2,
            cobb_angle_weight: float = 0.15,
            wing_w: float = 0.08,
            wing_eps: float = 0.01,
        ) -> None:
            super().__init__()
            self.coord_loss_type = coord_loss.lower()
            self.coord_weight = float(coord_weight)
            self.bone_length_weight = float(bone_length_weight)
            self.cobb_angle_weight = float(cobb_angle_weight)
            self.wing_w = float(wing_w)
            self.wing_eps = float(wing_eps)
            self.wing_c = self.wing_w - self.wing_w * math.log(1.0 + self.wing_w / self.wing_eps)

            pairs = get_bone_length_pairs()
            self.register_buffer("pair_u", torch.tensor([u for u, _ in pairs], dtype=torch.long))
            self.register_buffer("pair_v", torch.tensor([v for _, v in pairs], dtype=torch.long))

        def _wing_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            diff = torch.abs(pred - target)
            small = self.wing_w * torch.log1p(diff / self.wing_eps)
            large = diff - self.wing_c
            return torch.where(diff < self.wing_w, small, large).mean()

        def _c2_c7_angle_rad(self, kpts: torch.Tensor) -> torch.Tensor:
            # C2 inferior endplate (0 -> 1) and C7 inferior endplate (21 -> 22)
            u = kpts[:, 1, :] - kpts[:, 0, :]
            v = kpts[:, 22, :] - kpts[:, 21, :]
            cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            dot = u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]
            return torch.atan2(cross, dot + 1e-7)

        def forward(
            self,
            pred_norm_xy: torch.Tensor,
            gt_norm_xy: torch.Tensor,
        ) -> Tuple[torch.Tensor, Dict[str, float]]:
            if self.coord_loss_type == "wing":
                l_coord = self._wing_loss(pred_norm_xy, gt_norm_xy)
            else:
                l_coord = F.smooth_l1_loss(pred_norm_xy, gt_norm_xy, beta=0.02)

            # Intra-vertebral bone length consistency
            pred_dist = torch.norm(pred_norm_xy[:, self.pair_u] - pred_norm_xy[:, self.pair_v] + 1e-8, dim=-1)
            gt_dist = torch.norm(gt_norm_xy[:, self.pair_u] - gt_norm_xy[:, self.pair_v] + 1e-8, dim=-1)
            l_bone = F.smooth_l1_loss(pred_dist, gt_dist, beta=0.02)

            # Direct differentiable C2-C7 Cobb angle alignment loss (in radians)
            pred_ang = self._c2_c7_angle_rad(pred_norm_xy)
            gt_ang = self._c2_c7_angle_rad(gt_norm_xy)
            l_cobb = F.smooth_l1_loss(pred_ang, gt_ang, beta=0.05)

            total = self.coord_weight * l_coord + self.bone_length_weight * l_bone + self.cobb_angle_weight * l_cobb
            breakdown = {
                "total": float(total.detach().cpu().item()),
                "coord": float(l_coord.detach().cpu().item()),
                "bone": float(l_bone.detach().cpu().item()),
                "cobb": float(l_cobb.detach().cpu().item()),
            }
            return total, breakdown


def require_torch() -> None:
    """Raise an informative error if PyTorch-dependent GCN training is invoked without torch installed."""
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is not installed in this Python environment. "
            "Run GCN training on Google Colab GPU or install PyTorch via `pip install torch`."
        )


def inject_realistic_pose_noise(
    gt_kpts_px: np.ndarray,
    rng: np.random.Generator,
    base_noise_ratio: float = 0.015,
    c7_extra_multiplier: float = 1.8,
    outlier_prob: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic coarse landmark predictions + confidences simulating YOLO11-Pose errors.

    Models known clinical difficulty: C7 landmarks (19..22) suffer higher localization noise due to shoulder overlap.
    """
    gt = np.asarray(gt_kpts_px, dtype=np.float64)
    norm_gt, centers, scales = normalize_spine_coordinates(gt)
    bsz, n_nodes, _ = norm_gt.shape

    per_node_std = np.full((1, n_nodes, 1), base_noise_ratio, dtype=np.float64)
    per_node_std[:, 19:23, :] *= c7_extra_multiplier  # Harder C7 shoulder-overlap region

    noise = rng.normal(0.0, per_node_std, size=norm_gt.shape)
    outlier_mask = rng.random((bsz, n_nodes, 1)) < outlier_prob
    noise += outlier_mask * rng.normal(0.0, base_noise_ratio * 3.0, size=norm_gt.shape)

    noisy_norm = norm_gt + noise
    noisy_px = denormalize_spine_coordinates(noisy_norm, centers, scales)

    # Confidence negatively correlates with error magnitude (realistic detector calibration)
    err_mag = np.linalg.norm(noise, axis=-1)  # (B, 23)
    conf = np.clip(0.96 - 6.0 * err_mag + rng.normal(0.0, 0.03, size=err_mag.shape), 0.15, 0.99)
    return noisy_px, conf


def augment_train_with_leakfree_noise(
    train_coarse_px: np.ndarray,
    train_gt_px: np.ndarray,
    train_conf: np.ndarray,
    rng: np.random.Generator,
    extra_copies: int = 3,
    inflation_factor: float = 1.5,
    min_noise_std: float = 0.008,
    c7_extra_multiplier: float = 1.4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly leak-free noise augmentation for Stage-1 GCN training (ZERO access to val/test splits).

    Estimates per-landmark empirical residual std strictly on the training set, inflates it by a fixed
    prior hyperparameter (accounting for tighter YOLO fit on train vs unseen radiographs), and gives
    extra perturbation weight to anatomically occluded C7 landmarks (indices 19..22).
    """
    tr_n, _, tr_s = normalize_spine_coordinates(train_gt_px)
    tr_err = (train_coarse_px - train_gt_px) / tr_s
    emp_std = np.std(tr_err, axis=0, keepdims=True)  # (1, 23, 2) - computed ONLY on train!
    pert_std = np.maximum(emp_std * float(inflation_factor), float(min_noise_std))
    pert_std[:, 19:23, :] *= float(c7_extra_multiplier)

    c_parts = [train_coarse_px]
    g_parts = [train_gt_px]
    cf_parts = [train_conf]

    for _ in range(extra_copies):
        delta_n = rng.normal(0.0, pert_std, size=tr_n.shape)
        pert_px = train_coarse_px + delta_n * tr_s
        err_mag = np.linalg.norm(delta_n, axis=-1)
        pert_conf = np.clip(train_conf - 3.5 * err_mag, 0.10, 0.99)
        c_parts.append(pert_px)
        g_parts.append(train_gt_px)
        cf_parts.append(pert_conf)

    return (
        np.concatenate(c_parts, axis=0),
        np.concatenate(g_parts, axis=0),
        np.concatenate(cf_parts, axis=0),
    )


def predict_with_gcn_refiner(
    model: Any,
    coarse_kpts_px: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    device: str = "cpu",
    batch_size: int = 128,
) -> np.ndarray:
    """Refine pixel-space 23-keypoint predictions (N, 23, 2) using a trained AnatomicalGCNRefiner."""
    require_torch()
    coarse = np.asarray(coarse_kpts_px, dtype=np.float64)
    single = coarse.ndim == 2
    if single:
        coarse = coarse[None, :, :]
        if confidences is not None and confidences.ndim == 1:
            confidences = confidences[None, :]

    norm_in, centers, scales = normalize_spine_coordinates(coarse)
    n = norm_in.shape[0]
    refined_norm_all = np.zeros_like(norm_in, dtype=np.float64)

    model.eval()
    model.to(device)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x_t = torch.from_numpy(norm_in[start:end].astype(np.float32)).to(device)
            c_t = (
                torch.from_numpy(np.asarray(confidences[start:end], dtype=np.float32)).to(device)
                if confidences is not None
                else None
            )
            ref_t, _ = model(x_t, c_t)
            refined_norm_all[start:end] = ref_t.cpu().numpy()

    refined_px = denormalize_spine_coordinates(refined_norm_all, centers, scales)
    return refined_px[0] if single else refined_px


def save_gcn_checkpoint(model: Any, save_path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
    """Save AnatomicalGCNRefiner state_dict and full architecture hyperparameters."""
    require_torch()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hparams": model.get_hparams(),
        "state_dict": model.state_dict(),
        "meta": extra_meta or {},
    }
    torch.save(payload, out)
    return out


def load_gcn_checkpoint(checkpoint_path: str | Path, device: str = "cpu") -> Tuple[Any, Dict[str, Any]]:
    """Restore an AnatomicalGCNRefiner model from a saved checkpoint file."""
    require_torch()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = AnatomicalGCNRefiner(**ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt.get("meta", {})


def train_gcn_refiner(
    train_coarse_px: np.ndarray,
    train_gt_px: np.ndarray,
    val_coarse_px: np.ndarray,
    val_gt_px: np.ndarray,
    train_conf: Optional[np.ndarray] = None,
    val_conf: Optional[np.ndarray] = None,
    gcn_cfg: Optional[Dict[str, Any]] = None,
    save_dir: str | Path = "runs/gcn_refiner",
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """Train AnatomicalGCNRefiner with early stopping and save best checkpoint + history JSON."""
    require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = gcn_cfg or {}
    graph_c = cfg.get("graph", {})
    model_c = cfg.get("gcn", {})
    loss_c = cfg.get("loss", {})
    train_c = cfg.get("training", {}).get("stage1_freeze_yolo", {})

    model = AnatomicalGCNRefiner(
        topology=str(graph_c.get("topology", "full_anatomical")),
        num_nodes=int(graph_c.get("num_nodes", NUM_CSXA_NODES)),
        hidden_dim=int(model_c.get("hidden_dim", 128)),
        num_layers=int(model_c.get("num_layers", 3)),
        dropout=float(model_c.get("dropout", 0.1)),
        use_confidence=bool(model_c.get("use_confidence", True)),
        use_relative_coords=bool(model_c.get("use_relative_coords", True)),
        use_node_identity=bool(model_c.get("use_node_identity", True)),
        max_offset_scale=float(model_c.get("max_offset_scale", 0.15)),
        add_self_loops=bool(graph_c.get("add_self_loops", True)),
        normalize=str(graph_c.get("normalize", "symmetric")),
    ).to(device)

    criterion = GeometricRefinementLoss(
        coord_loss=str(loss_c.get("coord_loss", "wing")),
        coord_weight=float(loss_c.get("coord_weight", 1.0)),
        bone_length_weight=float(loss_c.get("bone_length_weight", 0.2)),
        cobb_angle_weight=float(loss_c.get("cobb_angle_weight", 0.15)),
    ).to(device)

    # Normalize BOTH coarse inputs and GT targets using the SAME coarse center & scale
    # (at inference time only coarse predictions are known!)
    tr_in_norm, tr_c, tr_s = normalize_spine_coordinates(train_coarse_px)
    tr_gt_norm = (train_gt_px - tr_c) / tr_s

    va_in_norm, va_c, va_s = normalize_spine_coordinates(val_coarse_px)
    va_gt_norm = (val_gt_px - va_c) / va_s

    x_tr = torch.from_numpy(tr_in_norm.astype(np.float32))
    y_tr = torch.from_numpy(tr_gt_norm.astype(np.float32))
    c_tr = torch.from_numpy(train_conf.astype(np.float32)) if train_conf is not None else torch.ones((len(x_tr), 23))

    x_va = torch.from_numpy(va_in_norm.astype(np.float32)).to(device)
    y_va = torch.from_numpy(va_gt_norm.astype(np.float32)).to(device)
    c_va = (
        torch.from_numpy(val_conf.astype(np.float32)).to(device)
        if val_conf is not None
        else torch.ones((len(x_va), 23), device=device)
    )

    epochs = int(train_c.get("epochs", 150))
    batch_size = min(int(train_c.get("batch_size", 64)), max(1, len(x_tr)))
    lr = float(train_c.get("lr", 1e-3))
    weight_decay = float(train_c.get("weight_decay", 1e-4))
    patience = int(train_c.get("early_stopping_patience", 25))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "gcn_best.pt"

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    n_tr = len(x_tr)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        epoch_losses = []

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_tr[idx].to(device)
            by = y_tr[idx].to(device)
            bc = c_tr[idx].to(device)

            optimizer.zero_grad()
            pred_norm, _ = model(bx, bc)
            loss, _ = criterion(pred_norm, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))

        scheduler.step()
        train_loss = float(np.mean(epoch_losses))

        model.eval()
        with torch.no_grad():
            val_pred_norm, _ = model(x_va, c_va)
            val_loss_t, val_parts = criterion(val_pred_norm, y_va)
            val_loss = float(val_loss_t.cpu().item())

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_coord": val_parts["coord"],
                "val_bone": val_parts["bone"],
                "val_cobb": val_parts["cobb"],
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            save_gcn_checkpoint(model, best_ckpt, extra_meta={"best_epoch": best_epoch, "best_val_loss": best_val_loss})
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    history_path = out_dir / "gcn_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    best_model, _ = load_gcn_checkpoint(best_ckpt, device=device)
    return {
        "model": best_model,
        "best_checkpoint": best_ckpt,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "history_path": history_path,
        "history": history,
    }
