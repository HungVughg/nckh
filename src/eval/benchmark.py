"""Computational efficiency benchmarking (Params, Size MB, MACs/FLOPs, Latency ms, FPS) for YOLO11-Pose & GCN."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.models.gcn_refiner import TORCH_AVAILABLE, compute_node_feature_dim


def estimate_gcn_complexity(
    num_nodes: int = 23,
    hidden_dim: int = 128,
    num_layers: int = 3,
    use_confidence: bool = True,
    use_relative_coords: bool = True,
    use_node_identity: bool = True,
) -> Dict[str, Any]:
    """Analytically compute exact parameter count and MACs for AnatomicalGCNRefiner (works with or without PyTorch)."""
    in_dim = compute_node_feature_dim(num_nodes, use_confidence, use_relative_coords, use_node_identity)

    # Input projection: Linear(in_dim -> hidden) + LayerNorm(hidden)
    p_in = (in_dim * hidden_dim + hidden_dim) + (2 * hidden_dim)
    macs_in = num_nodes * in_dim * hidden_dim

    # Each AnatomicalGraphConvBlock:
    # - lin_neighbor: Linear(H -> H, bias=False) => H*H
    # - lin_self: Linear(H -> H, bias=True) => H*H + H
    # - edge_importance: (N, N)
    # - LayerNorm(H) => 2*H
    p_blk = (hidden_dim * hidden_dim) + (hidden_dim * hidden_dim + hidden_dim) + (num_nodes * num_nodes) + (2 * hidden_dim)
    macs_blk = (
        num_nodes * hidden_dim * hidden_dim  # lin_neighbor
        + num_nodes * num_nodes * hidden_dim  # A_eff @ H
        + num_nodes * hidden_dim * hidden_dim  # lin_self
    )

    # Head: Linear(H -> H//2) + Linear(H//2 -> 2)
    h2 = hidden_dim // 2
    p_head = (hidden_dim * h2 + h2) + (h2 * 2 + 2)
    macs_head = num_nodes * (hidden_dim * h2 + h2 * 2)

    total_params = p_in + num_layers * p_blk + p_head
    total_macs = macs_in + num_layers * macs_blk + macs_head
    return {
        "component": "AnatomicalGCNRefiner",
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "params_total": int(total_params),
        "params_M": round(total_params / 1e6, 4),
        "approx_fp32_size_MB": round((total_params * 4) / (1024**2), 4),
        "macs": int(total_macs),
        "mflops": round((2 * total_macs) / 1e6, 4),
    }


def benchmark_gcn_latency(
    model: Any,
    device: str = "cpu",
    num_warmup: int = 15,
    num_runs: int = 100,
) -> Dict[str, Any]:
    """Measure real PyTorch wall-clock inference latency (ms/image) and FPS for AnatomicalGCNRefiner."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for benchmark_gcn_latency().")
    import torch

    model.eval().to(device)
    x = torch.randn(1, 23, 2, device=device)
    c = torch.ones(1, 23, device=device)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(x, c)
        if "cuda" in str(device) and torch.cuda.is_available():
            torch.cuda.synchronize()

        times_ms = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(x, c)
            if "cuda" in str(device) and torch.cuda.is_available():
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    params_total = sum(p.numel() for p in model.parameters())
    mean_ms = float(np.mean(times_ms))
    return {
        "Component": f"AnatomicalGCNRefiner ({model.topology})",
        "Device": str(device),
        "Params (M)": round(params_total / 1e6, 4),
        "Latency Mean (ms)": round(mean_ms, 3),
        "Latency SD (ms)": round(float(np.std(times_ms)), 3),
        "FPS": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def benchmark_yolo_latency(
    yolo_weights: str | Path,
    sample_image_path: str | Path,
    imgsz: int = 640,
    device: str = "cpu",
    num_warmup: int = 5,
    num_runs: int = 30,
) -> Dict[str, Any]:
    """Measure real inference latency (ms/image), FPS, params, and file size (MB) of a YOLO11/v8-Pose checkpoint."""
    from ultralytics import YOLO
    import torch

    weights_p = Path(yolo_weights)
    model = YOLO(str(weights_p))
    params_total = sum(p.numel() for p in model.model.parameters())
    size_mb = weights_p.stat().st_size / (1024**2) if weights_p.exists() else float("nan")

    for _ in range(num_warmup):
        model.predict(source=str(sample_image_path), imgsz=imgsz, device=device, verbose=False)
    if str(device) != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        model.predict(source=str(sample_image_path), imgsz=imgsz, device=device, verbose=False)
        if str(device) != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    return {
        "Component": weights_p.stem,
        "Device": str(device),
        "Params (M)": round(params_total / 1e6, 3),
        "Checkpoint (MB)": round(size_mb, 2) if np.isfinite(size_mb) else None,
        "Latency Mean (ms)": round(mean_ms, 2),
        "Latency SD (ms)": round(float(np.std(times_ms)), 2),
        "FPS": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def export_efficiency_table(records: List[Dict[str, Any]], output_dir: str | Path) -> Dict[str, Path]:
    """Export computational efficiency benchmark records to CSV, Markdown, and LaTeX."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)

    csv_p = out / "efficiency_benchmark.csv"
    md_p = out / "efficiency_benchmark.md"
    tex_p = out / "efficiency_benchmark.tex"

    df.to_csv(csv_p, index=False, encoding="utf-8-sig")

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) if pd.notna(row[c]) else "—" for c in cols) + " |")
    md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    col_spec = "l" + "r" * (len(cols) - 1)
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Computational complexity and inference speed comparison.}",
        r"\label{tab:efficiency_benchmark}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(c.replace("_", r"\_") for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        tex.append(" & ".join(str(row[c]).replace("_", r"\_") if pd.notna(row[c]) else "--" for c in cols) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex_p.write_text("\n".join(tex) + "\n", encoding="utf-8")

    return {"csv": csv_p, "markdown": md_p, "latex": tex_p}
