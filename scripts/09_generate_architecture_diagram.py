"""CLI Script 09 (Package A): Render publication-grade System Architecture Diagram (Figure 1) for thesis report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def render_system_architecture(save_path: str | Path) -> Path:
    """Draw clean publication-grade block diagram of the Hybrid YOLO11-Pose-GCN framework."""
    fig, ax = plt.subplots(figsize=(15.5, 6.2), dpi=200)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_color: str = "white") -> None:
        # Header band + rounded main box
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.0,
            zorder=2,
        )
        ax.add_patch(box)
        header_h = 0.62
        header = patches.FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=ec,
            edgecolor=ec,
            linewidth=1.0,
            zorder=3,
        )
        ax.add_patch(header)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center", fontsize=8.4, color="#0F172A", linespacing=1.35, zorder=4)

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", color="#334155", lw=2.0),
            zorder=5,
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.22, label, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#334155")

    # Title banner
    ax.text(
        7.75,
        5.82,
        "Proposed Hybrid Framework: YOLO11-Pose–GCN for 23 Cervical Spine Landmarks & C2–C7 Cobb Angle",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    # Stage boxes (left to right)
    draw_box(
        0.25, 2.05, 2.25, 3.15,
        "1. Input Radiograph",
        "CSXA V3.0 Lateral\nCervical X-ray\n(PNG, 4,963 scans)\n\nLetterbox 640 / 800\nfliplr = 0.0\n(Preserves L/R anatomy)",
        fc="#F1F5F9", ec="#475569",
    )

    draw_box(
        3.05, 2.05, 2.85, 3.15,
        "2. Stage 1: YOLO11-Pose",
        "Single-Stage Detector\n(Backbone + PAN Neck\n+ 23-Keypoint Head)\n\nOutputs:\n• Spine BBox (C2–C7)\n• Coarse Coords P (23×2)\n• Confidences c (23×1)",
        fc="#DBEAFE", ec="#1D4ED8",
    )

    draw_box(
        6.45, 2.05, 2.75, 3.15,
        "3. Graph & Features",
        "Zero-Mean / RMS-Scale\nCoord Normalization\n\n28-dim Node Features:\n[x, y, conf, Δ_nb, e_id]\n\n23-Node Graph A_norm:\nIntra-body + Disc Links",
        fc="#FEF3C7", ec="#D97706",
    )

    draw_box(
        9.75, 2.05, 2.75, 3.15,
        "4. Stage 2: Residual GCN",
        "3-Layer Anatomical GCN\n(Hidden=128, ~0.11M Params)\nLearnable Edge Mask M\n\nPredicts Bounded ΔP:\nP_ref = P_norm + α·tanh(·)\nExact Denormalization",
        fc="#DCFCE7", ec="#15803D",
    )

    draw_box(
        13.05, 2.05, 2.25, 3.15,
        "5. Clinical Outputs",
        "Refined 23 Landmarks\n(C2–C7, px & mm)\n\nVector C2–C7 Cobb (°)\nLordotic (+) / Kyphotic (−)\n\nClinical Review Flag\n(Low C2/C7 Conf Guard)",
        fc="#FCE7F3", ec="#BE185D",
    )

    # Forward arrows (concise labels centered neatly above arrows)
    draw_arrow(2.58, 3.62, 2.98, 3.62)
    draw_arrow(5.98, 3.62, 6.38, 3.62, "P, c")
    draw_arrow(9.28, 3.62, 9.68, 3.62, "H, Â")
    draw_arrow(12.58, 3.62, 12.98, 3.62, "P_ref")

    # Bottom training supervision & zero-leakage callout boxes (clean 3-line wrapped text)
    loss_box = patches.FancyBboxPatch(
        (6.45, 0.25),
        8.85,
        1.28,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor="#EEF2FF",
        edgecolor="#4F46E5",
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(loss_box)
    ax.text(
        10.875,
        0.89,
        "Geometric Refinement Loss (Frozen YOLO + Leak-Free Train-Only Noise Aug):\n"
        "L_total = λ_coord · L_Wing(P_ref, P*) + λ_bone · L_BoneLength + λ_cobb · L_Cobb(C2–C7)\n"
        "(Zero validation/test statistics used during training; val kept strictly clean for Early Stopping)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#1E1B4B",
        linespacing=1.42,
    )

    # Dashed supervision arrow from loss box up to GCN
    ax.annotate(
        "",
        xy=(11.12, 1.98),
        xytext=(11.12, 1.60),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#4F46E5", lw=1.8, ls="--"),
    )

    eval_box = patches.FancyBboxPatch(
        (0.25, 0.25),
        5.65,
        1.28,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor="#F8FAFC",
        edgecolor="#64748B",
        linewidth=1.4,
        linestyle="--",
        zorder=2,
    )
    ax.add_patch(eval_box)
    ax.text(
        3.075,
        0.89,
        "Locked Test-Set Protocol (70/15/15 Stratified, 3 Seeds):\n"
        "Landmarks: MRE (px/mm), SDR (1–4 mm), PCK\n"
        "C2–C7 Cobb: MAE, RMSE, ICC(2,1), Bland–Altman, Wilcoxon p",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#334155",
        linespacing=1.42,
    )

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = render_system_architecture(root / "reports/figures/system_architecture.png")
    print(f"[OK] Rendered publication System Architecture Diagram -> {out}")


if __name__ == "__main__":
    main()
