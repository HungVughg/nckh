"""Automated pytest suite for Step 7 / Milestone M6 (Demo app syntax, full repository completeness check)."""

from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_demo_app_syntax_is_valid() -> None:
    app_path = PROJECT_ROOT / "app/demo_app.py"
    assert app_path.exists()
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))
    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "run_app" in func_names


def test_all_research_deliverables_exist() -> None:
    required_files = [
        "README.md",
        "LICENSE",
        ".gitignore",
        "requirements.txt",
        "configs/project.yaml",
        "configs/yolo11_pose_csxa.yaml",
        "configs/yolo_experiments.yaml",
        "configs/hybrid_gcn.yaml",
        "docs/01_problem_specification.md",
        "docs/02_literature_review.md",
        "docs/03_github_and_colab_guide.md",
        "docs/04_anatomical_graph.md",
        "docs/05_evaluation_protocol.md",
        "docs/06_thesis_report_outline.md",
        "docs/07_full_thesis_report_draft.md",
        "docs/references.bib",
        "scripts/01_generate_mock_data.py",
        "scripts/02_eda_and_validate.py",
        "scripts/02b_verify_excel_consistency.py",
        "scripts/03_prepare_yolo_dataset.py",
        "scripts/03b_verify_augmentations.py",
        "scripts/04_train_yolo.py",
        "scripts/05_train_gcn.py",
        "scripts/06_train_hybrid.py",
        "scripts/07_evaluate_all.py",
        "scripts/08_infer_demo.py",
        "scripts/09_generate_architecture_diagram.py",
        "notebooks/00_colab_run_all_in_one.ipynb",
        "notebooks/01_colab_train_yolo11_pose.ipynb",
        "notebooks/02_colab_train_hybrid_gcn.ipynb",
        "notebooks/03_colab_evaluate_and_ablation.ipynb",
        "app/demo_app.py",
        "reports/figures/system_architecture.png",
        "reports/figures/graph_23nodes_full_anatomical.png",
        "reports/figures/adjacency_matrix_full_anatomical.png",
    ]
    missing = [rel for rel in required_files if not (PROJECT_ROOT / rel).exists()]
    assert not missing, f"Missing required M6 deliverables: {missing}"
