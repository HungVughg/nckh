"""CLI Script 01: Generate a synthetic CSXA V3.0-compatible mock dataset for pipeline testing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mock_generator import generate_mock_csxa_dataset
from src.utils.config import get_landmark_names, load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic CSXA V3.0 dataset for local testing.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "data/sample_mock"))
    parser.add_argument("--num-samples", type=int, default=30, help="Number of synthetic X-rays (default: 30)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    landmark_names = get_landmark_names(args.config)

    paths = generate_mock_csxa_dataset(
        output_dir=args.output_dir,
        landmark_names=landmark_names,
        num_samples=args.num_samples,
        seed=seed,
    )
    print(f"[OK] Generated {args.num_samples} synthetic CSXA V3.0 samples:")
    print(f"  - Images:   {paths['images_dir']}")
    print(f"  - JSONs:    {paths['labels_dir']}")
    print(f"  - Metadata: {paths['metadata_excel']}")


if __name__ == "__main__":
    main()
