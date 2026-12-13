"""Reproduce model-independent tables and figures under analysis_v2 only."""
import argparse
from pathlib import Path

from src.analysis.dataset_v2 import compute_tables
from src.analysis.figures_v2 import make_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "results/analysis_v2"
    tables = compute_tables(root, output)
    captions = make_figures(root, tables, output)
    print(f"Wrote {len(tables)} CSV tables and {len(captions)} figures to {output}")


if __name__ == "__main__":
    main()
