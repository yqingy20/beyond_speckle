"""Reproduce the isolated E3 k5 supplement without changing the frozen protocol."""
import argparse
from pathlib import Path

from src.analysis.selected_e3_k5 import run
from tools.selected_e3_k5_figures import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-results', type=Path, required=True,
                        help='Model project root (contains results/selection.json) or a ZIP of it')
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    output = run(args.root, args.model_results)
    build(args.root, output)
    print(f'Created isolated E3 k5 image-analysis supplement: {output}')


if __name__ == '__main__':
    main()
