"""Generuje tabele (CSV) i wykresy (PNG) z surowych wyników w data/raw/.

Przykład:
    python scripts/make_plots.py
    python scripts/make_plots.py --raw data/raw --out results --physical-cores 6 --n 100000000
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from plots import make_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Make tables and figures from raw results.")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--physical-cores", type=int, default=6,
                        help="physical cores; larger p is marked as logical threads")
    parser.add_argument("--n", type=int, default=None,
                        help="sample count for scaling plots (default: the largest in the data)")
    args = parser.parse_args()

    created, skipped = make_all(args.raw, args.out, args.physical_cores, args.n)
    for path in created:
        print(f"created {path}")
    if skipped:
        print("skipped (missing input): " + ", ".join(skipped))
    print(f"{len(created)} files written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())