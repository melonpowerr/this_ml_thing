"""Build reference statistics used by the API (defaults + drift baseline)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mi_mortality.reference import write_reference_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/raw/mi/MI.data"))
    parser.add_argument("--out", default=str(ROOT / "artifacts/reference_stats.json"))
    parser.add_argument("--reference-csv", default=str(ROOT / "artifacts/reference_train.csv"))
    args = parser.parse_args()

    stats = write_reference_stats(args.data, args.out, args.reference_csv)
    print(f"Reference stats written to {args.out}")
    print(f"Train rows: {stats['train_rows']}, features: {len(stats['features'])}")
    print(f"Reference train CSV: {args.reference_csv}")


if __name__ == "__main__":
    main()
