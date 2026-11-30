"""Train the fair-price model and save it to models/price_model.joblib.

Usage:
    python train.py                       # uses data/cars.csv if present, else synthetic demo data
    python train.py --data path/to/file.csv
"""
import argparse
from pathlib import Path

from src import data as D
from src import model as M


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the used-car fair-price model")
    parser.add_argument("--data", type=Path, default=D.DATA_PATH, help="CSV with CarDekho-style columns")
    args = parser.parse_args()

    df, source = D.load_training_data(args.data)
    if source == "synthetic":
        print("WARNING: no dataset found - training on SYNTHETIC demo data. Add data/cars.csv for real results.")
    snapshot = D.CURRENT_YEAR if source == "synthetic" else None
    bundle = M.train(df, source, snapshot)
    M.save(bundle)

    m = bundle["metrics"]
    print(f"Data source      : {source} ({m['rows']} rows, snapshot year {bundle['snapshot_year']})")
    print(f"MAE              : Rs {m['mae_inr']:,.0f}")
    print(f"Median error     : {m['median_error_pct']:.1f}%")
    print(f"R2               : {m['r2']:.3f}")
    print(f"80% range covers : {m['range_coverage_pct']:.1f}% of unseen cars")
    print("Top features     :", ", ".join(f"{k} ({v}%)" for k, v in list(bundle['importance'].items())[:5]))
    print(f"Saved model to {M.MODEL_PATH}")


if __name__ == "__main__":
    main()
