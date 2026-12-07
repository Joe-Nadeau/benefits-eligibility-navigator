import sys
import pandas as pd
from ..rules import wic_eligibility

REQUIRED = [
  "household_size",
  "gross_monthly_income",
  "receives_snap",
  "receives_medicaid",
  "receives_tanf",
  "receives_lachip",
  "receives_lamoms",
  "has_pregnant_member",
  "has_child_under_5",
  "is_louisiana_resident"
]


def generate_wic_labels(data, include_reasons=False):
    """Return a labels DataFrame for `data` (clean, null-free)."""
    missing_cols = [c for c in REQUIRED if c not in data.columns]
    if missing_cols:
        raise ValueError(f"data is missing columns: {missing_cols}")
    if data[REQUIRED].isna().any().any():
        raise ValueError("data has nulls in rule inputs; label from the CLEAN "
                         "file (wic_eligibility would treat NaN income as eligible)")

    df = data.copy()
    results = df.apply(lambda row: wic_eligibility(row), axis=1)

    ids = data["household_id"] if "household_id" in data.columns \
        else pd.Series(range(len(data)), index=data.index)
    labels = pd.DataFrame({
        "household_id": ids.to_numpy(),
        "wic_eligible": results.map(lambda r: r["eligible"]).astype(bool).to_numpy(),
    })
    if include_reasons:
        labels["wic_reason"] = results.map(lambda r: r["reason"]).to_numpy()
    return labels


def load_xy(features_csv, labels_csv, feature_cols, label_col="wic_eligible"):
    """Join a data file and a labels file on household_id (or row number)."""
    X = pd.read_csv(features_csv)
    y = pd.read_csv(labels_csv)
    if "household_id" in X.columns:
        merged = X.merge(y[["household_id", label_col]], on="household_id", how="inner")
    else:
        assert len(X) == len(y), "row counts differ and no household_id to join on"
        merged = X.assign(**{label_col: y[label_col].to_numpy()})
    return merged[feature_cols], merged[label_col]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_path = args[0] if args else "data/la_households_synthetic.csv"
    out_path = args[1] if len(args) > 1 else "data/labels/wic_labels.csv"
    labels = generate_wic_labels(pd.read_csv(data_path),
                                  include_reasons="--reasons" in sys.argv)
    labels.to_csv(out_path, index=False)
    print(f"wrote {len(labels)} labels to {out_path} "
          f"(eligible: {labels.wic_eligible.mean():.1%})")