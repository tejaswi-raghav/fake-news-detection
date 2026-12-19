"""Record raw schemas/missingness/label counts without estimating model parameters."""

from .preprocess import load_raw
from .common import ROOT, save


def main():
    out = {}
    for name, d in load_raw().items():
        body = d.body.fillna("").astype(str)
        length = body.str.len()
        out[name] = {
            "raw_rows": len(d),
            "columns": list(d.columns),
            "missing_title": int(d.title.isna().sum()),
            "missing_body": int(d.body.isna().sum()),
            "empty_body": int(body.str.strip().eq("").sum()),
            "excluded_binary_mapping_or_invalid_label": int(
                (~d.label.isin([0, 1])).sum()
            ),
            "original_label_counts": (
                d.raw_label.value_counts(dropna=False).to_dict()
                if "raw_label" in d
                else d.label.value_counts(dropna=False).to_dict()
            ),
            "body_character_length_quantiles": length.quantile(
                [0, 0.25, 0.5, 0.75, 0.95, 1]
            ).to_dict(),
        }
    save(ROOT / "results/logs/schema_audit.json", out)
    print(out)


if __name__ == "__main__":
    main()
