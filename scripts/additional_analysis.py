"""Conditional exact binomial intervals from saved genuine predictions."""

from pathlib import Path
import json
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parents[1]


def main():
    e = pd.read_csv(BASE / "results/metrics/experiments.csv")
    rows = []
    for r in e[e.selected].itertuples():
        p = pd.read_csv(BASE / f"results/metrics/{r.run}_predictions.csv")
        k = int((p.true == p.pred).sum())
        ci = binomtest(k, len(p)).proportion_ci(confidence_level=0.95, method="exact")
        rows.append(
            {
                "dataset": r.dataset,
                "run": r.run,
                "correct": k,
                "n": len(p),
                "accuracy": k / len(p),
                "ci95_low": ci.low,
                "ci95_high": ci.high,
                "method": "Clopper-Pearson exact binomial; conditional on fixed selected pipeline and observed sample; independent-trial assumption may be violated by shared sources",
            }
        )
    pd.DataFrame(rows).to_csv(
        BASE / "results/metrics/selected_accuracy_intervals.csv", index=False
    )
    splits = pd.read_csv(BASE / "results/tables/split_manifest.csv")
    baseline = []
    for r in e[e.selected].itertuples():
        train = splits[(splits.dataset == r.dataset) & (splits.split == "train")]
        majority = int(train.label.value_counts().sort_index().idxmax())
        p = pd.read_csv(BASE / f"results/metrics/{r.run}_predictions.csv")
        pred = [majority] * len(p)
        baseline.append(
            {
                "dataset": r.dataset,
                "majority_label_from_training": majority,
                "n": len(p),
                "accuracy": accuracy_score(p.true, pred),
                "macro_f1": f1_score(p.true, pred, average="macro", zero_division=0),
                "method": "predict source training majority label; ties choose class0; no test-label tuning",
            }
        )
    pd.DataFrame(baseline).to_csv(
        BASE / "results/metrics/majority_baselines.csv", index=False
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
