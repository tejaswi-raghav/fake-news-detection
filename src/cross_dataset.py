"""Zero-retraining external evaluation with exposed-source overlap removal."""

import argparse, json
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.neighbors import NearestNeighbors
from .common import ROOT, save, require
from .preprocess import group_keys, canonical
from .evaluate import score


def audit_overlap(source, target):
    keys = set(k for r in source.itertuples() for k in group_keys(r.title, r.body))
    exact = target.apply(
        lambda r: any(k in keys for k in group_keys(r.title, r.body)), axis=1
    )
    remaining = target[~exact].copy()
    near = np.zeros(len(remaining), dtype=bool)
    if len(remaining):
        v = HashingVectorizer(
            n_features=2**18, ngram_range=(3, 3), alternate_sign=False, norm="l2"
        )
        sx = v.transform(source.body)
        tx = v.transform(remaining.body)
        nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(sx)
        dist, idx = nn.kneighbors(tx)
        for i, (distance, j) in enumerate(zip(dist[:, 0], idx[:, 0])):
            if distance <= 0.08:
                a = set(
                    zip(
                        *[
                            canonical(remaining.iloc[i].body).split()[k:]
                            for k in range(3)
                        ]
                    )
                )
                b = set(
                    zip(*[canonical(source.iloc[j].body).split()[k:] for k in range(3)])
                )
                near[i] = len(a & b) / max(len(a | b), 1) >= 0.8
    kept = remaining.iloc[np.where(~near)[0]]
    return kept, {
        "removed_exact": int(exact.sum()),
        "removed_near": int(near.sum()),
        "target_before": len(target),
        "target_after": len(kept),
        "near_rule": "nearest hashed word-trigram cosine >=0.92, then true trigram Jaccard >=0.80; exact canonical/title/prefix keys first",
    }


def main():
    p = argparse.ArgumentParser()
    p.parse_args()
    require(ROOT / "results/metrics/experiments.csv")
    d = pd.read_pickle(ROOT / "data/processed/records.pkl")
    e = pd.read_csv(ROOT / "results/metrics/experiments.csv")
    rows = []
    audits = {}
    for source in ["ISOT", "WELFake", "LIAR"]:
        m = joblib.load(ROOT / "models" / f"{source}_selected.joblib")
        base = e[(e.dataset == source) & e.selected].iloc[0]
        exposed = d[(d.dataset == source) & d.split.isin(["train", "val"])]
        for target in ["ISOT", "WELFake", "LIAR"]:
            te = d[(d.dataset == target) & (d.split == "test")]
            if source == target:
                clean = te
                audit = {
                    "removed_exact": 0,
                    "removed_near": 0,
                    "target_before": len(te),
                    "target_after": len(te),
                }
            else:
                clean, audit = audit_overlap(exposed, te)
            result, pred, s = score(m, clean, clean.label)
            row = {
                "source": source,
                "target": target,
                **result,
                "accuracy_drop": float(base.accuracy - result["accuracy"]),
                "macro_f1_drop": float(base.macro_f1 - result["macro_f1"]),
                **audit,
                "comparison": (
                    "in-domain"
                    if source == target
                    else (
                        "exploratory article/statement task transfer; not equivalent tasks"
                        if "LIAR" in [source, target]
                        else "overlap-filtered article transfer; shared Reuters provenance"
                    )
                ),
            }
            rows.append(row)
            audits[source + "->" + target] = audit
            pd.DataFrame(
                {"id": clean.id, "true": clean.label, "pred": pred, "score": s}
            ).to_csv(
                ROOT
                / "results/metrics"
                / f"transfer_{source}_{target}_predictions.csv",
                index=False,
            )
            print(source, target, result, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/metrics/cross_dataset.csv", index=False)
    save(ROOT / "results/logs/cross_overlap_audit.json", audits)


if __name__ == "__main__":
    main()
