import argparse, json
import numpy as np, pandas as pd, joblib
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
from .common import ROOT, save, require


def score(model, X, y):
    pred = model.predict(X)
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    _, _, macro, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0
    )
    _, _, weighted, _ = precision_recall_fscore_support(
        y, pred, average="weighted", zero_division=0
    )
    s = (
        model.decision_function(X)
        if hasattr(model, "decision_function")
        else model.predict_proba(X)[:, 1]
    )
    result = {
        "n": len(y),
        "accuracy": accuracy_score(y, pred),
        "precision": p,
        "recall": r,
        "f1": f,
        "macro_f1": macro,
        "weighted_f1": weighted,
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
    if len(set(y)) == 2:
        result.update(
            roc_auc=roc_auc_score(y, s), average_precision=average_precision_score(y, s)
        )
    return result, pred, s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ISOT", choices=["ISOT", "WELFake", "LIAR"])
    a = p.parse_args()
    require(ROOT / "models" / f"{a.dataset}_selected.joblib")
    d = pd.read_pickle(ROOT / "data/processed/records.pkl")
    te = d[(d.dataset == a.dataset) & (d.split == "test")]
    m = joblib.load(ROOT / "models" / f"{a.dataset}_selected.joblib")
    r, _, _ = score(m, te, te.label)
    save(ROOT / "results/metrics" / f"{a.dataset}_reevaluation.json", r)
    print(r)


if __name__ == "__main__":
    main()
