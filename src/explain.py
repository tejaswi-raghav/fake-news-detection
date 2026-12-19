"""Exact linear feature contributions, a transparent alternative to LIME."""

import argparse, json, re
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import numpy as np, pandas as pd, joblib
from .common import ROOT, save, require


def linear_explain(model, X):
    rep = model.named_steps["representation"]
    z = rep.transform(X)
    clf = model.named_steps["classifier"]
    names = rep.named_steps["features"].get_feature_names_out()
    coef = clf.coef_[0]
    v = z[0].toarray().ravel() if hasattr(z, "toarray") else z[0]
    contrib = v * coef
    return (
        names,
        coef,
        contrib,
        float(clf.intercept_[0]),
        float(model.decision_function(X)[0]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset", default="all", choices=["all", "ISOT", "WELFake", "LIAR"]
    )
    a = p.parse_args()
    require(ROOT / "results/metrics/experiments.csv")
    e = pd.read_csv(ROOT / "results/metrics/experiments.csv")
    d = pd.read_pickle(ROOT / "data/processed/records.pkl")
    result = (
        json.loads((ROOT / "results/metrics/explanations.json").read_text())
        if (ROOT / "results/metrics/explanations.json").exists()
        else {}
    )
    for name in ["ISOT", "WELFake", "LIAR"]:
        if a.dataset not in ("all", name):
            continue
        # Explain selected model if linear; otherwise best validation linear model, explicitly labelled.
        candidates = e[
            (e.dataset == name)
            & e.model.isin(["LR", "SVM"])
            & ~e.representation.eq("glove")
        ].sort_values(["validation_macro_f1", "validation_accuracy"], ascending=False)
        r = candidates.iloc[0]
        model = joblib.load(ROOT / "models" / f"{r.run}.joblib")
        te = d[(d.dataset == name) & (d.split == "test")]
        pred = model.predict(te)
        scores = model.decision_function(te)
        cases = []
        groups = {
            "correct": pred == te.label.to_numpy(),
            "false_positive": (pred == 1) & (te.label.to_numpy() == 0),
            "false_negative": (pred == 0) & (te.label.to_numpy() == 1),
        }
        for kind, mask in groups.items():
            indices = np.where(mask)[0]
            if not len(indices):
                continue
            idx = indices[np.argmax(np.abs(scores[indices]))]
            sample = te.iloc[[idx]]
            names, coef, contrib, intercept, decision = linear_explain(model, sample)
            order = np.argsort(np.abs(contrib))[-12:][::-1]
            cases.append(
                {
                    "kind": kind,
                    "id": sample.iloc[0].id,
                    "true": int(sample.iloc[0].label),
                    "pred": int(pred[idx]),
                    "score": decision,
                    "intercept": intercept,
                    "contribution_sum": float(contrib.sum()),
                    "sum_error": float(abs(intercept + contrib.sum() - decision)),
                    "text_excerpt": sample.iloc[0].body[:750],
                    "features": [
                        {"feature": str(names[i]), "contribution": float(contrib[i])}
                        for i in order
                    ],
                    "full_features": [
                        {"feature": str(names[i]), "contribution": float(contrib[i])}
                        for i in np.where(contrib != 0)[0]
                    ],
                }
            )
        names, coef, _, _, _ = linear_explain(model, te.iloc[:1])
        order = np.argsort(coef)
        result[name] = {
            "explained_run": r.run,
            "is_selected": bool(r.selected),
            "method": "exact additive feature-space decomposition of linear decision score; no causal or factual interpretation; not LIME; TF-IDF units, not token deletion effects",
            "global_real": [
                {"feature": str(names[i]), "weight": float(coef[i])} for i in order[:12]
            ],
            "global_fake": [
                {"feature": str(names[i]), "weight": float(coef[i])}
                for i in order[-12:][::-1]
            ],
            "cases": cases,
        }
    # Explanations of the actual validation-selected pipeline, including nonlinear RF winners.
    for name in ["ISOT", "WELFake", "LIAR"]:
        if a.dataset not in ("all", name):
            continue
        r = e[(e.dataset == name) & e.selected].iloc[0]
        m = joblib.load(ROOT / "models" / f"{name}_selected.joblib")
        te = d[(d.dataset == name) & (d.split == "test")]
        pred = m.predict(te)

        def score_fake(X):
            return (
                m.decision_function(X)
                if hasattr(m, "decision_function")
                else m.predict_proba(X)[:, 1]
            )

        scores = score_fake(te)
        center = 0.0 if hasattr(m, "decision_function") else 0.5
        cases = []
        classifier = m.named_steps["classifier"]
        fnames = (
            m.named_steps["representation"]
            .named_steps["features"]
            .get_feature_names_out()
        )
        weights = (
            classifier.feature_importances_
            if hasattr(classifier, "feature_importances_")
            else np.abs(classifier.coef_[0])
        )
        importance_map = dict(zip(fnames, weights))
        for kind, mask in {
            "correct": pred == te.label.to_numpy(),
            "false_positive": (pred == 1) & (te.label.to_numpy() == 0),
            "false_negative": (pred == 0) & (te.label.to_numpy() == 1),
        }.items():
            indices = np.where(mask)[0]
            if not len(indices):
                continue
            idx = indices[np.argmax(np.abs(scores[indices] - center))]
            sample = te.iloc[[idx]].copy()
            text = sample.iloc[0].title + " " + sample.iloc[0].body
            counts = Counter(
                t
                for t in re.findall(r"\w+", text.lower())
                if len(t) >= 3
                and (t not in ENGLISH_STOP_WORDS or t in {"not", "never", "nor"})
            )
            token_importance = lambda t: importance_map.get(t, 0.0) + sum(
                importance_map.get(t[i : i + n], 0.0)
                + importance_map.get("char__" + t[i : i + n], 0.0)
                for n in [3, 4, 5]
                for i in range(max(len(t) - n + 1, 0))
            )
            tokens = (
                sorted(counts, key=token_importance, reverse=True)[:8]
                + list(counts)[:8]
                + (["reuters"] if "reuters" in counts else [])
            )
            tokens = list(dict.fromkeys(tokens))
            effects = []
            for token in tokens:
                perturbed = sample.copy()
                for field in ["title", "body"]:
                    perturbed[field] = perturbed[field].map(
                        lambda text: re.sub(
                            r"\b" + re.escape(token) + r"\b", "", text, flags=re.I
                        )
                    )
                after = float(score_fake(perturbed)[0])
                effects.append(
                    {
                        "token": token,
                        "score_after_deletion": after,
                        "score_delta": float(scores[idx] - after),
                    }
                )
            cases.append(
                {
                    "kind": kind,
                    "id": sample.iloc[0].id,
                    "true": int(sample.iloc[0].label),
                    "pred": int(pred[idx]),
                    "original_score": float(scores[idx]),
                    "text_excerpt": sample.iloc[0].body[:750],
                    "effects": sorted(
                        effects, key=lambda x: abs(x["score_delta"]), reverse=True
                    ),
                }
            )
        clf = m.named_steps["classifier"]
        rep = m.named_steps["representation"]
        names = rep.named_steps["features"].get_feature_names_out()
        imp = (
            clf.feature_importances_
            if hasattr(clf, "feature_importances_")
            else np.abs(clf.coef_[0])
        )
        ii = np.argsort(imp)[-20:][::-1]
        result[name]["selected_pipeline"] = {
            "run": r.run,
            "model": r.model,
            "representation": r.representation,
            "global_importance_method": (
                "RF mean decrease in impurity (unsigned, training-derived, biased by feature opportunities)"
                if hasattr(clf, "feature_importances_")
                else "absolute linear coefficient"
            ),
            "global_importance": [
                {"feature": str(names[i]), "importance": float(imp[i])} for i in ii
            ],
            "local_method": "Delete all occurrences of each candidate word from title and body; rerun actual serialized pipeline. Candidates: first eight distinct eligible words plus eight words ranked by summed training global importance of matching unigram/internal character ngrams; Reuters publisher token added when present as an explicit shortcut probe. Score deltas are nonadditive, reflect normalization interactions, and are not causal effects.",
            "score_type": (
                "decision margin"
                if hasattr(m, "decision_function")
                else "uncalibrated class-1 score; not calibrated factual probability"
            ),
            "cases": cases,
        }
    save(ROOT / "results/metrics/explanations.json", result)
    print("Saved exact linear and selected-pipeline deletion explanations")


if __name__ == "__main__":
    main()
