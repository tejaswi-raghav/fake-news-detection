import argparse, time, json, platform, sys, importlib.metadata, os
import pandas as pd, numpy as np, joblib
from sklearn.model_selection import ParameterGrid
from .common import ROOT, SEED, CONFIG, save, require
from .models import build_model
from .evaluate import score
from .benchmark import benchmark


def configurations(mode):
    configs = []
    for rep in ["word", "char"]:
        for model in ["NB", "LR", "SVM", "RF"]:
            configs.append(dict(model=model, rep=rep, C=1.0))
    for rep in ["word_char", "hybrid", "style"]:
        configs.append(dict(model="LR", rep=rep, C=1.0))
    for C in [v for v in CONFIG["C_values"] if v != 1.0]:
        for model in ["LR", "SVM"]:
            configs.append(dict(model=model, rep="word", C=C))
    for key, val in [
        ("lowercase", False),
        ("stop", True),
        ("lemma", True),
        ("title", False),
        ("unigram", True),
    ]:
        configs.append(dict(model="LR", rep="word", C=1.0, **{key: val}))
    configs.append(
        dict(
            model="LR",
            rep="word",
            C=1.0,
            max_features=6000,
            min_df=3,
            max_df=0.95,
            sublinear_tf=False,
        )
    )
    configs.append(dict(model="LR", rep="word", C=1.0, class_weight="balanced"))
    configs.append(dict(model="LR", rep="word", C=1.0, max_iter=2000))
    configs.append(
        dict(model="RF", rep="word", n_estimators=40, max_depth=15, min_samples_leaf=4)
    )
    configs.append(
        dict(
            model="RF", rep="word", n_estimators=120, max_depth=None, min_samples_leaf=1
        )
    )
    if (ROOT / "data/raw/glove.twitter.27B.25d.txt.gz").exists():
        for model in ["LR", "SVM", "RF"]:
            configs.append(dict(model=model, rep="glove", C=1.0))
    return configs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["quick", "full"], default="quick")
    p.add_argument(
        "--dataset", choices=["all", "ISOT", "WELFake", "LIAR"], default="all"
    )
    a = p.parse_args()
    require(ROOT / "data/processed/records.pkl")
    prep = json.loads((ROOT / "results/logs/preprocessing.json").read_text())
    if prep["scope"]["mode"] != a.mode or prep["scope"]["seed"] != SEED:
        raise SystemExit(
            "Mode/seed mismatch: rerun preprocessing with the same --mode and FND_SEED before training."
        )
    d = pd.read_pickle(ROOT / "data/processed/records.pkl")
    rows = []
    selection = {}
    configs = configurations(a.mode)
    save(
        ROOT / "results/logs/frozen_search.json",
        {
            "selection": "maximum validation macro-F1, then accuracy, then smaller index. Test never used to select. Fits on train only; no refit after validation.",
            "configs": configs,
            "mode": a.mode,
            "seed": SEED,
        },
    )
    for name in ["ISOT", "WELFake", "LIAR"]:
        if a.dataset not in ("all", name):
            continue
        ds = d[d.dataset == name]
        tr = ds[ds.split == "train"]
        va = ds[ds.split == "val"]
        te = ds[ds.split == "test"]
        candidates = []
        for i, conf in enumerate(configs):
            label = f'{name}_{i:02d}_{conf["model"]}_{conf["rep"]}'
            print("FIT", label, flush=True)
            m = build_model(**conf)
            t = time.perf_counter()
            try:
                m.fit(tr, tr.label)
            except LookupError as e:
                save(
                    ROOT / "results/logs" / f"{label}_skipped.json",
                    {"reason": "WordNet resource unavailable", "error": str(e)},
                )
                continue
            elapsed = time.perf_counter() - t
            vr, _, _ = score(m, va, va.label)
            path = ROOT / "models" / f"{label}.joblib"
            joblib.dump(m, path, compress=3)
            r = {
                "scope": a.mode,
                "seed": SEED,
                "train_n": len(tr),
                "validation_n": len(va),
                "run": label,
                "dataset": name,
                "model": conf["model"],
                "representation": conf["rep"],
                "config": conf,
                "validation_accuracy": vr["accuracy"],
                "validation_macro_f1": vr["macro_f1"],
                "train_seconds": elapsed,
            }
            candidates.append((r, path))
            save(ROOT / "results/metrics" / f"{label}_validation.json", r)
        best = max(
            candidates,
            key=lambda z: (z[0]["validation_macro_f1"], z[0]["validation_accuracy"]),
        )
        selection[name] = best[0]
        selected = joblib.load(best[1])
        joblib.dump(selected, ROOT / "models" / f"{name}_selected.joblib", compress=3)
        # Frozen validation decisions precede one final test evaluation for each predeclared candidate.
        for r, path in candidates:
            m = joblib.load(path)
            test, pred, s = score(m, te, te.label)
            r.update(test)
            r.update(benchmark(m, te, path))
            r["selected"] = r["run"] == best[0]["run"]
            rows.append(r)
            pd.DataFrame(
                {"id": te.id, "true": te.label, "pred": pred, "score": s}
            ).to_csv(
                ROOT / "results/metrics" / f'{r["run"]}_predictions.csv', index=False
            )
            save(ROOT / "results/metrics" / f'{r["run"]}.json', r)
        pd.DataFrame(rows).to_csv(ROOT / "results/metrics/experiments.csv", index=False)
        save(ROOT / "results/metrics/selection.json", selection)
    save(
        ROOT / "results/logs/environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "software": {
                x: importlib.metadata.version(x)
                for x in [
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "scipy",
                    "matplotlib",
                    "joblib",
                    "psutil",
                    "nltk",
                ]
            },
            "seed": SEED,
            "timing": "one process, serial candidates, RF two threads; median 5 batch runs; 20 one-record runs after warmup; preprocessing included; RSS is process snapshot, not isolated peak.",
        },
    )
    print("DONE", selection, flush=True)


if __name__ == "__main__":
    main()
