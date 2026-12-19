"""Recompute empirical metrics and check paper, slide and archive consistency."""

import ast, hashlib, json, os, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd
from pypdf import PdfReader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

BASE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SUBMISSION_DIR", BASE / "submission")).resolve()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_pred(row, predfile):
    p = pd.read_csv(predfile)
    assert len(p) == row["n"], predfile
    assert np.isclose(accuracy_score(p.true, p.pred), row["accuracy"])
    if "roc_auc" in row and pd.notna(row["roc_auc"]):
        assert np.isclose(roc_auc_score(p.true, p.score), row["roc_auc"])
    if "average_precision" in row and pd.notna(row["average_precision"]):
        assert np.isclose(
            average_precision_score(p.true, p.score), row["average_precision"]
        )
    for avg, name in [
        ("binary", "f1"),
        ("macro", "macro_f1"),
        ("weighted", "weighted_f1"),
    ]:
        pr, re, f, _ = precision_recall_fscore_support(
            p.true, p.pred, average=avg, zero_division=0
        )
        assert np.isclose(f, row[name]), (predfile, name)
        if avg == "binary":
            assert np.isclose(pr, row["precision"]) and np.isclose(re, row["recall"])
    cm = row["confusion_matrix"]
    cm = ast.literal_eval(cm) if isinstance(cm, str) else cm
    assert np.array_equal(confusion_matrix(p.true, p.pred, labels=[0, 1]), cm)


def main():
    m = BASE / "results/metrics"
    e = pd.read_csv(m / "experiments.csv")
    cross = pd.read_csv(m / "cross_dataset.csv")
    for _, r in e.iterrows():
        check_pred(r, m / f"{r.run}_predictions.csv")
    for _, r in cross.iterrows():
        check_pred(r, m / f"transfer_{r.source}_{r.target}_predictions.csv")
        base = e[(e.dataset == r.source) & e.selected].iloc[0]
        assert np.isclose(base.accuracy - r.accuracy, r.accuracy_drop)
        assert np.isclose(base.macro_f1 - r.macro_f1, r.macro_f1_drop)
    paper = PdfReader(OUT / "2024A7PS0173U_Article.pdf")
    assert 10 <= len(paper.pages) <= 15
    txt = "\n".join(p.extract_text() for p in paper.pages)
    assert "2024A7PS0173U" in txt
    pm = json.loads((BASE / "paper/article_metrics.json").read_text())
    for r in pm["selected"]:
        source = e[e.run == r["run"]].iloc[0]
        for key in [
            "accuracy",
            "macro_f1",
            "validation_macro_f1",
            "train_seconds",
            "single_ms_median",
        ]:
            assert np.isclose(source[key], r[key])
        assert f"{source.accuracy*100:.2f}%" in txt
    for r in pm["cross"]:
        source = cross[
            (cross.source == r["source"]) & (cross.target == r["target"])
        ].iloc[0]
        assert np.isclose(source.accuracy, r["accuracy"]) and np.isclose(
            source.macro_f1, r["macro_f1"]
        )
    deck = OUT / "2024A7PS0173U_Phase2_Slides.pptx"
    with zipfile.ZipFile(deck) as z:
        assert z.testzip() is None
        slides = [
            n
            for n in z.namelist()
            if n.startswith("ppt/slides/slide") and n.endswith(".xml")
        ]
        assert len(slides) == 12
        alltext = " ".join(z.read(n).decode() for n in slides)
        assert "2024A7PS0173U" in alltext
        assert (
            len(
                [
                    n
                    for n in z.namelist()
                    if "/charts/chart" in n and n.endswith(".xml")
                ]
            )
            >= 3
        )
        assert (
            len(
                [
                    n
                    for n in z.namelist()
                    if n.startswith("ppt/notesSlides/notesSlide") and n.endswith(".xml")
                ]
            )
            == 12
        )
    sm = BASE / "results/logs/slides_source_manifest.json"
    if sm.exists():
        manifest = json.loads(sm.read_text())
        for name, value in manifest.get("sources", {}).items():
            assert sha(BASE / name) == value, name

        def walk(v):
            if isinstance(v, dict):
                if "sha256" in v and ("path" in v or "file" in v):
                    path = Path(v.get("path", v.get("file")))
                    path = path if path.is_absolute() else BASE / path
                    assert sha(path) == v["sha256"], path
                for x in v.values():
                    walk(x)
            elif isinstance(v, list):
                for x in v:
                    walk(x)

        walk(manifest)
    ex = json.loads((m / "explanations.json").read_text())
    for ds in ex.values():
        for case in ds["cases"]:
            assert case["sum_error"] < 1e-5
            if "full_features" in case:
                fullsum = sum(float(x["contribution"]) for x in case["full_features"])
                assert np.isclose(fullsum + case["intercept"], case["score"], atol=1e-5)
    archive = OUT / "2024A7PS0173U_Code.zip"
    assert archive.stat().st_size < 50_000_000, "LMS ZIP must be below 50 MB"
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert any(n.endswith("README.md") for n in z.namelist())
        for dataset in ["ISOT", "WELFake", "LIAR"]:
            assert f"fake-news-detection/models/{dataset}_selected.joblib" in z.namelist()
        for info in ex.values():
            assert f"fake-news-detection/models/{info['explained_run']}.joblib" in z.namelist()
        assert not any(
            "/data/raw/" in n or "/data/processed/" in n or "node_modules/" in n
            for n in z.namelist()
        )
    result = {
        "passed": True,
        "candidate_prediction_files_recomputed": len(e),
        "transfer_prediction_files_recomputed": len(cross),
        "pdf_pages": len(paper.pages),
        "slides": 12,
        "explanation_reconstruction": True,
        "zip_integrity": True,
        "zip_bytes": archive.stat().st_size,
        "below_50_decimal_mb": True,
    }
    (OUT / "Supporting_Materials/Verification_Report.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
