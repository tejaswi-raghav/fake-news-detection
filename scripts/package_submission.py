"""Package research evidence and source without raw text, environments or caches."""

import hashlib, json, os, shutil, zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SUBMISSION_DIR", BASE / "submission")).resolve()
STUDENT = "2024A7PS0173U"
# Only these regenerable, non-selected checkpoints are omitted for the LMS limit.
OMITTED_CHECKPOINTS = {"models/LIAR_24_RF_word.joblib", "models/WELFake_27_RF_glove.joblib"}
MAX_ZIP_BYTES = 50_000_000


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    support = OUT / "Supporting_Materials"
    support.mkdir(exist_ok=True)
    for stem in ["Article.pdf", "Phase2_Slides.pptx"]:
        p = OUT / f"{STUDENT}_{stem}"
        if not p.exists():
            raise SystemExit(f"Mandatory deliverable missing: {p}. Build it first.")
    for name in ["figures", "metrics", "logs", "tables"]:
        dest = support / (
            {
                "figures": "Evaluation_Figures",
                "metrics": "Metrics_and_Predictions",
                "logs": "Experiment_Logs",
                "tables": "Tables",
            }[name]
        )
        shutil.copytree(BASE / "results" / name, dest, dirs_exist_ok=True)
    for ext in ["png", "svg"]:
        p = next((BASE / "results/figures").glob("figure01*." + ext))
        shutil.copy2(p, support / ("Architecture_Diagram." + ext))
    shutil.copy2(
        BASE / "results/metrics/experiments.csv", support / "Experiment_Results.csv"
    )
    shutil.copy2(
        BASE / "results/metrics/cross_dataset.csv",
        support / "Cross_Dataset_Results.csv",
    )
    for name in [
        "literature_audit.md",
        "literature_matrix.csv",
        "phase1_commitments.md",
    ]:
        shutil.copy2(BASE / "docs" / name, support / name)
    env = json.loads((BASE / "results/logs/environment.json").read_text())
    prep = json.loads((BASE / "results/logs/preprocessing.json").read_text())
    manifest = {
        "student_id": STUDENT,
        "scope": prep["scope"],
        "environment": env,
        "input_provenance": json.loads(
            (BASE / "results/logs/download_manifest.json").read_text()
        ),
        "excluded_from_zip": [
            "raw datasets",
            "pretrained vector archive",
            "processed news bodies",
            "virtual environment",
            "caches",
            "build previews",
            *sorted(OMITTED_CHECKPOINTS),
        ],
        "lms_zip_limit_bytes": MAX_ZIP_BYTES,
        "omitted_checkpoint_policy": "Two non-selected checkpoints omitted; all selected models, explanation models and all experiment records retained. Recreate omitted weights with the recorded training protocol.",
        "limitations": [
            "quick article sample, one seed",
            "LIAR is a restricted binary statement task",
            "WELFake and ISOT share origins",
            "some full literature texts inaccessible",
            "no matched transformer run",
            "local RSS snapshot is not isolated peak",
        ],
        "source_hashes": {
            str(p.relative_to(BASE)): sha(p)
            for p in sorted(BASE.rglob("*"))
            if p.is_file()
            and not p.is_symlink()
            and p.suffix in [".py", ".mjs", ".yaml", ".toml"]
            and not any(
                x in p.parts for x in ["node_modules", "__pycache__", "submission"]
            )
        },
    }
    (support / "Reproducibility_Manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    codezip = OUT / f"{STUDENT}_Code.zip"
    excludes = {
        *OMITTED_CHECKPOINTS,
        ".cache",
        "data/raw",
        "data/processed",
        "submission",
        "node_modules",
        ".pytest_cache",
        "__pycache__",
        "slides/presentation_source/build",
    }
    with zipfile.ZipFile(
        codezip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as z:
        for p in sorted(BASE.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(BASE)
            s = rel.as_posix()
            if any(s == x or s.startswith(x + "/") or x in rel.parts for x in excludes):
                continue
            if p.suffix in [".pyc", ".DS_Store"]:
                continue
            z.write(p, Path("fake-news-detection") / rel)
    if codezip.stat().st_size >= MAX_ZIP_BYTES:
        raise SystemExit(f"ZIP exceeds LMS limit: {codezip.stat().st_size} bytes")
    checklist = """# Submission checklist\n\nStudent ID: 2024A7PS0173U\n\n- [x] Article PDF, editable PowerPoint and code ZIP generated.\n- [x] Genuine source datasets acquired and hashes recorded.\n- [x] Quick-mode experiments recorded; no synthetic research metrics.\n- [x] Validation-only model selection and held-out tests.\n- [x] Frozen transfer evaluation with overlap audit.\n- [x] Global and local linear explanations.\n- [x] Tests, prediction recomputation and artifact consistency checks.\n- [x] PDF pages and slide previews visually inspected.\n- [x] Phase 1 continuity and citation corrections documented.\n\n## Incomplete or deliberately limited requirements\n\n- Full-corpus experiments and repeated-seed uncertainty analyses were not executed.\n- Several primary literature full texts were inaccessible.\n- No matched transformer baseline supports numerical parity or speed-up claims.\n- LIAR/article transfer is an exploratory task-mismatch stress test.\n- Corpus independence and complete semantic near-duplicate removal cannot be guaranteed.\n- Editable slide rebuild requires the documented Artifact Tool runtime.\n- No actual plagiarism/Turnitin report was produced.\n\nSee Completion_Report.md and Supporting_Materials for actual measured outcomes.\n"""
    (OUT / "SUBMISSION_CHECKLIST.md").write_text(checklist)
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
        for p in OUT.iterdir()
        if p.is_file() and p.suffix in [".pdf", ".pptx", ".zip"]
    }
    (support / "Submission_File_Hashes.json").write_text(json.dumps(files, indent=2))
    print(json.dumps(files, indent=2))


if __name__ == "__main__":
    main()
