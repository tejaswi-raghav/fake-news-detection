"""Create an honest submission status from recorded evidence."""

from pathlib import Path
import os, json
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SUBMISSION_DIR", BASE / "submission")).resolve()


def main():
    e = pd.read_csv(BASE / "results/metrics/experiments.csv")
    c = pd.read_csv(BASE / "results/metrics/cross_dataset.csv")
    s = e[e.selected]
    env = json.loads((BASE / "results/logs/environment.json").read_text())
    prep = json.loads((BASE / "results/logs/preprocessing.json").read_text())
    lines = [
        "# Completion report",
        "",
        "Tejaswi Raghavendra Banda — 2024A7PS0173U",
        "BITS Pilani, Dubai Campus — 18 November 2026",
        "",
        "**Status: research artifacts generated from a completed reduced-scope experiment. Full-scale requirements and inaccessible full texts remain limited as listed below.**",
        "",
        "## Artifacts generated",
        "",
        "- 2024A7PS0173U_Article.pdf: research article with verified page-count and visual layout review.",
        "- 2024A7PS0173U_Phase2_Slides.pptx: 12 editable slides with speaker notes and native charts/tables.",
        "- 2024A7PS0173U_Code.zip: tested source, configuration, fitted models, reproducibility evidence and documentation.",
        "- Supporting_Materials: PNG/SVG architecture, ten principal figures plus auxiliary explanations, experiment CSVs, predictions, audits and manifest.",
        "",
        "## Actual experiments",
        "",
        f"{len(e)} candidate pipelines were fit on genuine source training records, validated, and finally evaluated. "
        + str(len(c))
        + " source/target cells include three in-domain references and six frozen-transfer measurements.",
        "",
        "E1: NB/LR/SVM/RF word and character baselines. E2: word/character/pooled pretrained 25d GloVe representations. E3: bounded regularization, weighting, iteration and forest parameter sensitivity; explicit held-out validation grid, not cross-validation. E4: transfer without retraining, with text overlap removal. E5: word+character+style and style-only ablations. E6: exact linear decompositions, errors where observed, plus selected-forest impurity ranking and word-deletion sensitivity. E7: same-machine fit duration, batch/single inference latency, compressed size and process RSS.",
        "",
        "## Sources successfully accessed",
        "",
        "| Dataset | Raw rows | Retained for experiment |",
        "|---|---:|---:|",
    ]
    for name in ["ISOT", "WELFake", "LIAR"]:
        lines.append(
            f'| {name} | {prep[name]["raw_rows"]:,} | {prep[name]["selected_rows"]:,} |'
        )
    lines += [
        "",
        "Source URLs, file hashes and schemas are recorded. Pretrained GloVe Twitter 25d and WordNet were accessed. The WELFake prose/CSV polarity conflict was resolved using 38,030 exact article matches with known ISOT source labels; actual raw 0=real,1=fake. This also proves substantial shared article ancestry.",
        "",
        "## Validation-selected models and measured in-domain performance",
        "",
        "| Source | Selected pipeline | Validation macro-F1 | Held-out accuracy | Held-out macro-F1 | Test n |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in s.itertuples():
        lines.append(
            f"| {r.dataset} | {r.model}/{r.representation} | {r.validation_macro_f1:.4f} | {r.accuracy:.4f} | {r.macro_f1:.4f} | {r.n} |"
        )
    lines += [
        "",
        "There is no single universally best model across non-equivalent tasks. Each identity was chosen on its own source validation data before test scoring. Removing Reuters from one genuine real-labeled ISOT article changes the selected forest fake-class score from 0.000 to 0.775 and flips its label, exposing publisher-marker sensitivity despite the perfect in-domain test.",
        "",
        "## Measured frozen transfer",
        "",
        "| Source | Target | Accuracy | Macro-F1 | Accuracy drop (pp) | Retained target n |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in c[c.source != c.target].itertuples():
        lines.append(
            f"| {r.source} | {r.target} | {r.accuracy:.4f} | {r.macro_f1:.4f} | {r.accuracy_drop*100:+.2f} | {r.n} |"
        )
    lines += [
        "",
        "ISOT/WELFake remain related collections after overlap filtering. All LIAR/article transfers are exploratory task-mismatch stress tests; they are not equivalent article-veracity benchmarks.",
        "",
        "## Computational benchmark",
        "",
        "| Selected source model | Fit seconds | Batch ms/record | Single median ms | Single p95 ms | Artifact MiB | Process RSS MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s.itertuples():
        lines.append(
            f"| {r.dataset} | {r.train_seconds:.3f} | {r.batch_ms_per_record:.4f} | {r.single_ms_median:.4f} | {r.single_ms_p95:.4f} | {r.artifact_bytes/1048576:.3f} | {r.process_rss_mb:.1f} |"
        )
    lines += [
        "",
        f'Hardware/platform: {env["platform"]}; machine {env["machine"]}; {env["cpu_count"]} logical CPUs. Timings include preprocessing under local load and warm caches. RSS is a shared-process snapshot, not isolated peak memory. Different-hardware literature numbers are not a valid speed baseline.',
        "",
        "## Verification performed",
        "",
        "- Dependency installation succeeded; pip dependency integrity check passed.",
        "- Imports and compile checks passed.",
        "- All 11 unit/integration tests pass with prepared data. They cover preparation, labels, signed-feature compatibility, leakage, repeat-fit determinism, serialization, inference, exact explanation reconstruction and actual split isolation. An independently unpacked ZIP passes 10 tests and skips the one requiring excluded raw/processed data; inference works for all three saved models without those datasets.",
        "- Real held-out inference via CLI succeeded; no synthetic record contributes to research metrics.",
        "- Evaluation, frozen transfer, explanation, figure generation and orchestrator resume stages executed.",
        "- Article and slide values load recorded exports; saved predictions independently recompute reported metrics.",
        "- PDF rendered for page/layout inspection; slides rendered individually and checked. Native chart/table and PowerPoint ZIP structures verified.",
        "- Code ZIP integrity and exclusion of raw datasets, vector archive, environments and caches verified.",
        "",
        "Machine-readable QA evidence is in Supporting_Materials/Verification_Report.json and Experiment_Logs. README distinguishes exercised reproduction from unexecuted full mode and from the separate, unexercised Conda specification.",
        "",
        "## Remaining limitations or blockers",
        "",
        "- Full-corpus and repeated-seed runs were not executed. The article results are explicitly quick mode.",
        "- Several subscription/IEEE primary full texts were inaccessible. All 15 entries were searched; access limits and provisional metadata are documented.",
        "- No matched transformer run: the transformer-competitiveness part of RQ1 remains only partially answered.",
        "- Shared publishers, edited duplicates and semantic overlap can remain after the documented audit.",
        "- LIAR is a restricted binary short-statement task, with two ambiguous categories excluded.",
        "- English-only text patterns do not independently verify facts, establish causality, or supply calibrated probabilities.",
        "- PowerPoint rebuilding requires the documented Codex Artifact Tool runtime; the editable PPTX opens independently.",
        "- No real Turnitin report or deployed Streamlit demonstration was generated. Neither is implied by the delivered artifacts.",
        "",
        "Every empirical conclusion is limited to the recorded corpus construction, partitions, hardware and evaluation conditions. Independent evidence and human review remain necessary.",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "Completion_Report.md").write_text("\n".join(lines) + "\n")
    print(OUT / "Completion_Report.md")


if __name__ == "__main__":
    main()
