# Explainable and Lightweight Fake News Detection Using NLP

Tejaswi Raghavendra Banda — **2024A7PS0173U**  
BITS Pilani, Dubai Campus. Concept Integration Assessment 2, November 2026.

This project predicts patterns associated with fake/real dataset labels. **It does
not independently establish factual truth. Predictions require external evidence
and human review.** No generative model replaces the trained classifier.

## Research questions and Phase 1 continuity

1. How do lightweight classical models trade predictive quality against compute?
2. How does a frozen classifier transfer to another collection?
3. Which transformed features influence its predictions?

The original commitments, implementation distinctions and bibliographic corrections
are in `docs/phase1_commitments.md` and `docs/literature_audit.md`. All fifteen
Phase 1 studies were searched; several complete primary texts were inaccessible.
No quantitative superiority over an unmeasured transformer is claimed.

## Recorded scope

The delivered evidence is **quick mode**: 4,000 genuine cleaned ISOT records,
4,000 genuine cleaned WELFake records, and 7,996 restricted-binary LIAR statements.
ISOT/WELFake each use 2,800/600/600 train/validation/test records; LIAR retains
6,424/788/784 official assignments after exclusions and duplicate control.
Seed: 173. No synthetic record contributes to empirical results.

The recorded outputs include the complete frozen search, validation records,
final test predictions, cross-dataset predictions, audits, serialized models,
measured timing and size, and exact linear explanations. `results/metrics/experiments.csv`
and `cross_dataset.csv` are the authoritative numerical tables. Full mode is
implemented but **was not executed**. Its performance is unknown.

## Install

Python 3.12+ is required by the pinned NumPy/SciPy dependencies. The recorded run used Python 3.13 on macOS arm64.
The exact installed package versions are pinned in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run subsequent commands from this repository directory. A network connection and
several GB of local disk space are needed for raw news files, GloVe and generated
models. No GPU is required. The Conda alternative is `environment.yml`, provided
as an environment specification; it was not separately exercised.

## Sources, preparation, and licenses

Original sources:

- ISOT: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
- ISOT archive: https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip
- WELFake: https://zenodo.org/records/4561253
- LIAR: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
- Stanford GloVe: https://nlp.stanford.edu/projects/glove/
- Compact GloVe 25d repack: https://zenodo.org/records/3237458

```bash
python -m src.download_data --embeddings --wordnet
python -m src.preprocess --mode quick
```

The loader requires `data/raw/Fake.csv`, `True.csv`, `WELFake_Dataset.csv`,
`train.tsv`, `valid.tsv`, `test.tsv`, and, for the embedding experiments,
`glove.twitter.27B.25d.txt.gz`. WordNet lives under `data/raw/nltk_data`.
If automatic download fails, follow `data/README.md` and place the exact files
there. Downloads fail with an actionable URL/path rather than substituting data.
File sizes and SHA256 values are in `results/logs/download_manifest.json`.
Raw datasets and the large vector archive are not redistributed. External text
and vectors retain their source rights; the MIT license covers this project code.

**Label warning:** the downloaded WELFake CSV uses 0=real, 1=fake, despite inverted
Zenodo prose. The loader checks polarity using 38,030 exact bodies matched against
known ISOT file labels; all agree with this convention. See
`results/logs/welfake_label_audit.json`. This is evidence of corpus overlap too.

Unified positive class: 1=fake-associated pattern. LIAR maps `pants-fire`/`false`
to 1 and `true`/`mostly-true` to 0. It excludes `barely-true`/`half-true`.
This is a restricted task, not equivalent to LIAR six-class evaluation or to
long-article veracity labels. Speaker/history metadata never enters the model.

Cleaning removes missing/short bodies (<5 canonical words), invalid labels,
conflicting exact groups and canonical duplicates. Connected title/prefix groups
are deduplicated before stratified article splitting. See preprocessing audit
and split IDs. Transfer additionally filters exact/title/prefix matches against
source train+validation and performs a trigram cosine/Jaccard near-match audit.
This does not establish complete independence or detect every paraphrase.

## Train, evaluate, explain

```bash
python -m src.train --mode quick
python -m src.evaluate --dataset ISOT
python -m src.cross_dataset
python -m src.explain
python scripts/generate_figures.py
python scripts/additional_analysis.py
```

The same operations can run in order through:

```bash
python scripts/run_all.py --mode quick
```

Use the orchestrator's resume option (see `--help`) to reuse completed training
and regenerate downstream analyses. The recorded run executed the same stages;
see `results/logs/cli_verification.json` for actual command checks.

To run the unexecuted larger protocol, use `--mode full` with `scripts/run_all.py`.
Full preprocessing removes the article sample cap. Full mode writes the same
output paths, so first copy the recorded results elsewhere. Do not mix full and
quick metrics. Standalone training checks the preprocessing scope matches its mode.

## Architecture and configuration

`configs/experiment.yaml` controls the seed, article sample cap, split ratios,
vocabulary bounds, n-grams and regularization values. The frozen effective search
is in `results/logs/frozen_search.json`. Source training alone fits vocabulary,
IDF, scaling, embeddings vocabulary subset and model parameters. Selection uses
source validation macro-F1, then validation accuracy and fixed order. Test labels
never choose candidates. All fixed candidates receive one final descriptive test.

- Word unigram/bigram TF-IDF and character 3–5-gram TF-IDF.
- Multinomial NB, logistic regression, linear SVM, bounded random forest.
- Optional signed mean GloVe with LR/SVM/RF, never Multinomial NB.
- Hybrid word+character+scaled style features with regularized logistic regression.
- Style: word count, mean word length, lexical diversity, punctuation, capitals.
- Preprocessing and regularization experiments plus hybrid ablations.

GloVe averages known token occurrences into 25 dimensions and returns zeros when
none are known. Only pretrained vectors for source training tokens are retained;
tokens absent from the source training vocabulary remain OOV on transfer. This restriction is documented.
WordNet lemmatization uses the default noun rule, not a contextual POS tagger.
The combined vectorizer resource experiment changes several settings together
and cannot isolate each setting's causal effect.

Global signed coefficients and local `feature value * coefficient` contributions
explain linear models in feature space. They reconstruct the decision margin;
they are neither LIME surrogates nor causal explanations. For a nonlinear winner,
the explanation file explicitly identifies a separately selected linear comparator.
Cases include correct predictions and highest-margin FP/FN when present. For an
actual selected forest, additional impurity importances and full-pipeline word-deletion
score deltas explain that pipeline directly. Forest deletion effects are nonadditive,
and impurity importance is biased. A decision margin or raw class score is not a
calibrated probability.

## Inference

```bash
python -m src.predict --dataset ISOT --text "Paste the text of an article for independent human review here."
```

Supply at least five words of actual article text and optionally `--title`.
The output states the pattern label and its limitations. It does not present an
uncalibrated score as probability. `results/logs/inference_smoke.json` records an
actual held-out-record inference check; the README input is an interface example.
Only load trusted Joblib artifacts, because deserialization can execute Python code.

## Rebuild article, slides, and submission

```bash
python scripts/build_report.py
python scripts/build_slides.py
python scripts/package_submission.py
python scripts/verify_submission.py
```

The article builder reads recorded results and produces a 14-page PDF with
ReportLab; `paper/article_source.txt` contains its generated text. The system
architecture and all research figures have reproducible PNG/SVG sources.

The PowerPoint is editable. Rebuilding it requires Node.js and OpenAI Artifact
Tool available in the Codex bundled runtime; see the wrapper for `SLIDES_NODE`
and `ARTIFACT_TOOL_MODULE` overrides. The PPTX itself opens without those tools.
This environment-specific slide-authoring dependency is not an ordinary pip
package. Fonts use available equivalents as documented by the builders.

Expected submission files:

- `submission/2024A7PS0173U_Article.pdf`
- `submission/2024A7PS0173U_Phase2_Slides.pptx`
- `submission/2024A7PS0173U_Code.zip`
- `submission/Supporting_Materials/`: figures, CSV tables, audits and manifest.

The code ZIP excludes raw news, large vectors, caches and virtual environments.
Small trained pipelines, split IDs and research output records are included.
Accuracy confidence intervals and source-training-majority baselines come from
`additional_analysis.py`, which is also the final orchestrated stage. The package script records file hashes and the verifier recomputes metrics from
saved predictions, checks document consistency, opens PDF/PPTX structures, checks
ZIP integrity and verifies exact filenames.

## Tests and reproducibility

```bash
python -m pytest -q
```

Synthetic fixtures test mechanics only. Tests cover normalization, invalid and
conflicting records, labels, negation preservation, serialization, vocabulary
leakage, overlap filtering, explanation reconstruction and real split disjointness
when downloaded data are present. Recorded predictions enable independent metric
recomputation without redistributing article text. Numerical last-bit differences
and timing variation can occur across library/BLAS/platform combinations.

## Limitations and troubleshooting

ISOT/WELFake share large source pools. LIAR transfer is an exploratory stress test
with different document and label semantics. Article sampling and one random seed
limit external validity and uncertainty estimates. English-only classification,
source artifacts, label uncertainty, missing external evidence and uncalibrated
scores prevent factual-verification claims. No matched transformer, multilingual,
semantic duplicate or production serving experiment was completed.

If data are missing, run the downloader or follow `data/README.md`. If WordNet is
missing, rerun with `--wordnet`; lemmatization must not be silently presented as
completed when skipped. If memory is tight, lower vocabulary/cap in the YAML and
rerun all stages in a separate output copy. Doing so creates a new experiment,
not reproduction of the delivered numbers. If a dataset URL moves, use its source
record and retain a new hash rather than silently replacing the corpus.

## LMS file-size limit

The submission ZIP stays below 50,000,000 bytes using maximum standard ZIP
compression. Two non-selected, regenerable checkpoints are omitted:
`models/LIAR_24_RF_word.joblib` and `models/WELFake_27_RF_glove.joblib`.
All selected pipelines, explanation models, all 84 experiment records/predictions,
source code and tests remain included. The omitted weights can be regenerated
with the recorded training command; their metrics remain unchanged.
