"""Build a fourteen-page article directly from recorded experimental evidence."""

import json, sys, os
from pathlib import Path
from xml.sax.saxutils import escape as E
import pandas as pd
from report_layout import *

OUT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(os.environ.get("SUBMISSION_DIR", BASE / "submission"))
    / "2024A7PS0173U_Article.pdf"
)
M = BASE / "results/metrics"
F = BASE / "results/figures"
L = BASE / "results/logs"


def load(path):
    return json.loads(Path(path).read_text())


def pc(x):
    return f"{float(x)*100:.2f}%"


def num(x):
    return f"{float(x):.3f}"


def image_named(prefix, maxh=245):
    files = sorted(F.glob(prefix + "*.png"))
    if not files:
        raise FileNotFoundError(prefix)
    return fig(files[0], maxh=maxh)


def fmt(row):
    return f"{row.dataset}: {row.model}/{row.representation}, accuracy {pc(row.accuracy)}, macro-F1 {float(row.macro_f1):.4f}"


def make():
    e = pd.read_csv(M / "experiments.csv")
    cross = pd.read_csv(M / "cross_dataset.csv")
    transfer = cross[(cross.source == "ISOT") & (cross.target == "WELFake")].iloc[0]
    prep = load(L / "preprocessing.json")
    env = load(L / "environment.json")
    lit = load(BASE / "docs/literature.json")
    selected = e[e.selected.astype(str).str.lower() == "true"].copy()
    sel = selected.set_index("dataset")
    a = sel.loc["ISOT"]
    w = sel.loc["WELFake"]
    l = sel.loc["LIAR"]
    intervals = pd.read_csv(M / "selected_accuracy_intervals.csv").set_index("dataset")
    majority = pd.read_csv(M / "majority_baselines.csv").set_index("dataset")
    pages = []
    # PAGE 1
    pages.append(
        [
            p(
                "Explainable and Lightweight Fake News Detection Using NLP",
                "ResearchTitle",
            ),
            p("A Cross-Dataset Evaluation of Machine Learning Models", "ResearchH2"),
            p(
                "Tejaswi Raghavendra Banda<br/>Student ID: 2024A7PS0173U<br/>BITS Pilani, Dubai Campus<br/>Concept Integration Assessment 2: Model Design and Implementation<br/>18 November 2026",
                "ResearchSmall",
            ),
            sub("Abstract"),
            p(
                f"Text classifiers can achieve strong results on curated news collections while failing to generalize to unfamiliar text. This study implements the classical machine-learning programme proposed in Phase 1 and examines predictive quality, transfer, and interpretability under a reproducible CPU protocol. Genuine ISOT and WELFake article records are sampled for a reduced-scope benchmark, while LIAR retains its official partitions after a conservative binary-label restriction. Word and character TF-IDF, pooled pretrained GloVe vectors, and a hybrid of lexical and stylistic features feed Naive Bayes, logistic regression, linear support vector machines, and random forests where compatible. Hyperparameters and representations are selected using source validation macro-F1. The selected ISOT model achieves {pc(a.accuracy)} test accuracy and {a.macro_f1:.4f} macro-F1; the selected WELFake model achieves {pc(w.accuracy)} and {w.macro_f1:.4f}. LIAR reaches {pc(l.accuracy)} and {l.macro_f1:.4f} under the restricted task. Frozen ISOT transfer reaches {pc(transfer.accuracy)} accuracy on {int(transfer.n)} overlap-filtered WELFake articles. A Reuters-deletion diagnostic flips one selected ISOT prediction as its fake-class score rises from 0.000 to 0.775; exact linear contributions provide a complementary explanation. The experiments support a practical, inspectable baseline, but shared article origins, uncertain source labels, and the difference between statements and articles constrain external validity. These models estimate dataset-label patterns and do not independently establish factual truth. The study reports measured computational costs without claiming superiority to an unmeasured transformer baseline."
            ),
            h("1. Introduction"),
            p(
                "The Phase 1 project proposed a feasible fake-news text classifier rather than a retrieval or evidence-verification system. This distinction determines the scope of Phase 2: the target is a dataset label, and an apparently convincing prediction can still be factually wrong. A high score on a random article split may reflect publisher language or collection procedures rather than reasoning about a claim."
            ),
            p(
                "Three measurable objectives guide the study: compare predictive accuracy and computational cost among lightweight models; quantify accuracy and macro-F1 change when a frozen model crosses datasets; and explain global and individual linear decisions. The contribution is a reproducible project-scale evaluation with explicit overlap controls and limitations, building on earlier benchmarking and hybrid research [1]-[15]."
            ),
        ]
    )
    # PAGE 2
    rows = [["Ref.", "Study / architecture", "Evidence and relevance"]]
    for x in lit:
        rows.append(
            [
                f'[{x["id"]}] {x["year"]}',
                x["authors"].split(",")[0] + "; " + x["architecture"],
                x["key_finding"] + " " + x["relevance"],
            ]
        )
    pages.append(
        [
            h("2. Literature survey and Phase 1 continuity"),
            p(
                "All fifteen Phase 1 studies were searched using publisher pages, author manuscripts, institutional records, and DOI metadata. Accessible full text or methods were inspected where available; several subscription and IEEE records exposed only metadata or abstracts. Table 1 preserves the complete study set. The accompanying literature matrix records dataset, representation, architecture, metrics, cost reporting, limitations, access status, and traceable URLs for every entry."
            ),
            table(rows, [42, 190, 255], 7.1),
            caption(
                "Table 1. The fifteen Phase 1 studies, with evidence restricted to inspected material. The detailed audit accompanies the code."
            ),
            p(
                "Classical baselines [2] offer bounded lexical modeling; CNN-RNN [3] combines local and sequential evidence; contextual hybrids [4], [12], [13] introduce richer representations; evidence graphs [8] require retrieved support. Their differing corpora and protocols prevent a matched efficiency ranking. This motivates a controlled lightweight benchmark rather than a novelty claim. The audit changes interpretation without changing the objectives. Khan et al. [2] describe separate within-dataset splits in the inspected protocol, so Phase 1 attribution of explicit train-on-one/test-on-another transfer is unsupported. Nasir et al. [3] explicitly mention generalization experiments. MCred [13] evaluates multiple collections, contrary to the original single-dataset summary. Shaik et al. [11] ends on page 405; Mahmud et al. [15] is an ICICI contribution. Online and issue dates are distinguished for [10] and [14]. No external accuracy is used as a matched leaderboard or speed comparison."
            ),
        ]
    )
    # PAGE3
    counts = []
    for name in ["ISOT", "WELFake", "LIAR"]:
        q = prep[name]
        counts.append(
            [
                name,
                q["raw_rows"],
                q["after_exact"],
                q["after_group_dedup"],
                q["selected_rows"],
            ]
        )
    pages.append(
        [
            h("3. Datasets and label semantics"),
            p(
                "Table 2 and Figure 3 summarize observed counts. ISOT consists of article title/body records from Reuters and outlets identified as unreliable. Its True.csv and Fake.csv files supply source labels, not independently rechecked truth assessments [19]. WELFake combines existing news collections and includes Reuters material [17], so the two article datasets cannot be presumed independent. LIAR [16] contains short fact-checked political statements and metadata. Only statement text enters this classifier; speaker identity and truthfulness-history counts are excluded."
            ),
            table(
                [["Dataset", "Raw rows", "After exact", "After groups", "Used"]]
                + counts,
                [75, 90, 100, 110, 112],
            ),
            caption(
                "Table 2. Observed loader and cleaning counts. Article datasets use the configured quick-mode cap; LIAR retains available official split records after filtering."
            ),
            image_named("figure03", 220),
            caption(
                "Figure 3. Genuine record class counts by dataset after the implemented cleaning and sampling protocol."
            ),
            sub("3.1 Binary harmonization and its limits"),
            p(
                "The unified positive class is 1, interpreted as the dataset fake-pattern label; class 0 is the corresponding real-pattern label. ISOT uses the originating CSV file. LIAR maps pants-fire and false to 1, and mostly-true and true to 0. Barely-true and half-true are excluded because their boundary is ambiguous for a binary comparison. This restriction changes LIAR prevalence and difficulty and must not be compared with a six-class score."
            ),
            p(
                "WELFake polarity is established in the recorded label audit by matching article bodies against the known ISOT file labels. The Zenodo description states 0=fake and 1=real, but downloaded-file behavior must take precedence when that statement conflicts with exact record matches. In the downloaded files, 38,030 exact article matches of at least twenty words agree completely with raw 0=real and 1=fake, and none agree with the reversed prose mapping. The implemented mapping and agreement counts are retained in the audit. No label polarity is inferred from a desired model score."
            ),
            p(
                "All download URLs, file sizes and cryptographic hashes are recorded. Raw news text and the large pretrained vector archive are excluded from the submission ZIP because public availability does not itself establish unrestricted redistribution rights."
            ),
        ]
    )
    # PAGE4
    pages.append(
        [
            h("3.2 Preprocessing and leakage safeguards"),
            p(
                "Figure 2 tracks the preparation workflow. Cleaning applies Unicode normalization and canonical word extraction for identity checks. Missing bodies become empty strings and records below five canonical words are removed. Titles may be empty. Invalid labels are excluded. Exact canonical body duplicates are removed, and conflicting-label exact groups are discarded. A connected-component audit then groups shared first-40-word body prefixes or canonical titles of at least five words and retains one representative per component. Conflicting groups are discarded."
            ),
            image_named("figure02", 245),
            caption(
                "Figure 2. Implemented preparation and training workflow. Learned transformations see source training records only."
            ),
            p(
                "The title/prefix rule is a conservative and reproducible near-duplicate heuristic, not a comprehensive semantic similarity detector. It can remove articles that share boilerplate, and it can miss edited copies or paraphrases. This trade-off is preferable to an undocumented claim that the data are contamination-free. Original row identifiers and the final dataset/split/label assignments remain in split_manifest.csv."
            ),
            p(
                "After cleaning, quick mode samples an equal number per class from each article dataset with seed 173. The article split is stratified 70% training, 15% validation, and 15% test. LIAR uses official train, validation, and test assignments after filtering and duplicate control. Learned vocabulary, document frequencies, maximum-absolute scaling, and model parameters fit on training only."
            ),
            sub("3.3 Transfer audit"),
            p(
                "For each source-target pair, the target test set is audited against source development text before inference. Matching exact bodies and conservative title/prefix keys are excluded and counted. Surviving targets also receive a nearest-neighbor audit using hashed word-trigram cosine similarity of at least 0.92 followed by true trigram Jaccard similarity of at least 0.80. Models do not retrain or tune on target labels. This creates a pair-specific evaluation population: a matrix cell may have a different denominator from another cell. Reported differences combine task shift with those population differences."
            ),
            p(
                "Lowercasing, stopword filtering with preserved negations, noun lemmatization, word n-gram choice, and title inclusion are controlled experiments rather than universal cleaning rules. Preserving punctuation and case in the source text also permits stylistic and case-sensitive ablations. The canonical identity text is distinct from the model input."
            ),
        ]
    )
    # PAGE5
    pages.append(
        [
            h("4. Proposed methodology and system architecture"),
            image_named("figure01", 310),
            caption(
                "Figure 1. Actual research architecture. Feature families feed compatible classical classifiers; validation selection precedes frozen final and transfer evaluation."
            ),
            sub("4.1 Text representations"),
            p(
                "Figure 1 summarizes the architecture. Word TF-IDF uses unigram/bigram features; character TF-IDF uses character 3-5-grams. Each branch has a bounded vocabulary and float32 sparse output. Smoothed inverse document frequency and L2 document normalization follow the recorded scikit-learn vectorizer configuration. Sublinear term frequency reduces the influence of repeated tokens. The study also compares a unigram alternative and a constrained vocabulary/document-frequency configuration."
            ),
            p(
                "Pretrained GloVe Twitter vectors [18] contain 25 coordinates per token. The embedding transformer retains vectors for tokens observed in source training text, averages known token occurrences for each document, and emits a zero vector when none are known. Consequently, unseen target tokens cannot gain vectors through target inspection. Mean pooling loses word order, negation scope, and fine-grained claim structure. Signed GloVe coordinates are incompatible with Multinomial Naive Bayes and are used only with compatible classifiers."
            ),
            sub("4.2 Hybrid and classifiers"),
            p(
                "The experimental hybrid concatenates word TF-IDF, character TF-IDF and five interpretable style measures: word count, mean word length, lexical diversity, punctuation ratio and uppercase ratio. Training-fitted maximum-absolute scaling controls style magnitude. Logistic regression regularizes the combined representation. Word-only, word-plus-character and style-only variants test the contribution of each branch."
            ),
            p(
                "Naive Bayes models nonnegative feature likelihoods; logistic regression uses a penalized linear decision function; linear SVM optimizes a margin objective; random forest aggregates bounded decision trees. The hybrid is a candidate, not a predetermined winner. Prediction loads the same serialized preprocessing pipeline used during evaluation."
            ),
        ]
    )
    # PAGE6
    pages.append(
        [
            h("5. Algorithms and mathematical definitions"),
            sub("Algorithm 1. Prepare and split each dataset"),
            p(
                "Input: source files, schema, positive-label convention, seed, mode.<br/>1. Validate body/title fields and map admissible labels.<br/>2. Remove empty/short bodies, invalid labels and conflicting exact groups.<br/>3. Build body, title and prefix identity keys; resolve connected groups.<br/>4. Retain one representative from each admissible group.<br/>5. In quick mode, sample the configured balanced article cap.<br/>6. Preserve LIAR official assignments; otherwise make stratified 70/15/15 splits.<br/>7. Save row identifiers, cleaning counts, file hashes and split assignments."
            ),
            sub("Algorithm 2. Train and select without test feedback"),
            p(
                "Input: source train T, validation V, frozen candidate configurations C.<br/>1. For each c in C, construct a fresh feature-estimator Pipeline.<br/>2. Fit all learned transformations and the classifier on T only.<br/>3. Predict V and record validation macro-F1 and accuracy.<br/>4. Select the maximum validation macro-F1, breaking ties by validation accuracy and deterministic configuration order.<br/>5. Freeze the selected identity before final test evaluation.<br/>6. Evaluate fixed candidates once on held-out test text; serialize predictions and timing evidence. Do not use these test results to change selection."
            ),
            sub("Algorithm 3. Frozen cross-dataset evaluation"),
            p(
                "Input: selected source model, source development keys, target official/held-out test.<br/>1. Remove target test records matching source exact/title/prefix keys.<br/>2. Filter surviving targets by hashed trigram cosine and verified Jaccard near-matches; then apply the source-fitted feature pipeline without target training.<br/>3. Record denominator, predictions, confusion counts, accuracy and macro-F1.<br/>4. Subtract target score from the source in-domain score.<br/>5. Mark statement/article transfers exploratory and record residual overlap risk."
            ),
            sub("Algorithm 4. Exact linear explanation"),
            p(
                "Transform a selected document into feature vector x. Extract signed coefficient w and intercept b. Rank global coefficients by sign and magnitude. For a local prediction, rank the active contributions c<sub>j</sub> = x<sub>j</sub>w<sub>j</sub>. Verify that b plus the sum of all contributions reconstructs the decision score. Show a readable subset while retaining the complete numerical decomposition. These transformed-feature contributions replace a sampled local surrogate and do not require LIME. If the selected pipeline is a forest, also rank impurity-based feature importances and measure local complete-pipeline word-deletion score changes. Forest deletion effects are nonadditive and its class scores are uncalibrated."
            ),
            sub("Metrics"),
            p(
                "For positive class 1, precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 = 2PR/(P+R). Macro-F1 averages the two class F1 values equally; weighted-F1 weights them by support. Accuracy is the proportion correct. Zero-division behavior is explicitly controlled in scoring. ROC-AUC uses a continuous decision score rather than hard labels. Average precision summarizes positive-class ranking."
            ),
            p(
                "The accuracy degradation is A(source test) - A(target test). The same definition applies to macro-F1. A negative difference denotes an increase on the evaluated target population, not proof of general robustness. No paired significance claim follows from comparing independent target datasets."
            ),
        ]
    )
    # PAGE7
    split = pd.read_csv(BASE / "results/tables/split_manifest.csv")
    sr = [["Dataset", "Train", "Validation", "Test"]]
    for name in ["ISOT", "WELFake", "LIAR"]:
        vc = split[split.dataset == name].split.value_counts()
        sr.append([name, vc.get("train", 0), vc.get("val", 0), vc.get("test", 0)])
    pages.append(
        [
            h("6. Experimental setup and reproducibility"),
            p(
                f"The recorded experiment contains {len(e)} fitted and finally evaluated candidate pipelines across three datasets. It is a reduced-scope quick-mode study, not a full-corpus benchmark. Table 3 reports the exact retained partitions. The immutable candidate configuration list, validation JSON records, final predictions, preprocessing audit and model-selection record permit reconstruction of the analysis."
            ),
            table(sr, [122, 122, 122, 121]),
            caption(
                "Table 3. Actual disjoint record counts used by the recorded experiment."
            ),
            p(
                f'The environment reports Python {E(env["python"].split()[0])}, platform {E(env["platform"])}, machine {E(env["machine"])} and {env["cpu_count"]} logical CPUs. All candidates run on the same machine. Relevant software versions are '
                + ", ".join(E(k) + " " + E(v) for k, v in env["software"].items())
                + "."
            ),
            sub("6.1 Candidate search and regularization"),
            p(
                "The finite, prespecified search covers four learners with word and character features, hybrid ablations, pooled GloVe with compatible estimators, logistic and SVM C values 0.1, 1 and 10, and preprocessing choices. The implementation enumerates an explicit source-validation grid, rather than using GridSearchCV or claiming cross-validation. This preserves a separate validation partition and per-candidate fit-time and artifact records at project scale. Random forest resource limits and variants, class weighting, vectorizer limits and maximum iterations are preserved in frozen_search.json and each serialized configuration."
            ),
            p(
                "Small C imposes stronger linear regularization and may underfit; large C permits a closer fit and may increase variance. Forest depth and leaf size similarly constrain complexity. Training a richer word-plus-character representation expands the vocabulary and memory footprint, so small validation improvements must be weighed against cost. Validation remains a noisy estimate because this study uses one seed and one partition per article dataset."
            ),
            sub("6.2 Measurement conditions"),
            p(
                "Training duration measures the feature fit and estimator fit. Serialized artifact size includes the original candidate pipeline file; a separately reserialized selected copy may differ in bytes. Inference timing includes transformation and prediction, with warm-up followed by repeated batch and single-record calls. Batch milliseconds per record represents amortized throughput; the single-record median and p95 represent observed local timings rather than a service-level guarantee. Hardware load, Python overhead and caching can affect these measurements."
            ),
            p(
                "The process resident-set-size snapshot is approximate memory evidence and includes allocations from previous candidates in the same process. It is not a peak or an isolated incremental model footprint. No GPU or transformer benchmark is measured. Software installation and artifact-build logs are retained separately from research predictions. The supplied quick and full modes share the protocol, but full mode has not been run and its outcomes are unknown."
            ),
        ]
    )
    # PAGE8
    rows = [
        [
            "Dataset",
            "Selected pipeline",
            "Val macro-F1",
            "Test accuracy",
            "Test macro-F1",
        ]
    ]
    for r in selected.itertuples():
        rows.append(
            [
                r.dataset,
                r.model + "/" + r.representation,
                f"{r.validation_macro_f1:.4f}",
                pc(r.accuracy),
                f"{r.macro_f1:.4f}",
            ]
        )
    pages.append(
        [
            h("7. Results and discussion"),
            sub("7.1 Validation-selected in-domain performance"),
            table(rows, [62, 118, 100, 105, 102]),
            caption(
                "Table 4. One model per dataset chosen entirely by source validation macro-F1. Test results did not choose these identities."
            ),
            image_named("figure04", 245),
            caption(
                "Figure 4. Recorded classical classifier comparison. Each plotted value comes from the experiment output; representation and dataset are identified in the figure."
            ),
            p(
                "Table 4 and Figure 4 report fixed-model results: "
                + "; ".join(fmt(r) for r in selected.itertuples())
                + ". These results describe agreement with collection labels under the stated cleaning and split decisions. They cannot establish article veracity, production readiness, or parity with a transformer."
            ),
            p(
                "The article datasets contain longer and more source-specific text than LIAR. A simple lexical classifier can exploit regularities over many tokens, while a short political statement may require event context, numerical evidence or external knowledge. Consequently, a lower LIAR score does not by itself identify an implementation defect, nor does a higher article score demonstrate deeper semantic reasoning."
            ),
            sub("7.2 What the benchmark establishes"),
            p(
                "The benchmark records accuracy, positive precision/recall/F1, macro and weighted F1, confusion matrices, ROC-AUC, average precision, fit duration, latency and artifact size for every completed candidate. The complete table remains machine-readable rather than crowding every field into the article. Precision and recall must be interpreted jointly: a model that aggressively assigns the fake-pattern class may improve recall while increasing false accusations."
            ),
            p(
                f'All final tests describe a frozen search; test scores never reselect the model. The conditional ISOT 95% exact binomial accuracy interval is {pc(intervals.loc["ISOT","ci95_low"])} to {pc(intervals.loc["ISOT","ci95_high"])}; shared sources can violate the independent-trial assumption. The source-training-majority LIAR baseline achieves {pc(majority.loc["LIAR","accuracy"])} accuracy and {majority.loc["LIAR","macro_f1"]:.4f} macro-F1, below the selected model. Repeated-seed uncertainty remains unmeasured.'
            ),
        ]
    )
    # PAGE9
    rows = [["Source", "Target", "n", "Accuracy", "Macro-F1", "Accuracy drop"]]
    for r in cross.itertuples():
        rows.append(
            [
                r.source,
                r.target,
                r.n,
                pc(r.accuracy),
                f"{r.macro_f1:.3f}",
                f"{100*r.accuracy_drop:+.2f} pp",
            ]
        )
    pages.append(
        [
            h("7.3 Cross-dataset generalization"),
            image_named("figure06", 210),
            caption(
                "Figure 6. Transfer of frozen source-selected models to overlap-filtered target tests. Diagonal cells are in-domain references; statement/article transfer is exploratory."
            ),
            table(rows, [60, 60, 45, 80, 82, 160], 8),
            caption(
                "Table 5. Recorded transfer cells and pair-specific denominators. Drops compare each source in-domain accuracy with the corresponding target accuracy."
            ),
            p(
                "Figure 6 and Table 5 diagnose transfer without establishing independent provenance. The WELFake record explicitly describes a merged dataset containing Reuters and other existing collections [17]. Removing matching text reduces direct contamination, while common publisher language and collection choices can remain. A high surviving transfer score should therefore be reported as performance on an overlap-filtered related corpus."
            ),
            p(
                "LIAR transfer changes document length, labeling procedure and the object being classified. The restricted labels make a binary stress test possible, but the article/statement cells remain exploratory and non-equivalent to the article task. They are not pooled into a universal accuracy. Differences can arise from vocabulary, class prevalence, topical focus and the changed denominator after overlap removal."
            ),
            p(
                "The full transfer audit distinguishes exact and near-key removals. It cannot rule out paraphrase overlap, shared source ancestry or time-dependent correlations. Target labels are used for measurement after inference and do not choose vocabulary, parameters or decision thresholds. Negative transfer outcomes are retained without changing the trained model."
            ),
        ]
    )
    # PAGE10
    rows = [
        [
            "Dataset",
            "Fit seconds",
            "Batch ms/record",
            "Single median ms",
            "Artifact MiB",
        ]
    ]
    for r in selected.itertuples():
        rows.append(
            [
                r.dataset,
                f"{r.train_seconds:.3f}",
                f"{r.batch_ms_per_record:.4f}",
                f"{r.single_ms_median:.4f}",
                f"{r.artifact_bytes/1048576:.3f}",
            ]
        )
    pages.append(
        [
            h("7.4 Computational cost and error counts"),
            table(rows, [70, 90, 115, 115, 97]),
            caption(
                "Table 6. Same-machine costs of the source-validation winners, using the original candidate artifact files. Fit time includes feature learning; amortized batch latency and single-record median have different interpretations."
            ),
            image_named("figure07", 190),
            caption(
                "Figure 7. Recorded accuracy versus inference cost. Each point is an evaluated candidate under the same local measurement protocol."
            ),
            image_named("figure05", 180),
            caption(
                "Figure 5. Held-out confusion matrix for the designated selected model. Class 1 denotes fake-pattern labels and class 0 denotes real-pattern labels."
            ),
            p(
                "Table 6 and Figures 5 and 7 summarize measured cost and errors. Efficiency is conditional on the recorded text lengths and batch size. Character features may offer lexical resilience while creating larger sparse representations. Forests and linear methods have different fit and prediction profiles; artifact size helps quantify the deployment trade-off without treating accuracy as the only endpoint. GloVe mean pooling compresses every document to 25 dimensions but sacrifices detailed lexical evidence."
            ),
            p(
                "A false positive assigns a fake-pattern label to a dataset-real example; it should trigger review rather than content removal. A false negative misses a dataset-fake example. Neither error category proves or disproves factual truth, because the benchmark itself uses source-dependent and sometimes uncertain labels."
            ),
        ]
    )
    # PAGE11
    pages.append(
        [
            h("7.5 Global and local explanation case study"),
            image_named("figure08", 235),
            caption(
                "Figure 8. Highest-magnitude signed coefficients for the best validation-eligible linear model. Its identity and whether it is the overall winner are recorded in explanations.json. Positive contributions favor the fake-pattern decision score."
            ),
            image_named("figure09_local", 200),
            caption(
                "Figure 9. Actual selected ISOT Random Forest: complete-pipeline score changes after deleting a word from a recorded held-out article. These uncalibrated score changes are nonadditive."
            ),
            p(
                "Figure 8 explains the best validation-eligible linear comparator, not the selected ISOT Random Forest. Coefficients describe vocabulary associations conditional on IDF and regularization. The selected forest has separate unsigned impurity-based feature importance in the supporting figures; those importances can favor frequent or correlated features and do not establish causal relevance."
            ),
            p(
                "Figure 9 explains the selected forest by deleting words and rerunning its complete pipeline. Removing all Reuters occurrences from genuine real-labeled article ISOT:True:10496 changes its fake-class score from 0.000 to 0.775 and flips its label. This publisher-marker sensitivity is a diagnostic, not a new unmodified held-out error or causal evidence. Deletion deltas are nonadditive."
            ),
            p(
                "For the linear comparator, exact feature contributions substitute for LIME. Their full sum plus the intercept reconstructs the decision margin; the displayed subset need not. Correct and FP/FN cases are recorded where observed. Margins and forest scores are uncalibrated."
            ),
        ]
    )
    # PAGE12
    pages.append(
        [
            h("7.6 Representation, ablation and sensitivity analysis"),
            image_named("figure10", 260),
            caption(
                "Figure 10. Recorded feature ablation results. Word-only, word-plus-character, hybrid and style-only variants isolate contributions under the same source split."
            ),
            p(
                "Figure 10 asks whether style adds useful validation evidence beyond word and character features. A style-only model is a diagnostic of dataset separability rather than a fact-verification baseline. Word count or capitalization may distinguish collection procedures, article genre or publisher formatting. Even an observed hybrid improvement would not show that stylistic cues identify false claims."
            ),
            sub("Preprocessing effects"),
            p(
                "The frozen experiments compare default lowercasing against case-sensitive features, standard word n-grams against unigrams, stopword filtering with preserved negations, WordNet noun lemmatization, and title inclusion against body-only input. These contrasts change one intended preprocessing option at a time for the logistic word baseline. Lemmatization lowercases tokens, so its effect combines morphological normalization with that implementation choice and is not a language-independent conclusion."
            ),
            p(
                "A constrained vectorizer experiment changes vocabulary size, minimum/maximum document frequency and sublinear TF together. It is a resource configuration comparison; it cannot isolate the individual causal effect of each setting. The complete configuration record makes this distinction explicit. The default title-plus-body input can duplicate an opening headline, while body-only input can reduce that shortcut at the cost of useful context."
            ),
            sub("Regularization and bias-variance interpretation"),
            p(
                "C sensitivity compares stronger and weaker penalties under identical source partitions. The study records observed validation performance rather than assuming monotonically better accuracy with greater complexity. Larger feature spaces and flexible forests can fit collection-specific patterns; stronger regularization and bounded tree depth can reduce variance but may underfit. A single train/validation split is insufficient to estimate the full bias-variance decomposition."
            ),
            p(
                "Macro-F1 gives equal weight to both classes, while weighted-F1 can be dominated by prevalence. Balanced article sampling simplifies comparison but changes the deployment prior. Class weighting is therefore an explicit candidate rather than an automatic improvement. Model choice follows validation evidence, while transfer remains a separate held-out robustness measurement."
            ),
        ]
    )
    # PAGE13
    pages.append(
        [
            h("8. Limitations"),
            p(
                "<b>Dataset construction and labels.</b> ISOT labels partly reflect source identity. WELFake merges earlier collections and has a documented description/label ambiguity that requires the recorded corroboration audit. LIAR uses fact-check ratings for short statements, with ambiguous categories deliberately excluded. None supplies a universal operational definition of fake news."
            ),
            p(
                "<b>Contamination and generalization.</b> Exact/title/prefix filtering is transparent but incomplete. Common publishers, syndicated text and edited copies may remain. The sampling scheme is not a publisher-held-out or temporal study. Cross-dataset degradation cannot be attributed to one mechanism without controlled follow-up experiments."
            ),
            p(
                "<b>Scale and uncertainty.</b> Article experiments use a reduced quick-mode sample and one seed. Full-data runs, repeated splits, bootstrap intervals and paired statistical tests are not reported as completed. Timings are local observations, and resident memory is a process snapshot. No trained transformer baseline supports a numerical claim of speed-up or competitive parity."
            ),
            p(
                "<b>Language and evidence.</b> English word/character features and Twitter-pretrained mean GloVe do not establish multilingual robustness. Mean pooling ignores order and the models do not retrieve evidence. Truth can depend on time, geography, event details and source corroboration that are absent from the model input."
            ),
            p(
                "<b>Explanation scope.</b> Exact transformed-feature contributions faithfully describe the fitted linear function. They do not establish causal reasoning, factual justification or stable behavior under adversarial edits. Uncalibrated margins must not be read as reliable likelihoods. Human review and independent evidence remain necessary."
            ),
            h("9. Conclusion and future work"),
            p(
                f"The implemented Phase 2 project retains the original three objectives and supplies a working classical NLP pipeline with genuine-data evaluation, transfer audits and inspectable linear decisions. Source-validation selection yields ISOT test accuracy {pc(a.accuracy)}, WELFake {pc(w.accuracy)}, and restricted LIAR {pc(l.accuracy)}. A Reuters-deletion diagnostic flips a selected ISOT prediction despite its perfect in-domain test, highlighting source shortcuts. These are measured quick-mode outcomes rather than promised full-corpus results. The selected identities and all associated costs are recoverable from experiment files."
            ),
            p(
                f"RQ1 is partially answered within the classical candidate set: the study measures the trade-off between quality, fit cost, inference cost and model size. It cannot establish equivalence to transformer architectures. RQ2 measures an ISOT-to-WELFake accuracy drop of {100*transfer.accuracy_drop:.2f} percentage points while documenting overlapping article origins and non-equivalent statement labels. RQ3 demonstrates exact local and global explanations for suitable linear models, with explicit limits on their interpretation."
            ),
            p(
                "Future work should repeat the protocol over multiple seeds and full cleaned collections, hold out publishers and time periods, evaluate calibration, audit semantic near-duplicates, and add a matched transformer baseline under the same hardware budget. Evidence retrieval, multilingual evaluation and social-context modeling are extensions of the project rather than completed contributions. The operational output remains a review aid that predicts dataset-label patterns, not a verified factual verdict."
            ),
        ]
    )
    # PAGE14
    refs = []
    for x in lit:
        citation = x["verified_citation"]
        refs.append(small(f'[{x["id"]}] ' + E(citation)))
    refs.extend(
        [
            small(
                '[16] W. Y. Wang, "Liar, Liar Pants on Fire: A New Benchmark Dataset for Fake News Detection," Proc. ACL, vol. 2, pp. 422-426, 2017, doi: 10.18653/v1/P17-2067. https://aclanthology.org/P17-2067/'
            ),
            small(
                '[17] P. K. Verma, P. Agrawal and R. Prodan, "WELFake dataset for fake news detection in text data," Zenodo, version 0.1, 2021, doi: 10.5281/zenodo.4561253. https://zenodo.org/records/4561253'
            ),
            small(
                '[18] J. Pennington, R. Socher and C. D. Manning, "GloVe: Global Vectors for Word Representation," Proc. EMNLP, pp. 1532-1543, 2014, doi: 10.3115/v1/D14-1162. Pretrained vector source: https://nlp.stanford.edu/projects/glove/; compact repack: https://zenodo.org/records/3237458.'
            ),
            small(
                '[19] ISOT Research Lab, "Fake News Detection Datasets," University of Victoria. https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/ (accessed 18 November 2026).'
            ),
        ]
    )
    pages.append(
        [h("References")]
        + refs
        + [
            sub("Evidence and supplementary material"),
            small(
                "The code archive contains the complete literature matrix and correction log, preprocessing and label audits, machine-readable results and predictions, fitted models, source configuration, tests, source for this article and slide deck, and a reproducibility manifest. Some original full texts remain inaccessible; access status is recorded rather than implied. The Phase 1 Turnitin placeholder is not reused as a plagiarism report. Data acquisition hashes identify the exact downloaded inputs; raw news datasets and the pretrained vector archive are not redistributed."
            ),
        ]
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    build(pages, OUT)
    # Audit-friendly article source text and exact report metrics.
    text = []
    for i, page in enumerate(pages):
        text.append(f"PAGE {i+1}")
        for obj in page:
            if hasattr(obj, "getPlainText"):
                text.append(obj.getPlainText())
    (BASE / "paper/article_source.txt").write_text("\n\n".join(text))
    (BASE / "paper/article_metrics.json").write_text(
        json.dumps(
            {
                "selected": selected.to_dict("records"),
                "cross": cross.to_dict("records"),
            },
            indent=2,
        )
    )
    from pypdf import PdfReader

    n = len(PdfReader(OUT).pages)
    print("ARTICLE", OUT, "PAGES", n)
    if n != 14:
        raise SystemExit(
            f"Expected 14 pages; got {n}. Inspect and repair overflow before delivery."
        )


if __name__ == "__main__":
    make()
