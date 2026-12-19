# Phase 1 continuity ledger

Source: ML REPORT.pdf, 23 PDF pages, dated September 2026. All extracted page text inspected. Identity: Tejaswi Raghavendra Banda, 2024A7PS0173U, BITS Pilani, Dubai Campus. Original title: Fake News Detection Using Natural Language Processing.

## Original commitments

The abstract (PDF p. 3) and problem statements (pp. 17-18) commit to: (RQ1) a computationally feasible lightweight hybrid/classical NLP architecture, evaluated against the predictive-quality motivation of transformer literature; (RQ2) measuring loss of accuracy across independent datasets and examining representation/preprocessing sensitivity; (RQ3) basic global importance or local surrogate explanations that make decisions inspectable.

The three objectives (p. 18) are: build Logistic Regression, SVM, and Random Forest baselines and compare TF-IDF against word embeddings; quantify transfer among ISOT, WELFake, and LIAR; integrate feature ranking or LIME. Methodology (pp. 18-19) additionally includes Naive Bayes, Python, scikit-learn, NumPy/Pandas and Matplotlib, pretrained Word2Vec or GloVe, cleaning/tokenization/normalization/stopword filtering, train baseline then transfer then explanation. Public prelabelled data avoid manual annotation. Standard hardware and a short mini-project timeline constrain compute.

The five gaps (pp. 16-17) are dataset generalization, transformer cost, explainability, multilingual/low-resource coverage, and relational/social information. The final three objectives select the first three for implementation. Multilingual modeling and social/evidence inputs are motivating gaps and future extensions, not an obligation to implement a multilingual or graph system.

The stated original contributions (pp. 19-20) are a focused reproducible classical transfer benchmark, integrated classical explanations, and an explicit accuracy-versus-feasibility framing. These are project contributions. They do not establish field-wide novelty.

## Measurable Phase 2 interpretation

1. Validation macro-F1 selects among classical classifiers and word/character sparse representations, with train time, warmed inference time and artifact bytes measured on the same machine. An embedding comparison remains a named commitment; if weights cannot be downloaded it must be marked unexecuted. Without a matched transformer run, RQ1 cannot conclude transformer parity or a measured transformer speedup.
2. For each legitimate source-target pair, report source held-out accuracy/macro-F1 and target accuracy/macro-F1 without target-label tuning. Compute differences in percentage points. Audit exact and approximate overlap. ISOT/WELFake reuse common source collections and must not be assumed independent. LIAR's short fact-checked statements require a defensible mapping and separate interpretation.
3. Rank linear coefficients globally and show per-example feature contributions or another specified local method for correct predictions and observed errors. Describe score associations, never evidence of truth or causality.

## Scope changes that must remain explicit

The user's Phase 2 request expands the original plan with character n-grams, an optional word/character/style hybrid, preprocessing ablations, constrained search, comprehensive runtime records, automated tests, and publication artifacts. These are additions supporting the original questions, not replacements.

Use conservative LIAR mapping with ambiguous categories explicitly excluded if desired. Retain original names/source labels in provenance. The mapping does not make claims and article collections equivalent. Missing ISOT, WELFake or embedding runs must remain visibly incomplete rather than silently replaced by other datasets. Genuine reduced-scope runs are quick-start evidence only.

## Formatting and integrity

No assessment formatting rules, course code, or actual Phase 2 page limit are recoverable from Phase 1 beyond its title/contents styling. The user's 10-15 page requirement therefore controls. Phase 1 ends with 'Paste the Turnitin report.' This is a placeholder and provides no plagiarism evidence. Never reproduce it as an authentic check.

Phase 1 internally says 2021-2025 while the comparison table ends in 2024; it also mentions an unnamed '2025 comparative study' in methodology without a matching reference. This unidentified study cannot support a scientific claim. See literature_audit.md for corrections to individual studies.
