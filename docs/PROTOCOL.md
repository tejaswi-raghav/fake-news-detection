# Prespecified research protocol

Prepared before the recorded training run, 18 November 2026 (Asia/Dubai).

## Continuity and scope
The Phase 1 report is the foundation. This study retains its classical baselines,
TF-IDF/embedding comparison, ISOT/WELFake/LIAR targets, cross-dataset evaluation,
and basic explainability. Additional word/character/style fusion and ablations
are experimental extensions. Multilingual NLP, social graphs, retrieval-based
verification and transformer training remain future work. Measured classical
model costs cannot establish a numerical speed-up against an unmeasured transformer.

## Questions and endpoints
1. Compare classical learners on held-out accuracy and macro-F1, train duration,
   complete-pipeline inference latency and serialized model size. Primary model
   selection endpoint: validation macro-F1. No claim of transformer parity is
   possible without an experimentally matched transformer baseline.
2. Evaluate each source-selected model on disjoint target records without
   retraining. Report source in-domain accuracy minus target accuracy, and the
   analogous macro-F1 difference. Report residual dataset construction and label
   incompatibility. LIAR transfer is an exploratory stress test, not an equivalent
   long-article task.
3. Inspect signed feature coefficients and exact local additive contributions in
   the transformed feature space for linear models. Include errors when present.
   Contributions explain the fitted decision function, not factual truth or causes.

## Safeguards
Freeze seed and resource limits in configuration. Clean and deduplicate before
stratified article splitting. Retain LIAR official partitions after exclusions
and duplicate control. Fit vocabulary, IDF, scaling and estimator on training
only. Hyperparameter selection uses only source validation labels. Test metrics
are descriptive once configurations are fixed, never a model-selection endpoint.
Audit target test records against all source development records and remove
matching exact/title/prefix keys; retain auditable counts and record IDs. This
conservative audit cannot detect every paraphrase or shared publisher artifact.

## Results provenance
All main-text values must derive from recorded machine-readable outputs.
Reduced-scope experiments must carry the quick-mode label and must not be
represented as a full-corpus run. Record failed acquisition attempts and
unexecuted comparisons. Unit-test synthetic examples never count as research data.
