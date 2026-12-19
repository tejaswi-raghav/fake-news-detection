from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from .features import build_features
from .common import SEED


def build_model(
    model="LR",
    rep="word",
    C=1.0,
    class_weight=None,
    n_estimators=80,
    max_depth=30,
    min_samples_leaf=2,
    max_iter=600,
    **opts
):
    if rep == "glove" and model == "NB":
        raise ValueError("MultinomialNB cannot consume signed embedding values")
    classifiers = {
        "NB": lambda: MultinomialNB(alpha=1.0),
        "LR": lambda: LogisticRegression(
            C=C, class_weight=class_weight, max_iter=max_iter, random_state=SEED
        ),
        "SVM": lambda: LinearSVC(
            C=C, class_weight=class_weight, max_iter=3000, random_state=SEED
        ),
        "RF": lambda: RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            n_jobs=2,
            random_state=SEED,
        ),
    }
    return Pipeline(
        [
            ("representation", build_features(rep, **opts)),
            ("classifier", classifiers[model]()),
        ]
    )
