"""Synthetic examples here test mechanics only; never empirical research evidence."""

import numpy as np, pandas as pd, pytest, joblib
from src.preprocess import canonical, prepare_frame, LIAR_MAP
from src.features import StyleFeatures, NEGATIONS, ENGLISH_STOP_WORDS
from src.models import build_model
from src.explain import linear_explain
from src.cross_dataset import audit_overlap


def fixture_frame():
    return pd.DataFrame(
        {
            "title": [
                "Council budget vote update",
                "Fabricated conspiracy fictional test",
            ]
            * 6,
            "body": [
                (
                    f"City council approves public budget roads schools project number {i}"
                    if i % 2 == 0
                    else f"Invented fictional aliens secret conspiracy shocking fabricated rumor number {i}"
                )
                for i in range(12)
            ],
            "label": [0, 1] * 6,
            "source_id": range(12),
        }
    )


def test_normalization():
    assert canonical(" A, B!  NOT\ntrue") == "a b not true"


def test_labels():
    assert LIAR_MAP == {"pants-fire": 1, "false": 1, "true": 0, "mostly-true": 0}
    assert "half-true" not in LIAR_MAP


def test_invalid_duplicate_conflict():
    d = pd.DataFrame(
        {
            "title": [""] * 5,
            "body": [
                "one two three four five",
                "one two three four five",
                "same claim words for test",
                "same claim words for test",
                None,
            ],
            "label": [0, 0, 0, 1, 1],
            "source_id": range(5),
        }
    )
    c, r = prepare_frame(d, "test")
    assert len(c) == 1
    assert r["conflicting_exact_groups"] == 1
    assert r["missing_body"] == 1


def test_negations():
    assert not (NEGATIONS & (ENGLISH_STOP_WORDS - NEGATIONS))


def test_style_zero():
    assert np.isfinite(StyleFeatures().transform(["", "abc!!!"])).all()


def test_embedding_nb_forbidden():
    with pytest.raises(ValueError):
        build_model(model="NB", rep="glove")


def test_serialization_exact_explanation(tmp_path):
    d = fixture_frame()
    m = build_model(model="LR", rep="hybrid", min_df=1, max_features=100)
    m.fit(d, d.label)
    path = tmp_path / "m.joblib"
    joblib.dump(m, path)
    r = joblib.load(path)
    assert np.array_equal(m.predict(d), r.predict(d))
    _, _, c, b, s = linear_explain(r, d.iloc[:1])
    assert abs(c.sum() + b - s) < 1e-6


def test_unseen_vocabulary_not_fitted():
    d = fixture_frame()
    m = build_model(model="LR", rep="word", min_df=1)
    m.fit(d, d.label)
    v = m.named_steps["representation"].named_steps["features"]
    assert "unseenxyz" not in v.vocabulary_
    m.predict(
        pd.DataFrame(
            {
                "title": [""],
                "body": ["unseenxyz unseenxyz unseenxyz unseenxyz unseenxyz"],
            }
        )
    )
    assert "unseenxyz" not in v.vocabulary_


def test_overlap_removal():
    d = fixture_frame()
    kept, a = audit_overlap(d.iloc[:2], d.iloc[:2])
    assert len(kept) == 0
    assert a["removed_exact"] == 2


def test_real_saved_splits_if_present():
    from src.common import ROOT

    path = ROOT / "data/processed/records.pkl"
    if not path.exists():
        pytest.skip("Real datasets not prepared")
    d = pd.read_pickle(path)
    for name, g in d.groupby("dataset"):
        assert g.groupby("exact").split.nunique().max() == 1
        assert g.groupby("group").split.nunique().max() == 1
        assert set(g.split) == {"train", "val", "test"}


def test_repeat_fit_reproducible():
    d = fixture_frame()
    a = build_model(model="SVM", rep="word", min_df=1)
    b = build_model(model="SVM", rep="word", min_df=1)
    a.fit(d, d.label)
    b.fit(d, d.label)
    assert np.array_equal(a.predict(d), b.predict(d))
    assert np.allclose(
        a.named_steps["classifier"].coef_, b.named_steps["classifier"].coef_
    )
