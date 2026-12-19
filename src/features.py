import re, string, gzip
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import MaxAbsScaler
from nltk.stem import WordNetLemmatizer
import nltk

nltk.data.path.insert(
    0,
    str(
        __import__("pathlib").Path(__file__).resolve().parents[1] / "data/raw/nltk_data"
    ),
)
from .common import ROOT, CONFIG

NEGATIONS = {"no", "nor", "not", "never", "neither", "without"}


class TextSelector(BaseEstimator, TransformerMixin):
    def __init__(self, title=True, lemma=False):
        self.title = title
        self.lemma = lemma

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = (
            (X["title"].fillna("") + " " + X["body"].fillna(""))
            if self.title
            else X["body"].fillna("")
        )
        if self.lemma:
            l = WordNetLemmatizer()
            return [
                " ".join(l.lemmatize(t) for t in re.findall(r"\w+", s.lower()))
                for s in texts
            ]
        return list(texts)


class StyleFeatures(BaseEstimator, TransformerMixin):
    names = np.array(
        [
            "length_words",
            "mean_word_length",
            "lexical_diversity",
            "punctuation_ratio",
            "uppercase_ratio",
        ]
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            w = re.findall(r"\w+", text)
            n = max(len(w), 1)
            z = max(len(text), 1)
            rows.append(
                [
                    len(w),
                    sum(map(len, w)) / n,
                    len(set(t.lower() for t in w)) / n,
                    sum(c in string.punctuation for c in text) / z,
                    sum(c.isupper() for c in text) / z,
                ]
            )
        return np.asarray(rows)

    def get_feature_names_out(self, input_features=None):
        return self.names


class MeanGlove(BaseEstimator, TransformerMixin):
    def __init__(self, path=None):
        self.path = path

    def fit(self, X, y=None):
        path = self.path or str(ROOT / "data/raw/glove.twitter.27B.25d.txt.gz")
        vocab = set(t for s in X for t in re.findall(r"\w+", s.lower()))
        self.vectors_ = {}
        with gzip.open(path, "rt", encoding="utf8") as f:
            for line in f:
                tok, _, rest = line.rstrip().partition(" ")
                if tok in vocab:
                    vec = np.fromstring(rest, sep=" ", dtype=np.float32)
                    if vec.size == 25:
                        self.vectors_[tok] = vec
        return self

    def transform(self, X):
        rows = []
        for s in X:
            vectors = [
                self.vectors_[t]
                for t in re.findall(r"\w+", s.lower())
                if t in self.vectors_
            ]
            rows.append(np.mean(vectors, axis=0) if vectors else np.zeros(25))
        return np.asarray(rows)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"glove_dim_{i}" for i in range(25)])


def build_features(
    rep="word",
    lowercase=True,
    stop=False,
    lemma=False,
    title=True,
    unigram=False,
    max_features=None,
    min_df=2,
    max_df=1.0,
    sublinear_tf=True,
):
    selector = TextSelector(title=title, lemma=lemma)
    opts = dict(
        max_features=max_features or CONFIG["max_features_per_tfidf_branch"],
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        lowercase=lowercase,
        dtype=np.float32,
    )
    word = TfidfVectorizer(
        ngram_range=(1, 1) if unigram else tuple(CONFIG["word_ngram_range"]),
        stop_words=sorted(ENGLISH_STOP_WORDS - NEGATIONS) if stop else None,
        **opts,
    )
    char = TfidfVectorizer(
        analyzer="char", ngram_range=tuple(CONFIG["char_ngram_range"]), **opts
    )
    if rep == "word":
        features = word
    elif rep == "char":
        features = char
    elif rep == "word_char":
        features = FeatureUnion([("word", word), ("char", char)])
    elif rep == "hybrid":
        features = FeatureUnion(
            [
                ("word", word),
                ("char", char),
                (
                    "style",
                    Pipeline([("style", StyleFeatures()), ("scale", MaxAbsScaler())]),
                ),
            ]
        )
    elif rep == "style":
        features = Pipeline([("style", StyleFeatures()), ("scale", MaxAbsScaler())])
    elif rep == "glove":
        features = MeanGlove()
    else:
        raise ValueError(rep)
    return Pipeline([("text", selector), ("features", features)])
