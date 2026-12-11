"""M0 baselines: `M0` TF-IDF word 1-2 + char 3-5-grams -> logistic regression; `M0Style` stylometric features ->
gradient boosting; `M0TfidfStyle` both -> logistic regression."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .style import style_matrix


def tfidf(max_features):
    return [("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=max_features,
                                     sublinear_tf=True))]


def style():
    return make_pipeline(FunctionTransformer(style_matrix), StandardScaler())


def logreg(C, seed):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)


class M0:
    name = "m0_tfidf_logreg"

    def __init__(self, max_features=200_000, C=4.0, seed=0):
        self.model = make_pipeline(FeatureUnion(tfidf(max_features)), logreg(C, seed))

    def fit(self, train):
        self.model.fit(train["text"], train["y"])
        return self

    def score(self, texts):
        return self.model.predict_proba(list(texts))[:, 1]


class M0Style(M0):
    name = "m0_style_hgb"

    def __init__(self, seed=0):
        self.model = make_pipeline(style(), HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.05, class_weight="balanced", early_stopping=False, random_state=seed))


class M0TfidfStyle(M0):
    name = "m0_tfidf_style_logreg"

    def __init__(self, max_features=200_000, C=4.0, seed=0):
        self.model = make_pipeline(FeatureUnion(tfidf(max_features) + [("style", style())]), logreg(C, seed))
