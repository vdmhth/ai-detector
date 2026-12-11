import pandas as pd
import pytest

from src.models.tfidf import M0Style, M0TfidfStyle
from src.models.style import FEATURES, style_features, style_matrix


def test_style_features_counts_rates():
    f = style_features("I don't know, however i think so. we like it!")
    assert set(f) == set(FEATURES)
    assert f["contraction_ratio"] == pytest.approx(1 / 10)
    assert f["lower_i_ratio"] == pytest.approx(1 / 10)
    assert f["marker_100w"] == pytest.approx(10.0)
    assert f["commas_100w"] == pytest.approx(10.0)
    assert f["lower_start_ratio"] == pytest.approx(1 / 2)
    assert f["sent_len_mean"] == pytest.approx(5.0)


def test_style_matrix_shape_and_empty_text():
    assert style_matrix(["", "One two."]).shape == (2, len(FEATURES))


@pytest.mark.parametrize("model", [M0Style, M0TfidfStyle])
def test_style_models_fit_and_score(model):
    texts = ["Moreover, it is important to note this; overall, it is clear."] * 20 + ["i dont know , its fun lol"] * 20
    train = pd.DataFrame({"text": texts, "y": [1] * 20 + [0] * 20})
    scores = model().fit(train).score(texts[:1] + texts[-1:])
    assert scores[0] > scores[1]
