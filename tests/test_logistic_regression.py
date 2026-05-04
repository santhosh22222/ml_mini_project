import pytest
from sklearn.datasets import load_iris

from models.logistic_regression import train_logistic_regression


@pytest.fixture(scope="module")
def model():
    return train_logistic_regression()


def test_model_returns_object(model):
    assert model is not None


def test_model_predicts_valid_classes(model):
    iris = load_iris()
    preds = model.predict(iris.data[:5])
    assert all(p in {0, 1, 2} for p in preds)


def test_model_has_classes(model):
    assert hasattr(model, "classes_")
    assert len(model.classes_) == 3


def test_predict_proba_sums_to_one(model):
    iris = load_iris()
    proba = model.predict_proba(iris.data[:10])
    for row in proba:
        assert abs(sum(row) - 1.0) < 1e-6
