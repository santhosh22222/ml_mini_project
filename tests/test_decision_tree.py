import pytest
from sklearn.datasets import load_iris

from models.decision_tree import train_decision_tree


@pytest.fixture(scope="module")
def model():
    return train_decision_tree()


def test_model_returns_object(model):
    assert model is not None


def test_model_predicts_valid_classes(model):
    iris = load_iris()
    preds = model.predict(iris.data[:5])
    assert all(p in {0, 1, 2} for p in preds)


def test_model_has_feature_importances(model):
    assert hasattr(model, "feature_importances_")
    assert len(model.feature_importances_) == 4


def test_feature_importances_sum_to_one(model):
    total = sum(model.feature_importances_)
    assert abs(total - 1.0) < 1e-6
