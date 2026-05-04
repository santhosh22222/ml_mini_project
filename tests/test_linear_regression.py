import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from models.linear_regression import train_linear_regression


@pytest.fixture(scope="module")
def model():
    return train_linear_regression()


def test_model_returns_object(model):
    assert model is not None


def test_model_predicts_correct_shape(model):
    iris = load_iris()
    X = iris.data[:, 1:]
    _, X_test, _, _ = train_test_split(X, iris.data[:, 0], test_size=0.2, random_state=42)
    preds = model.predict(X_test)
    assert preds.shape == (len(X_test),)


def test_model_has_coef(model):
    assert hasattr(model, "coef_")
    assert len(model.coef_) == 3  # 3 input features


def test_predictions_are_numeric(model):
    iris = load_iris()
    X = iris.data[:, 1:]
    preds = model.predict(X[:5])
    assert all(isinstance(p, float) for p in preds)
