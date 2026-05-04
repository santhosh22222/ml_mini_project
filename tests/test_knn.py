import pytest
from sklearn.datasets import load_iris

from models.knn import train_knn


@pytest.fixture(scope="module")
def model():
    return train_knn(n_neighbors=3)


def test_model_returns_object(model):
    assert model is not None


def test_model_predicts_valid_classes(model):
    iris = load_iris()
    preds = model.predict(iris.data[:5])
    assert all(p in {0, 1, 2} for p in preds)


def test_model_k_value(model):
    assert model.n_neighbors == 3


def test_different_k_values():
    for k in [1, 5, 7]:
        m = train_knn(n_neighbors=k)
        assert m.n_neighbors == k
