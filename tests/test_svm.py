import pytest
from sklearn.datasets import load_iris

from models.svm import train_svm


@pytest.fixture(scope="module")
def model():
    return train_svm(kernel="linear")


def test_model_returns_object(model):
    assert model is not None


def test_model_predicts_valid_classes(model):
    iris = load_iris()
    preds = model.predict(iris.data[:5])
    assert all(p in {0, 1, 2} for p in preds)


def test_kernel_is_linear(model):
    assert model.kernel == "linear"


def test_support_vectors_exist(model):
    assert hasattr(model, "support_vectors_")
    assert model.support_vectors_.shape[1] == 4  # 4 Iris features
