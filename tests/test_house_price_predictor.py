import numpy as np
import pytest

from models.house_price_predictor import predict_price, train_house_price_predictor


@pytest.fixture(scope="module")
def trained():
    return train_house_price_predictor()


def test_returns_all_three_models(trained):
    assert set(trained.keys()) == {"Linear Regression", "Random Forest", "Gradient Boosting"}


def test_each_model_and_scaler_present(trained):
    for name, (model, scaler) in trained.items():
        assert model is not None
        assert scaler is not None


def test_gradient_boosting_r2_above_threshold(trained):
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    data = fetch_california_housing()
    _, X_test, _, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

    model, scaler = trained["Gradient Boosting"]
    X_test_sc = scaler.transform(X_test)
    preds = model.predict(X_test_sc)

    from sklearn.metrics import r2_score
    assert r2_score(y_test, preds) > 0.75


def test_linear_regression_r2_above_threshold(trained):
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    data = fetch_california_housing()
    _, X_test, _, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

    model, scaler = trained["Linear Regression"]
    X_test_sc = scaler.transform(X_test)
    preds = model.predict(X_test_sc)

    from sklearn.metrics import r2_score
    assert r2_score(y_test, preds) > 0.55


def test_predict_price_returns_positive(trained):
    model, scaler = trained["Gradient Boosting"]
    price = predict_price(model, scaler, [8.3252, 41.0, 6.9841, 1.0238, 322.0, 2.5556, 37.88, -122.23])
    assert price > 0


def test_predict_price_shape(trained):
    model, scaler = trained["Random Forest"]
    price = predict_price(model, scaler, [3.0, 25.0, 5.5, 1.1, 800.0, 3.0, 34.0, -118.0])
    assert isinstance(price, float)


def test_higher_income_predicts_higher_price(trained):
    model, scaler = trained["Gradient Boosting"]
    base = [3.0, 25.0, 5.5, 1.1, 800.0, 3.0, 34.0, -118.0]
    high_income = base.copy()
    high_income[0] = 10.0  # higher median income

    price_base = predict_price(model, scaler, base)
    price_high = predict_price(model, scaler, high_income)
    assert price_high > price_base
