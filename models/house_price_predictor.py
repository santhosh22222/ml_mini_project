"""
House Price Prediction using the California Housing dataset.

Compares three regressors:
  - Linear Regression (baseline)
  - Random Forest Regressor
  - Gradient Boosting Regressor

Features are standardised with StandardScaler before training.
Target: median house value (in $100,000s).
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _evaluate(name: str, y_true, y_pred):
    print(f"\n  [{name}]")
    print(f"    MAE  : {mean_absolute_error(y_true, y_pred):.4f}")
    print(f"    RMSE : {np.sqrt(mean_squared_error(y_true, y_pred)):.4f}")
    print(f"    R²   : {r2_score(y_true, y_pred):.4f}")


def train_house_price_predictor():
    data = fetch_california_housing()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    print("=== House Price Predictor (California Housing) ===")
    print(f"  Dataset : {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Features: {', '.join(data.feature_names)}")
    print(f"  Target  : Median house value (×$100k)\n")

    trained = {}
    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)
        _evaluate(name, y_test, preds)
        trained[name] = (model, scaler)

    return trained


def predict_price(model, scaler, features: list) -> float:
    """
    Predict house price for a single sample.

    features order: MedInc, HouseAge, AveRooms, AveBedrms,
                    Population, AveOccup, Latitude, Longitude
    Returns price in $100,000s.
    """
    x = np.array(features).reshape(1, -1)
    x_sc = scaler.transform(x)
    price = model.predict(x_sc)[0]
    print(f"  Estimated price: ${price * 100_000:,.0f}")
    return price


if __name__ == "__main__":
    trained_models = train_house_price_predictor()

    # Example prediction using the best model (Gradient Boosting)
    model, scaler = trained_models["Gradient Boosting"]
    print("\n--- Sample Prediction (Gradient Boosting) ---")
    # MedInc=8.3, HouseAge=41, AveRooms=6.98, AveBedrms=1.02,
    # Population=322, AveOccup=2.55, Lat=37.88, Lon=-122.23
    predict_price(model, scaler, [8.3252, 41.0, 6.9841, 1.0238, 322.0, 2.5556, 37.88, -122.23])
