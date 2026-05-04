"""
Linear Regression on the Iris dataset.
Predicts Sepal Length (feature 0) from Sepal Width, Petal Length, Petal Width.
"""

from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def train_linear_regression():
    iris = load_iris()
    X = iris.data[:, 1:]  # features: sepal width, petal length, petal width
    y = iris.data[:, 0]   # target: sepal length

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("=== Linear Regression ===")
    print(f"  MSE  : {mean_squared_error(y_test, predictions):.4f}")
    print(f"  MAE  : {mean_absolute_error(y_test, predictions):.4f}")
    print(f"  R²   : {r2_score(y_test, predictions):.4f}")

    return model


if __name__ == "__main__":
    train_linear_regression()
