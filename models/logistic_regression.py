"""
Logistic Regression classifier on the Iris dataset.
Multi-class classification: Setosa, Versicolour, Virginica.
"""

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def train_logistic_regression():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("=== Logistic Regression ===")
    print(f"  Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, predictions, target_names=iris.target_names))

    return model


if __name__ == "__main__":
    train_logistic_regression()
