"""
K-Nearest Neighbours classifier on the Iris dataset.
Multi-class classification: Setosa, Versicolour, Virginica.
"""

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def train_knn(n_neighbors: int = 3):
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"=== KNN (k={n_neighbors}) ===")
    print(f"  Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\n  Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return model


if __name__ == "__main__":
    train_knn()
