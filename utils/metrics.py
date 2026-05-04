"""
Shared metric-printing utilities used across model modules.
"""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def print_regression_report(y_true, y_pred, model_name: str = "Model"):
    print(f"=== {model_name} — Regression Metrics ===")
    print(f"  MSE : {mean_squared_error(y_true, y_pred):.4f}")
    print(f"  MAE : {mean_absolute_error(y_true, y_pred):.4f}")
    print(f"  R²  : {r2_score(y_true, y_pred):.4f}")


def print_classification_report(y_true, y_pred, model_name: str = "Model", target_names=None):
    print(f"=== {model_name} — Classification Metrics ===")
    print(f"  Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("\n  Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=target_names))
