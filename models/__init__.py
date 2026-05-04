from models.linear_regression import train_linear_regression
from models.logistic_regression import train_logistic_regression
from models.decision_tree import train_decision_tree
from models.knn import train_knn
from models.svm import train_svm
from models.house_price_predictor import train_house_price_predictor, predict_price
from models.movie_recommender import MovieRecommender

__all__ = [
    "train_linear_regression",
    "train_logistic_regression",
    "train_decision_tree",
    "train_knn",
    "train_svm",
    "train_house_price_predictor",
    "predict_price",
    "MovieRecommender",
]
