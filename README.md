# ML Mini Project

A hands-on machine learning project covering supervised learning, house price prediction, and content-based movie recommendation — built with scikit-learn.

## Project Structure

```
ml_mini_project/
├── models/
│   ├── linear_regression.py     # Regression on Iris dataset
│   ├── logistic_regression.py   # Multi-class classification on Iris
│   ├── decision_tree.py         # Decision Tree on Iris
│   ├── knn.py                   # K-Nearest Neighbours on Iris
│   ├── svm.py                   # Support Vector Machine on Iris
│   ├── house_price_predictor.py # House price prediction (California Housing)
│   └── movie_recommender.py     # Content-based movie recommendations
├── tests/
│   ├── test_linear_regression.py
│   ├── test_logistic_regression.py
│   ├── test_decision_tree.py
│   ├── test_knn.py
│   ├── test_svm.py
│   ├── test_house_price_predictor.py
│   └── test_movie_recommender.py
├── utils/
│   └── metrics.py               # Shared metric-printing helpers
├── requirements.txt
└── README.md
```

## Models Implemented

| Model | Type | Dataset | Key Metric |
|---|---|---|---|
| Linear Regression | Regression | Iris | MSE, MAE, R² |
| Logistic Regression | Classification | Iris | Accuracy |
| Decision Tree | Classification | Iris | Accuracy, Confusion Matrix |
| KNN | Classification | Iris | Accuracy, Confusion Matrix |
| SVM | Classification | Iris | Accuracy |
| House Price Predictor | Regression | California Housing | RMSE, MAE, R² |
| Movie Recommender | Recommendation | Embedded movie list | Cosine Similarity |

## Setup

**1. Clone the repository**

```bash
git clone https://github.com/santhosh22222/ml_mini_project.git
cd ml_mini_project
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

## Running the Models

Each model file can be run directly as a standalone script:

```bash
# Supervised learning models (Iris dataset)
python -m models.linear_regression
python -m models.logistic_regression
python -m models.decision_tree
python -m models.knn
python -m models.svm

# House price prediction (California Housing)
python -m models.house_price_predictor

# Movie recommendation
python -m models.movie_recommender
```

## Running Tests

```bash
pytest tests/ -v
```

Run a specific test file:

```bash
pytest tests/test_house_price_predictor.py -v
pytest tests/test_movie_recommender.py -v
```

## Model Details

### Supervised Learning (Iris Dataset)

Five classical ML models trained on the [Iris dataset](https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html) (150 samples, 4 features, 3 classes).

- **Linear Regression** — predicts sepal length from the other three features.
- **Logistic Regression** — multi-class flower-species classifier.
- **Decision Tree** — tree-based classifier with feature importance reporting.
- **KNN** — distance-based classifier, configurable `k` (default `k=3`).
- **SVM** — margin-based classifier with a linear kernel.

### House Price Predictor

Regression on the [California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) (20,640 samples, 8 features).

Three models are trained and compared side-by-side:

| Model | Typical R² |
|---|---|
| Linear Regression | ~0.60 |
| Random Forest | ~0.80 |
| Gradient Boosting | ~0.85 |

Features: Median Income, House Age, Avg Rooms, Avg Bedrooms, Population, Avg Occupancy, Latitude, Longitude.

```python
from models.house_price_predictor import train_house_price_predictor, predict_price

trained = train_house_price_predictor()
model, scaler = trained["Gradient Boosting"]

# Predict for a single house
predict_price(model, scaler, [8.32, 41.0, 6.98, 1.02, 322.0, 2.56, 37.88, -122.23])
# Estimated price: $452,600
```

### Movie Recommender

Content-based recommendation using **genre cosine similarity**.

- Encodes each movie's genres with `MultiLabelBinarizer`
- Ranks candidates by cosine similarity to the query movie
- Returns the top-N most similar titles

```python
from models.movie_recommender import MovieRecommender

rec = MovieRecommender()
rec.print_recommendations("The Matrix")    # Action / Sci-Fi / Thriller
rec.print_recommendations("Toy Story")     # Animation / Adventure / Comedy
```

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| scikit-learn | ML algorithms, pipelines, metrics |
| NumPy | Numerical operations |
| pytest | Unit testing |

## License

MIT
