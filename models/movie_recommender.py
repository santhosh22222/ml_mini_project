"""
Content-based movie recommendation system.
Recommends movies based on genre similarity using cosine similarity.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer

MOVIES = [
    {"title": "The Matrix",               "genres": ["Action", "Sci-Fi", "Thriller"]},
    {"title": "Inception",                "genres": ["Action", "Sci-Fi", "Thriller"]},
    {"title": "Interstellar",             "genres": ["Adventure", "Drama", "Sci-Fi"]},
    {"title": "The Dark Knight",          "genres": ["Action", "Crime", "Drama"]},
    {"title": "Avengers: Endgame",        "genres": ["Action", "Adventure", "Sci-Fi"]},
    {"title": "Forrest Gump",             "genres": ["Drama", "Romance"]},
    {"title": "The Shawshank Redemption", "genres": ["Crime", "Drama"]},
    {"title": "Pulp Fiction",             "genres": ["Crime", "Drama", "Thriller"]},
    {"title": "Toy Story",                "genres": ["Animation", "Adventure", "Comedy"]},
    {"title": "The Lion King",            "genres": ["Animation", "Adventure", "Drama"]},
    {"title": "Finding Nemo",             "genres": ["Animation", "Adventure", "Comedy"]},
    {"title": "Titanic",                  "genres": ["Drama", "Romance"]},
    {"title": "Gladiator",                "genres": ["Action", "Adventure", "Drama"]},
    {"title": "The Silence of the Lambs", "genres": ["Crime", "Drama", "Thriller"]},
    {"title": "Jurassic Park",            "genres": ["Adventure", "Sci-Fi", "Thriller"]},
    {"title": "Avatar",                   "genres": ["Action", "Adventure", "Sci-Fi"]},
    {"title": "The Godfather",            "genres": ["Crime", "Drama"]},
    {"title": "Spirited Away",            "genres": ["Animation", "Adventure", "Fantasy"]},
    {"title": "Get Out",                  "genres": ["Horror", "Mystery", "Thriller"]},
    {"title": "La La Land",               "genres": ["Drama", "Music", "Romance"]},
]


class MovieRecommender:
    """Content-based recommender using genre cosine similarity."""

    def __init__(self):
        self.movies = MOVIES
        self.titles = [m["title"] for m in self.movies]

        mlb = MultiLabelBinarizer()
        genre_matrix = mlb.fit_transform([m["genres"] for m in self.movies])
        self.similarity_matrix = cosine_similarity(genre_matrix)

    def recommend(self, title: str, top_n: int = 5) -> list:
        """Return top_n movie titles most similar to the given title."""
        if title not in self.titles:
            available = ", ".join(self.titles)
            raise ValueError(f"'{title}' not found.\nAvailable movies:\n  {available}")

        idx = self.titles.index(title)
        scores = sorted(
            enumerate(self.similarity_matrix[idx]),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            self.titles[i]
            for i, score in scores
            if i != idx and score > 0
        ][:top_n]

    def print_recommendations(self, title: str, top_n: int = 5):
        recs = self.recommend(title, top_n)
        print(f"\n  Movies similar to '{title}':")
        for i, rec in enumerate(recs, 1):
            print(f"    {i}. {rec}")


if __name__ == "__main__":
    recommender = MovieRecommender()
    print("=== Movie Recommender ===")
    recommender.print_recommendations("The Matrix")
    recommender.print_recommendations("Toy Story")
    recommender.print_recommendations("Forrest Gump")
    recommender.print_recommendations("Pulp Fiction")
