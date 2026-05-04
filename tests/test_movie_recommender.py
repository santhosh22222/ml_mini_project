import pytest

from models.movie_recommender import MovieRecommender


@pytest.fixture(scope="module")
def recommender():
    return MovieRecommender()


def test_recommender_creates(recommender):
    assert recommender is not None


def test_recommend_returns_list(recommender):
    recs = recommender.recommend("The Matrix")
    assert isinstance(recs, list)


def test_recommend_default_top_n(recommender):
    recs = recommender.recommend("The Matrix")
    assert len(recs) <= 5


def test_recommend_custom_top_n(recommender):
    recs = recommender.recommend("Toy Story", top_n=3)
    assert len(recs) <= 3


def test_recommend_excludes_query_movie(recommender):
    recs = recommender.recommend("Inception")
    assert "Inception" not in recs


def test_recommend_unknown_movie_raises(recommender):
    with pytest.raises(ValueError, match="not found"):
        recommender.recommend("Unknown Movie 12345")


def test_recommend_all_results_are_strings(recommender):
    recs = recommender.recommend("Forrest Gump")
    assert all(isinstance(r, str) for r in recs)


def test_similar_genre_movies_are_close(recommender):
    # Both are Animation+Adventure+Comedy — should appear in each other's recs
    recs = recommender.recommend("Toy Story")
    assert "Finding Nemo" in recs
