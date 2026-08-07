import mlflow
import numpy as np
import pandas as pd
import pytest

from evaluate_recommendations.evaluate_recommendations import (
    build_seen_movies,
    build_test_ground_truth,
    compute_recommendation_metrics,
    evaluate_and_log,
)


class FakeModel:
    """Stands in for a trained model: returns fixed scores at the last sequence position."""

    def __init__(self, last_position_scores: np.ndarray):
        self._last_position_scores = last_position_scores

    def predict(self, x, verbose=0):
        batch_size, seq_len = np.asarray(x).shape
        vocab_size = self._last_position_scores.shape[1]
        logits = np.zeros((batch_size, seq_len, vocab_size))
        logits[:, -1, :] = self._last_position_scores
        return logits


def make_eval_df(seen_movie_ids, ground_truth_movies, ground_truth_ratings):
    return pd.DataFrame(
        {
            "seen_movie_ids": [seen_movie_ids],
            "ground_truth_movies": [ground_truth_movies],
            "ground_truth_ratings": [ground_truth_ratings],
        }
    )


def test_build_test_ground_truth_filters_and_orders_by_rating(spark):
    test_df = spark.createDataFrame(
        [
            (1, 10, 5.0),
            (1, 11, 4.5),
            (1, 12, 3.0),  # below threshold, excluded
            (2, 20, 5.0),
        ],
        ["userId", "movie_token_id", "rating"],
    )

    result = {
        row["userId"]: row for row in build_test_ground_truth(test_df, rating_threshold=4).collect()
    }

    assert result[1]["ground_truth_movies"] == [10, 11]
    assert result[1]["ground_truth_ratings"] == [5.0, 4.5]
    assert result[2]["ground_truth_movies"] == [20]


def test_build_seen_movies_collects_distinct_items_per_user(spark):
    train_df = spark.createDataFrame(
        [(1, 10), (1, 11), (1, 10), (2, 20)],
        ["userId", "movie_token_id"],
    )

    result = {
        row["userId"]: set(row["seen_movie_ids"]) for row in build_seen_movies(train_df).collect()
    }

    assert result[1] == {10, 11}
    assert result[2] == {20}


def test_compute_recommendation_metrics_perfect_ranking():
    scores = np.array([[1.0, 3.0, 0.5, 5.0, 0.1]])  # movie 3 highest, movie 1 second
    model = FakeModel(scores)
    eval_df = make_eval_df(
        seen_movie_ids=[], ground_truth_movies=[3, 1], ground_truth_ratings=[5, 4]
    )
    eval_padded_input = np.zeros((1, 6), dtype=int)

    metrics = compute_recommendation_metrics(model, eval_df, eval_padded_input, n_recommendations=2)

    assert metrics["precision_at_2"] == pytest.approx(1.0)
    assert metrics["recall_at_2"] == pytest.approx(1.0)
    assert metrics["ndcg_at_2"] == pytest.approx(1.0)


def test_compute_recommendation_metrics_no_hits():
    scores = np.array([[5.0, 0.1, 0.1, 0.1, 0.1]])  # movie 0 highest, nowhere near ground truth
    model = FakeModel(scores)
    eval_df = make_eval_df(
        seen_movie_ids=[], ground_truth_movies=[3, 4], ground_truth_ratings=[5, 4]
    )
    eval_padded_input = np.zeros((1, 6), dtype=int)

    metrics = compute_recommendation_metrics(model, eval_df, eval_padded_input, n_recommendations=1)

    assert metrics["precision_at_1"] == pytest.approx(0.0)
    assert metrics["recall_at_1"] == pytest.approx(0.0)
    assert metrics["ndcg_at_1"] == pytest.approx(0.0)


def test_compute_recommendation_metrics_excludes_already_seen_movies():
    # movie 3 scores highest but has already been seen, so movie 1 should be recommended instead
    scores = np.array([[1.0, 3.0, 0.5, 5.0, 0.1]])
    model = FakeModel(scores)
    eval_df = make_eval_df(seen_movie_ids=[3], ground_truth_movies=[1], ground_truth_ratings=[4])
    eval_padded_input = np.zeros((1, 6), dtype=int)

    metrics = compute_recommendation_metrics(model, eval_df, eval_padded_input, n_recommendations=1)

    assert metrics["precision_at_1"] == pytest.approx(1.0)


def test_evaluate_and_log_writes_metrics_to_the_given_run(mlflow_tmp_tracking):
    with mlflow.start_run() as run:
        run_id = run.info.run_id

    scores = np.array([[1.0, 3.0, 0.5, 5.0, 0.1]])
    model = FakeModel(scores)
    eval_df = make_eval_df(
        seen_movie_ids=[], ground_truth_movies=[3, 1], ground_truth_ratings=[5, 4]
    )
    eval_padded_input = np.zeros((1, 6), dtype=int)

    metrics = evaluate_and_log(
        model, eval_df, eval_padded_input, run_id=run_id, n_recommendations=2
    )

    logged = mlflow.get_run(run_id).data.metrics
    assert logged["precision_at_2"] == pytest.approx(metrics["precision_at_2"])
    assert logged["ndcg_at_2"] == pytest.approx(1.0)
