import mlflow
import numpy as np
import pyspark.sql.functions as sf
from pyspark.sql import DataFrame


def build_test_ground_truth(
    test_df: DataFrame,
    rating_threshold: float = 4,
    user_col: str = "userId",
    item_col: str = "movie_token_id",
    rating_col: str = "rating",
) -> DataFrame:
    rated_movie = sf.struct(sf.col(rating_col), sf.col(item_col))
    return (
        test_df.filter(sf.col(rating_col) > rating_threshold)
        .withColumn("rated_movie", rated_movie)
        .groupBy(user_col)
        .agg(sf.sort_array(sf.collect_list("rated_movie"), asc=False).alias("sorted_ground_truth"))
        .withColumn("ground_truth_movies", sf.col(f"sorted_ground_truth.{item_col}"))
        .withColumn("ground_truth_ratings", sf.col(f"sorted_ground_truth.{rating_col}"))
        .select(user_col, "ground_truth_movies", "ground_truth_ratings")
    )


def build_seen_movies(
    train_df: DataFrame,
    user_col: str = "userId",
    item_col: str = "movie_token_id",
) -> DataFrame:
    return train_df.groupBy(user_col).agg(sf.collect_set(item_col).alias("seen_movie_ids"))


def compute_recommendation_metrics(
    model,
    eval_df,
    eval_padded_input,
    n_recommendations: int = 10,
    batch_size: int = 2000,
) -> dict:
    precisions, recalls, ndcgs = [], [], []

    for start in range(0, len(eval_df), batch_size):
        end = start + batch_size
        batch_input = eval_padded_input[start:end]
        batch_rows = eval_df.iloc[start:end]

        logits = model.predict(batch_input, verbose=0)
        last_position_logits = logits[:, -1, :]

        for i, (_, row) in enumerate(batch_rows.iterrows()):
            scores = last_position_logits[i].copy()
            scores[list(row["seen_movie_ids"])] = -np.inf

            top_n_idx = np.argpartition(scores, -n_recommendations)[-n_recommendations:]
            top_n_idx = top_n_idx[np.argsort(-scores[top_n_idx])]

            gt_relevance = dict(zip(row["ground_truth_movies"], row["ground_truth_ratings"]))
            hits = [m for m in top_n_idx if m in gt_relevance]

            precisions.append(len(hits) / n_recommendations)
            recalls.append(len(hits) / len(gt_relevance) if gt_relevance else 0.0)

            dcg = sum(
                gt_relevance.get(m, 0) / np.log2(rank + 2) for rank, m in enumerate(top_n_idx)
            )
            ideal = row["ground_truth_ratings"][:n_recommendations]
            idcg = sum(rel / np.log2(rank + 2) for rank, rel in enumerate(ideal))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"precision_at_{n_recommendations}": float(np.mean(precisions)),
        f"recall_at_{n_recommendations}": float(np.mean(recalls)),
        f"ndcg_at_{n_recommendations}": float(np.mean(ndcgs)),
    }


def evaluate_and_log(
    model,
    eval_df,
    eval_padded_input,
    run_id: str,
    n_recommendations: int = 10,
    batch_size: int = 2000,
) -> dict:
    metrics = compute_recommendation_metrics(
        model,
        eval_df,
        eval_padded_input,
        n_recommendations=n_recommendations,
        batch_size=batch_size,
    )
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
    return metrics
