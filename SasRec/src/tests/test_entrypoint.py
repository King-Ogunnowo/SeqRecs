from datetime import datetime, timedelta

from entrypoint.entrypoint import parse_args, run_pipeline


def test_parse_args_defaults():
    args = parse_args([])

    assert args.data_path == "/Users/oluwaseyi/Downloads/ml-1m"
    assert args.sequence_length == 300
    assert args.embed_dim == 32
    assert args.num_attention_blocks == 1
    assert args.epochs == 5
    assert args.seed == 42


def test_parse_args_overrides():
    args = parse_args(
        [
            "--sequence-length", "50",
            "--embed-dim", "16",
            "--num-attention-blocks", "2",
            "--epochs", "1",
            "--seed", "7",
        ]
    )

    assert args.sequence_length == 50
    assert args.embed_dim == 16
    assert args.num_attention_blocks == 2
    assert args.epochs == 1
    assert args.seed == 7


def test_run_pipeline_trains_and_evaluates_end_to_end(spark, mlflow_tmp_tracking, tmp_path):
    rows = []
    for user_id in range(1, 11):
        for i in range(8):
            movie_id = ((user_id + i) % 15) + 1
            rating = 5.0 if i % 2 == 0 else 4.0
            timestamp = datetime(2020, 1, 1) + timedelta(days=10 * i)
            rows.append((user_id, movie_id, rating, timestamp))

    ratings = spark.createDataFrame(rows, ["userId", "movieId", "rating", "timestamp"])
    movies = spark.createDataFrame(
        [(movie_id, f"Movie {movie_id}", "Genre") for movie_id in range(1, 16)],
        ["movieId", "title", "genres"],
    )

    args = parse_args(
        [
            "--mlflow-tracking-uri", f"sqlite:///{tmp_path}/mlflow.db",
            "--sequence-length", "5",
            "--embed-dim", "4",
            "--num-heads", "1",
            "--num-attention-blocks", "1",
            "--dropout-rate", "0.0",
            "--batch-size", "2",
            "--epochs", "1",
            "--patience", "1",
            "--holdout-months", "1",
            "--val-fraction", "0.2",
            "--rating-threshold", "3.5",
            "--n-recommendations", "2",
            "--seed", "42",
        ]
    )

    run_id, metrics = run_pipeline(spark, ratings, movies, args)

    assert isinstance(run_id, str) and len(run_id) > 0
    assert set(metrics.keys()) == {"precision_at_2", "recall_at_2", "ndcg_at_2"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
