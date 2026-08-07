import argparse
import os
import sys
from pathlib import Path

import mlflow
from pyspark.sql import SparkSession

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from data_loader.data_loader import load_movies, load_ratings
from evaluate_recommendations.evaluate_recommendations import (
    build_seen_movies,
    build_test_ground_truth,
    evaluate_and_log,
)
from feature_engineering.feature_engineering import (
    add_input_target_columns,
    add_movie_token_id,
    fit_movie_tokenizer,
    get_recent_user_sequences,
    pad_sequence_column,
    split_by_time,
)
from trainer.trainer import train_model
from trainer.utils import split_by_user

DEFAULT_MLFLOW_TRACKING_URI = f"sqlite:///{Path(__file__).resolve().parents[2] / 'mlflow.db'}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the SASRec-style recommender")

    parser.add_argument("--data-path", type=str, default="/Users/oluwaseyi/Downloads/ml-1m")
    parser.add_argument("--mlflow-tracking-uri", type=str, default=DEFAULT_MLFLOW_TRACKING_URI)
    parser.add_argument("--mlflow-experiment", type=str, default="sasrec_movielens")
    parser.add_argument("--sequence-length", type=int, default=300)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--num-attention-blocks", type=int, default=1)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument("--pad-id", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--holdout-months", type=int, default=3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--rating-threshold", type=float, default=4.0)
    parser.add_argument("--n-recommendations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--disable-gpu",
        action="store_true",
        help=(
            "Run TensorFlow on CPU only. Needed on Apple Silicon when num_heads > 1: "
            "Keras' fused attention kernel has no Metal GPU implementation for the "
            "boolean mask broadcast it generates when combining the causal and "
            "padding masks across multiple heads."
        ),
    )

    return parser.parse_args(argv)


def build_spark_session() -> SparkSession:
    return SparkSession.builder.master("local[*]").appName("sasrec_pipeline").getOrCreate()


def run_pipeline(spark, ratings, movies, args: argparse.Namespace):
    if args.disable_gpu:
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")

    mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment(args.mlflow_experiment)

    tokenizer = fit_movie_tokenizer(movies)
    ratings = add_movie_token_id(ratings, tokenizer)
    vocab_size = len(tokenizer.word_index) + 1

    train_df, test_df, split_point = split_by_time(ratings, holdout_months=args.holdout_months)

    train_user_sequences = get_recent_user_sequences(train_df, window_size=args.sequence_length)
    train_user_sequences = add_input_target_columns(train_user_sequences)
    train_user_sequences_pdf = train_user_sequences.toPandas()

    train_pdf, val_pdf = split_by_user(
        train_user_sequences_pdf, test_size=args.val_fraction, seed=args.seed
    )

    train_input_sequences = pad_sequence_column(train_pdf, "input_seq", args.sequence_length)
    train_target_sequences = pad_sequence_column(train_pdf, "target_seq", args.sequence_length)
    val_input_sequences = pad_sequence_column(val_pdf, "input_seq", args.sequence_length)
    val_target_sequences = pad_sequence_column(val_pdf, "target_seq", args.sequence_length)

    model, history, run_id = train_model(
        vocab_size=vocab_size,
        sequence_length=args.sequence_length,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_attention_blocks=args.num_attention_blocks,
        dropout_rate=args.dropout_rate,
        pad_id=args.pad_id,
        train_input_sequences=train_input_sequences,
        train_target_sequences=train_target_sequences,
        val_input_sequences=val_input_sequences,
        val_target_sequences=val_target_sequences,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
    )

    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(
            {
                "data_path": args.data_path,
                "holdout_months": args.holdout_months,
                "val_fraction": args.val_fraction,
                "rating_threshold": args.rating_threshold,
                "n_recommendations": args.n_recommendations,
                "seed": args.seed,
                "vocab_size": vocab_size,
                "split_point": str(split_point),
            }
        )

    test_ground_truth = build_test_ground_truth(
        test_df, rating_threshold=args.rating_threshold
    ).toPandas()
    seen_movies = build_seen_movies(train_df).toPandas()

    eval_sequences = get_recent_user_sequences(
        train_df, window_size=args.sequence_length - 1
    ).toPandas()

    eval_df = eval_sequences.merge(test_ground_truth, on="userId", how="inner").merge(
        seen_movies, on="userId", how="left"
    )
    eval_padded_input = pad_sequence_column(eval_df, "recent_sequence", args.sequence_length)

    metrics = evaluate_and_log(
        model,
        eval_df,
        eval_padded_input,
        run_id=run_id,
        n_recommendations=args.n_recommendations,
    )

    return run_id, metrics


def main():
    args = parse_args()
    spark = build_spark_session()

    ratings = load_ratings(spark, base_path=args.data_path)
    movies = load_movies(spark, base_path=args.data_path)

    run_id, metrics = run_pipeline(spark, ratings, movies, args)

    spark.stop()

    print(f"Run ID: {run_id}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
