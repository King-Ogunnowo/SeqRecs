from datetime import datetime

import pandas as pd

from feature_engineering.feature_engineering import (
    add_input_target_columns,
    add_movie_token_id,
    build_input_target,
    fit_movie_tokenizer,
    get_recent_user_sequences,
    pad_sequence_column,
    split_by_time,
)


def test_fit_movie_tokenizer_assigns_one_token_per_distinct_movie(spark):
    movies_df = spark.createDataFrame([(1, "A"), (2, "B"), (3, "C")], ["movieId", "title"])

    tokenizer = fit_movie_tokenizer(movies_df)

    assert len(tokenizer.word_index) == 3
    assert set(tokenizer.word_index.keys()) == {"1", "2", "3"}


def test_add_movie_token_id_uses_the_fitted_tokenizer(spark):
    movies_df = spark.createDataFrame([(1, "A"), (2, "B")], ["movieId", "title"])
    ratings_df = spark.createDataFrame([(10, 1), (10, 2)], ["userId", "movieId"])

    tokenizer = fit_movie_tokenizer(movies_df)
    result = add_movie_token_id(ratings_df, tokenizer).collect()

    expected_token_for_movie_1 = tokenizer.word_index["1"]
    row = next(r for r in result if r["movieId"] == 1)
    assert row["movie_token_id"] == expected_token_for_movie_1


def test_split_by_time_partitions_on_holdout_boundary(spark):
    ratings_df = spark.createDataFrame(
        [
            (1, 1, datetime(2020, 1, 1)),
            (1, 2, datetime(2020, 4, 1)),
            (1, 3, datetime(2020, 6, 1)),
        ],
        ["userId", "movieId", "timestamp"],
    )

    train_df, test_df, split_point = split_by_time(ratings_df, holdout_months=3)

    assert split_point == datetime(2020, 3, 1)
    assert train_df.count() == 1
    assert test_df.count() == 2
    assert train_df.count() + test_df.count() == ratings_df.count()


def test_get_recent_user_sequences_orders_oldest_to_newest_and_caps_at_window_plus_one(spark):
    rows = [(1, item_id, datetime(2020, 1, 1 + item_id)) for item_id in range(1, 6)]
    ratings_df = spark.createDataFrame(rows, ["userId", "movie_token_id", "timestamp"])

    result = get_recent_user_sequences(ratings_df, window_size=2).collect()

    assert len(result) == 1
    assert result[0]["recent_sequence"] == [3, 4, 5]


def test_build_input_target_shifts_by_one_position():
    sequence = ["A", "B", "C", "D", "E"]

    input_seq, target_seq = build_input_target(sequence, n=3)

    assert input_seq == ["B", "C", "D"]
    assert target_seq == ["C", "D", "E"]


def test_add_input_target_columns_matches_build_input_target(spark):
    sequence = [86, 892, 2020, 1185, 1076]
    df = spark.createDataFrame([(1, sequence)], ["userId", "recent_sequence"])

    result = add_input_target_columns(df).collect()[0]
    expected_input, expected_target = build_input_target(sequence, n=len(sequence) - 1)

    assert result["input_seq"] == expected_input
    assert result["target_seq"] == expected_target


def test_pad_sequence_column_left_pads_short_sequences():
    df = pd.DataFrame({"seq": [[1, 2, 3]]})

    padded = pad_sequence_column(df, seq_col="seq", maxlen=5)

    assert padded.tolist() == [[0, 0, 1, 2, 3]]


def test_pad_sequence_column_leaves_full_length_sequences_unchanged():
    df = pd.DataFrame({"seq": [[1, 2, 3, 4, 5]]})

    padded = pad_sequence_column(df, seq_col="seq", maxlen=5)

    assert padded.tolist() == [[1, 2, 3, 4, 5]]
