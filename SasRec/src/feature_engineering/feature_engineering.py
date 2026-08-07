import pandas as pd
import pyspark.sql.functions as sf
import tensorflow as tf
from pyspark.sql import DataFrame, Window


def fit_movie_tokenizer(movies_df: DataFrame) -> tf.keras.preprocessing.text.Tokenizer:
    tokenizer = tf.keras.preprocessing.text.Tokenizer()
    movie_ids = movies_df.select("movieId").distinct().toPandas()["movieId"].astype(str).tolist()
    tokenizer.fit_on_texts(movie_ids)
    return tokenizer


def add_movie_token_id(
    ratings_df: DataFrame,
    tokenizer: tf.keras.preprocessing.text.Tokenizer,
    movie_col: str = "movieId",
    token_col: str = "movie_token_id",
) -> DataFrame:
    token_udf = sf.udf(lambda x: tokenizer.texts_to_sequences([str(x)])[0][0], "int")
    return ratings_df.withColumn(token_col, token_udf(sf.col(movie_col)))


def split_by_time(
    ratings_df: DataFrame,
    timestamp_col: str = "timestamp",
    holdout_months: int = 3,
):
    split_point = ratings_df.select(sf.max(timestamp_col)).collect()[0][0] - pd.DateOffset(
        months=holdout_months
    )
    train_df = ratings_df.filter(sf.col(timestamp_col) < split_point)
    test_df = ratings_df.filter(sf.col(timestamp_col) >= split_point)
    return train_df, test_df, split_point


def get_recent_user_sequences(
    ratings_df: DataFrame,
    user_col: str = "userId",
    item_col: str = "movie_token_id",
    timestamp_col: str = "timestamp",
    window_size: int = 300,
) -> DataFrame:
    recent_window = Window.partitionBy(user_col).orderBy(sf.col(timestamp_col).desc())

    recent_items = ratings_df.withColumn("rn_desc", sf.row_number().over(recent_window)).filter(
        sf.col("rn_desc") <= window_size + 1
    )

    return (
        recent_items.withColumn("ts_item", sf.struct(sf.col(timestamp_col), sf.col(item_col)))
        .groupBy(user_col)
        .agg(sf.sort_array(sf.collect_list("ts_item")).alias("sorted_pairs"))
        .withColumn("recent_sequence", sf.col(f"sorted_pairs.{item_col}"))
        .select(user_col, "recent_sequence")
    )


def build_input_target(seq: list, n: int = 300) -> tuple[list, list]:
    seq = list(seq)
    window = seq[-(n + 1) :]
    input_seq = window[:-1]
    target_seq = window[1:]
    return input_seq, target_seq


def add_input_target_columns(
    df: DataFrame,
    seq_col: str = "recent_sequence",
    input_col: str = "input_seq",
    target_col: str = "target_seq",
) -> DataFrame:
    seq_len = sf.size(sf.col(seq_col))
    return df.withColumn(input_col, sf.slice(sf.col(seq_col), 1, seq_len - 1)).withColumn(
        target_col, sf.slice(sf.col(seq_col), 2, seq_len - 1)
    )


def pad_sequence_column(df: pd.DataFrame, seq_col: str, maxlen: int, padding: str = "pre"):
    return tf.keras.preprocessing.sequence.pad_sequences(
        df[seq_col].tolist(), maxlen=maxlen, padding=padding
    )
