import os
import subprocess

import pyspark
import pyspark.sql.functions as sf
from pyspark.sql import SparkSession, DataFrame
import pandas as pd
import numpy as np


def read_dat_file(
    spark: SparkSession,
    file_path: str,
    columns: list[tuple[str, str]],
    encoding: str
) -> DataFrame:
    raw = spark.read.option("encoding", encoding).text(file_path)
    split_col = sf.split(sf.col("value"), "::")
    return raw.select(
        *[split_col.getItem(i).cast(dtype).alias(name) for i, (name, dtype) in enumerate(columns)]
    )

def load_ratings(
    spark: SparkSession,
    base_path: str = "/Users/oluwaseyi/Downloads/ml-1m",
) -> DataFrame:
    df = read_dat_file(
        spark,
        os.path.join(base_path, "ratings.dat"),
        columns=[
            ("userId", "int"),
            ("movieId", "int"),
            ("rating", "float"),
            ("timestamp", "long"),
        ],
        encoding="ISO-8859-1",
    )
    return df.withColumn("timestamp", sf.from_unixtime(sf.col("timestamp")).cast("timestamp"))

def load_movies(
    spark: SparkSession,
    base_path: str = "/Users/oluwaseyi/Downloads/ml-1m",
) -> DataFrame:
    return read_dat_file(
        spark,
        os.path.join(base_path, "movies.dat"),
        columns=[
            ("movieId", "int"),
            ("title", "string"),
            ("genres", "string"),
        ],
        encoding="ISO-8859-1",
    )

def load_users(
    spark: SparkSession,
    base_path: str = "/Users/oluwaseyi/Downloads/ml-1m",
) -> DataFrame:
    return read_dat_file(
        spark,
        os.path.join(base_path, "users.dat"),
        columns=[
            ("userId", "int"),
            ("gender", "string"),
            ("age", "int"),
            ("occupation", "string"),
            ("zipCode", "string"),
        ],
        encoding="ISO-8859-1",
    )
