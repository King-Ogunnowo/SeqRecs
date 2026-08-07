import pyspark.sql.functions as sf
import pytest

from data_loader.data_loader import load_movies, load_ratings, load_users, read_dat_file


def write_dat_file(path, lines):
    with open(path, "w", encoding="ISO-8859-1") as f:
        f.write("\n".join(lines) + "\n")


def test_read_dat_file_parses_and_casts_columns(spark, tmp_path):
    file_path = tmp_path / "sample.dat"
    write_dat_file(file_path, ["1::2::3.5::100"])

    df = read_dat_file(
        spark,
        str(file_path),
        columns=[("a", "int"), ("b", "int"), ("c", "float"), ("d", "long")],
        encoding="UTF-8",
    )

    row = df.collect()[0]
    assert row["a"] == 1
    assert row["b"] == 2
    assert row["c"] == 3.5
    assert row["d"] == 100
    assert df.schema["a"].dataType.typeName() == "integer"
    assert df.schema["c"].dataType.typeName() == "float"
    assert df.schema["d"].dataType.typeName() == "long"


def test_read_dat_file_column_names_and_order_match_spec(spark, tmp_path):
    file_path = tmp_path / "sample.dat"
    write_dat_file(file_path, ["x::y::z"])

    df = read_dat_file(
        spark,
        str(file_path),
        columns=[("first", "string"), ("second", "string"), ("third", "string")],
        encoding="UTF-8",
    )

    assert df.columns == ["first", "second", "third"]


def test_read_dat_file_multiple_rows(spark, tmp_path):
    file_path = tmp_path / "sample.dat"
    write_dat_file(file_path, ["1::a", "2::b", "3::c"])

    df = read_dat_file(
        spark,
        str(file_path),
        columns=[("id", "int"), ("label", "string")],
        encoding="UTF-8",
    )

    assert df.count() == 3
    assert {row["label"] for row in df.collect()} == {"a", "b", "c"}


def test_load_ratings_schema_and_values(spark, tmp_path):
    write_dat_file(tmp_path / "ratings.dat", ["1::1193::5::978300760"])

    df = load_ratings(spark, base_path=str(tmp_path))
    row = df.collect()[0]

    assert df.columns == ["userId", "movieId", "rating", "timestamp"]
    assert row["userId"] == 1
    assert row["movieId"] == 1193
    assert row["rating"] == 5.0

    round_tripped = df.select(sf.col("timestamp").cast("long").alias("epoch")).collect()[0]["epoch"]
    assert round_tripped == 978300760


def test_load_ratings_timestamp_column_is_timestamp_type(spark, tmp_path):
    write_dat_file(tmp_path / "ratings.dat", ["1::1193::5::978300760"])

    df = load_ratings(spark, base_path=str(tmp_path))
    assert df.schema["timestamp"].dataType.typeName() == "timestamp"


def test_load_ratings_missing_file_raises(spark, tmp_path):
    with pytest.raises(Exception):
        load_ratings(spark, base_path=str(tmp_path))


def test_load_movies_schema_and_values(spark, tmp_path):
    write_dat_file(tmp_path / "movies.dat", ["1::Toy Story (1995)::Animation|Children's|Comedy"])

    df = load_movies(spark, base_path=str(tmp_path))
    row = df.collect()[0]

    assert df.columns == ["movieId", "title", "genres"]
    assert row["movieId"] == 1
    assert row["title"] == "Toy Story (1995)"
    assert row["genres"] == "Animation|Children's|Comedy"


def test_load_movies_title_with_single_colon_is_not_split(spark, tmp_path):
    write_dat_file(
        tmp_path / "movies.dat",
        ["260::Star Wars: Episode IV - A New Hope (1977)::Action|Adventure|Sci-Fi"],
    )

    df = load_movies(spark, base_path=str(tmp_path))
    row = df.collect()[0]

    assert row["title"] == "Star Wars: Episode IV - A New Hope (1977)"
    assert row["genres"] == "Action|Adventure|Sci-Fi"


def test_load_users_schema_and_values(spark, tmp_path):
    write_dat_file(tmp_path / "users.dat", ["1::F::1::10::48067"])

    df = load_users(spark, base_path=str(tmp_path))
    row = df.collect()[0]

    assert df.columns == ["userId", "gender", "age", "occupation", "zipCode"]
    assert row["userId"] == 1
    assert row["gender"] == "F"
    assert row["age"] == 1
    assert row["occupation"] == "10"
    assert row["zipCode"] == "48067"
