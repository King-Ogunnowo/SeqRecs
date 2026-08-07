import pandas as pd

from trainer.utils import split_by_user


def make_sequences_df(user_ids):
    return pd.DataFrame({"userId": user_ids, "value": range(len(user_ids))})


def test_split_by_user_produces_disjoint_user_sets():
    df = make_sequences_df(list(range(1, 11)))

    train_df, test_df = split_by_user(df, test_size=0.2, seed=0)

    train_users = set(train_df["userId"])
    test_users = set(test_df["userId"])

    assert train_users.isdisjoint(test_users)
    assert train_users | test_users == set(range(1, 11))
    assert len(test_users) == 2


def test_split_by_user_is_reproducible_with_the_same_seed():
    df = make_sequences_df(list(range(1, 11)))

    _, test_df_a = split_by_user(df, test_size=0.2, seed=123)
    _, test_df_b = split_by_user(df, test_size=0.2, seed=123)

    assert set(test_df_a["userId"]) == set(test_df_b["userId"])


def test_split_by_user_differs_across_seeds():
    df = make_sequences_df(list(range(1, 51)))

    _, test_df_a = split_by_user(df, test_size=0.2, seed=1)
    _, test_df_b = split_by_user(df, test_size=0.2, seed=2)

    assert set(test_df_a["userId"]) != set(test_df_b["userId"])
