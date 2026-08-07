import numpy as np
import pandas as pd


def split_by_user(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_users = df["userId"].unique()
    n_test_users = int(len(unique_users) * test_size)
    rng = np.random.default_rng(seed)
    test_users = rng.choice(unique_users, size=n_test_users, replace=False)
    train_df = df[~df["userId"].isin(test_users)]
    test_df = df[df["userId"].isin(test_users)]
    return train_df, test_df
