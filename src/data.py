"""Data loading."""
import pandas as pd

from . import config


def _downcast(df):
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    return df


def load_train(nrows=None):
    df = pd.read_csv(config.TRAIN_CSV, na_values=["NULL"],
                     parse_dates=["date_time"], nrows=nrows)
    return _downcast(df)


def load_test(nrows=None):
    df = pd.read_csv(config.TEST_CSV, na_values=["NULL"],
                     parse_dates=["date_time"], nrows=nrows)
    return _downcast(df)
