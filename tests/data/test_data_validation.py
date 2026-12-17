# tests/test_data_validation.py
"""Pandera veri şema ve kalite doğrulama kapısı (src/data_validation.py) birim testleri."""

import numpy as np
import pandas as pd
import pytest

from src.core import config
from src.data import validation as data_validation


def _valid_ohlcv_df() -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=5)
    return pd.DataFrame(
        {
            "Date": dates,
            "ticker": ["AKBNK"] * 5,
            "open": [50.0, 51.0, 52.0, 51.5, 53.0],
            "high": [52.0, 53.0, 54.0, 53.5, 55.0],
            "low": [49.0, 50.0, 51.0, 50.5, 52.0],
            "close": [51.0, 52.0, 51.5, 53.0, 54.0],
            "volume": [1_000_000.0, 1_200_000.0, 0.0, 950_000.0, 1_100_000.0],
        }
    )


def _valid_features_df() -> pd.DataFrame:
    row = {col: 0.5 for col in config.FEATURES}
    row["rsi"] = 55.0
    row["day_of_week"] = 2
    row["month"] = 6
    return pd.DataFrame([row, row])


def test_validate_ohlcv_frame_accepts_valid_data():
    df = _valid_ohlcv_df()
    validated = data_validation.validate_ohlcv_frame(df, context="unit_test")
    assert len(validated) == len(df)


def test_validate_ohlcv_frame_rejects_empty_and_missing_columns():
    with pytest.raises(ValueError, match="boş olamaz"):
        data_validation.validate_ohlcv_frame(pd.DataFrame())

    df = _valid_ohlcv_df().drop(columns=["close"])
    with pytest.raises(ValueError, match="sütunları eksik"):
        data_validation.validate_ohlcv_frame(df)


def test_validate_ohlcv_frame_rejects_negative_price():
    df = _valid_ohlcv_df()
    df.loc[2, "close"] = -10.5
    with pytest.raises(ValueError, match="Pandera OHLCV"):
        data_validation.validate_ohlcv_frame(df)


def test_validate_ohlcv_frame_rejects_high_below_low():
    df = _valid_ohlcv_df()
    df.loc[1, "high"] = 45.0
    df.loc[1, "low"] = 50.0
    with pytest.raises(ValueError, match="Pandera OHLCV"):
        data_validation.validate_ohlcv_frame(df)


def test_validate_features_frame_accepts_valid_features():
    df = _valid_features_df()
    validated = data_validation.validate_features_frame(df)
    assert len(validated) == 2


def test_validate_features_frame_rejects_nan_inf_and_invalid_rsi():
    df_nan = _valid_features_df()
    df_nan.loc[0, "macd"] = np.nan
    with pytest.raises(ValueError, match="Pandera öznitelik"):
        data_validation.validate_features_frame(df_nan)

    df_inf = _valid_features_df()
    df_inf.loc[0, "vol_change"] = np.inf
    with pytest.raises(ValueError, match="Pandera öznitelik"):
        data_validation.validate_features_frame(df_inf)

    df_rsi = _valid_features_df()
    df_rsi.loc[0, "rsi"] = 145.0
    with pytest.raises(ValueError, match="Pandera öznitelik"):
        data_validation.validate_features_frame(df_rsi)
