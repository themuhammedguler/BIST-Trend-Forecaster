# tests/test_time_decay_and_features.py
"""Enflasyon-bağımsız v4.0 öznitelikleri ve üstel zaman ağırlıklandırması testleri."""

import numpy as np
import pandas as pd
import pytest

from src.data import features
from src.modeling import tune


def test_compute_time_decay_weights_monotonic_and_normalized():
    dates = pd.bdate_range("2020-01-01", "2026-01-01")
    w = tune.compute_time_decay_weights(dates, half_life_days=730)

    assert len(w) == len(dates)
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-6)
    # En yeni tarih en eski tarihten kesinlikle daha yüksek ağırlığa sahip olmalı
    assert w[-1] > w[0] * 4.0
    assert np.all(np.diff(w) >= 0.0)

    # half_life_days <= 0 veya None iken tüm ağırlıklar 1.0 olmalı
    np.testing.assert_allclose(tune.compute_time_decay_weights(dates, 0), np.ones(len(dates)))
    np.testing.assert_allclose(tune.compute_time_decay_weights(dates, None), np.ones(len(dates)))


def test_inflation_invariant_v4_features_are_scale_invariant():
    """10x ölçeklenen seride ret_vol_10, macd_ratio ve dist_high_20 sabit kalmalı."""
    dates = pd.bdate_range("2025-01-01", periods=90)
    base_close = 100.0 + np.cumsum(np.sin(np.arange(90) * 0.25) * 1.5 + 0.2)

    def _make_df(scale: float) -> pd.DataFrame:
        c = base_close * scale
        return pd.DataFrame(
            {
                "Date": dates,
                "ticker": "THYAO",
                "open": c * 0.995,
                "high": c * 1.015,
                "low": c * 0.985,
                "close": c,
                "volume": np.full(len(dates), 1_000_000.0),
            }
        )

    xu_df = pd.DataFrame(
        {
            "Date": dates,
            "ticker": "XU100",
            "open": 9000.0 + np.arange(90) * 10.0,
            "high": 9050.0 + np.arange(90) * 10.0,
            "low": 8950.0 + np.arange(90) * 10.0,
            "close": 9000.0 + np.arange(90) * 10.0,
            "volume": np.full(len(dates), 5_000_000.0),
        }
    )

    f1 = features.add_features(_make_df(1.0), macro_df=xu_df, drop_incomplete_target=False)
    f10 = features.add_features(_make_df(10.0), macro_df=xu_df, drop_incomplete_target=False)

    for col in ("ret_vol_10", "macd_ratio", "dist_high_20", "xu100_trend_20"):
        assert col in f1.columns
        np.testing.assert_allclose(f1[col].to_numpy(), f10[col].to_numpy(), atol=1e-6)
        assert np.isfinite(f1[col].to_numpy()).all()
    assert (f1["dist_high_20"] <= 1e-9).all()
    assert (f1["xu100_trend_20"] > 0.0).any()
