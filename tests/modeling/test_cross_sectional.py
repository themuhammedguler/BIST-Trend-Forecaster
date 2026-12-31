"""Kesitsel Göreceli Alfa (Cross-Sectional Alpha) tarama modeli testleri."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling import cross_sectional


def test_add_cross_sectional_ranks_bounds():
    df = pd.DataFrame(
        {
            "Date": ["2026-12-25"] * 4,
            "rsi": [30.0, 50.0, 70.0, 60.0],
            "roc_5": [-0.02, 0.01, 0.05, 0.0],
            "dist_high_20": [-0.1, -0.05, 0.0, -0.02],
            "rel_strength_bist": [-0.01, 0.0, 0.02, 0.01],
            "vol_ratio": [0.8, 1.0, 2.0, 1.2],
            "ret_vol_10": [0.01, 0.02, 0.03, 0.015],
        }
    )
    ranked = cross_sectional.add_cross_sectional_ranks(df, group_by_date=False)
    for col in cross_sectional.RANK_BASE_FEATURES:
        r_col = f"{col}_rank"
        assert r_col in ranked.columns
        assert ranked[r_col].min() >= 0.0
        assert ranked[r_col].max() <= 1.0


def test_trained_cross_sectional_model_loads_and_separates_stocks():
    model = cross_sectional.load_cross_sectional_model()
    assert model is not None

    rng = np.random.default_rng(42)
    synth = pd.DataFrame(
        {col: rng.normal(0.0, 1.0, size=60) for col in cross_sectional.STOCK_FEATURES}
    )
    synth["rsi"] = rng.uniform(25.0, 78.0, size=60)
    probs = cross_sectional.score_cross_sectional_snapshot(synth, model)
    assert len(probs) == 60
    assert float(np.std(probs)) >= 0.01
    assert float(np.max(probs) - np.min(probs)) >= 0.05


def test_compute_cross_sectional_signals_zscore_and_zero_std():
    # Asimetrik ama yayılımlı olasılık kesiti (hepsi < 0.53 olsa bile üst/alt dilim ayrışmalı)
    probs = np.linspace(0.42, 0.52, 100)
    sig_df = cross_sectional.compute_cross_sectional_signals(probs, z_threshold=0.85)
    assert list(sig_df.columns) == ["raw_prob", "z_score", "percentile", "signal_code"]
    assert (sig_df["signal_code"] == "up").sum() >= 15
    assert (sig_df["signal_code"] == "down").sum() >= 15
    assert sig_df["percentile"].iloc[-1] == 100.0
    assert sig_df["z_score"].iloc[-1] > 0.85

    # Sıfır varyans uç durumu: sıfıra bölme hatası olmamalı, tümü nötr dönmeli
    flat = np.full(20, 0.50)
    flat_df = cross_sectional.compute_cross_sectional_signals(flat)
    assert (flat_df["z_score"] == 0.0).all()
    assert (flat_df["signal_code"] == "neutral").all()


def test_compute_distribution_stats_keys():
    stats = cross_sectional.compute_distribution_stats(np.linspace(0.40, 0.56, 50))
    for key in ("method", "z_threshold", "min", "max", "mean", "std", "q10", "q50", "q90"):
        assert key in stats
    assert stats["max"] > stats["min"]
    assert stats["std"] > 0.0
