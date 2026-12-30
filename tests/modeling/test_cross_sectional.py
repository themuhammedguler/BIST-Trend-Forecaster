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
