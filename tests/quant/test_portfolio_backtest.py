# tests/test_portfolio_backtest.py
"""Kurumsal risk metrikleri (Sortino, Calmar, CAGR), eşik taraması ve portföy backtest testleri."""

import numpy as np
import pandas as pd
import pytest

from src.quant import backtest


def test_sortino_cagr_and_calmar_metrics():
    returns = pd.Series([0.02, -0.01, 0.03, -0.005, 0.015])
    s = backtest.summarize(returns)

    assert "sortino" in s and "cagr" in s and "calmar" in s
    assert s["sortino"] > s["sharpe"]  # Pozitif ağırlıklı getiride Sortino > Sharpe
    assert s["cagr"] > 0.0
    assert s["calmar"] > 0.0

    # Hiç negatif gün yoksa Sortino ve Calmar NaN olmalı
    all_pos = pd.Series([0.01, 0.02, 0.01])
    assert np.isnan(backtest.sortino_ratio(all_pos))
    assert np.isnan(backtest.calmar_ratio(all_pos))


def test_sweep_confidence_thresholds_table():
    dates = pd.bdate_range("2026-01-01", periods=10)
    frame = pd.DataFrame(
        {
            "Date": dates,
            "close": [100, 102, 101, 104, 103, 106, 105, 108, 109, 112],
        }
    )
    probs = np.array([0.51, 0.57, 0.49, 0.59, 0.53, 0.61, 0.48, 0.56, 0.62, 0.55])

    df_sweep = backtest.sweep_confidence_thresholds(
        frame, probs, thresholds=(0.50, 0.55, 0.60), cost=0.001
    )
    assert len(df_sweep) == 3
    assert list(df_sweep["Eşik"]) == [0.50, 0.55, 0.60]
    # Eşik yükseldikçe pozisyon oranı azalmalı veya eşit kalmalı
    assert df_sweep["Pozisyon Oranı (%)"].iloc[0] >= df_sweep["Pozisyon Oranı (%)"].iloc[-1]


def test_run_portfolio_backtest_selects_top_k_and_deducts_turnover_cost():
    dates = pd.bdate_range("2026-02-02", periods=6)
    rows = []
    # AAA sürekli yükselen yüksek olasılıklı hisse, BBB düşen düşük olasılıklı hisse
    for i, d in enumerate(dates):
        rows.append({"Date": d, "ticker": "AAA", "close": 100.0 * (1.03**i), "prob": 0.65})
        rows.append({"Date": d, "ticker": "BBB", "close": 100.0 * (0.98**i), "prob": 0.40})
        rows.append({"Date": d, "ticker": "CCC", "close": 100.0 * (1.01**i), "prob": 0.58})
    df_scored = pd.DataFrame(rows)
    xu = pd.Series([0.005] * len(dates), index=dates)

    res_gross = backtest.run_portfolio_backtest(
        df_scored, threshold=0.55, top_k=1, cost=0.0, xu100_returns=xu
    )
    res_net = backtest.run_portfolio_backtest(
        df_scored, threshold=0.55, top_k=1, cost=0.002, xu100_returns=xu
    )

    # Top-1 yalnızca AAA'yı seçtiği için eşit ağırlıklı BIST 100'ü açık ara yenmeli
    assert res_gross.avg_positions == pytest.approx(1.0)
    assert res_gross.active_day_ratio == pytest.approx(1.0)
    assert res_gross.strategy["total_return"] > res_gross.equal_weight["total_return"]
    assert res_net.strategy["total_return"] < res_gross.strategy["total_return"]
    assert res_gross.xu100 is not None
    assert {"strategy", "equal_weight_bist100", "xu100"} <= set(res_gross.curve.columns)
