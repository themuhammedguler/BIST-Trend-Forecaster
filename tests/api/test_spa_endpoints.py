"""FastAPI SPA BFF uçları, marka ikonları, tam boy SMA 200, PPF Alpha ve #analytics testleri."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api import main as api_main
from api import spa_routes
from src.services import visitor_analytics


def test_brand_icon_endpoints_return_existing_files():
    ico_resp = api_main.get_favicon()
    assert ico_resp.path.endswith("favicon.ico")

    avatar_resp = api_main.get_brand_avatar()
    assert avatar_resp.path.endswith((".png", "avatar.png", "logo.png"))


def test_meta_tickers_returns_100_bist_stocks():
    body = spa_routes.get_meta_tickers()
    assert body["ticker_count"] == 100
    assert len(body["tickers"]) == 100
    assert "chatbot_url" in body


def test_ticker_analysis_returns_full_span_sma200_and_ppf_alpha():
    body = spa_routes.get_ticker_analysis(
        ticker="THYAO",
        confidence=0.53,
        live=False,
        cost=0.001,
        use_kelly=False,
        ppf_rate=0.42,
    )
    assert body["ticker"] == "THYAO"
    candles = body["chart"]["candles"]
    sma200 = body["chart"]["sma200"]
    assert len(candles) >= 1500
    assert len(sma200) == len(candles)
    assert all(pt["value"] > 0 for pt in sma200)
    assert "ppf_alpha_pct" in body["backtest"]


def test_paper_trading_and_macro_shock_endpoints():
    paper = spa_routes.run_paper_trading(
        spa_routes.PaperTradingRequest(
            ticker="THYAO", initial_capital=100_000, threshold=0.53, ppf_annual_rate=0.42
        )
    )
    assert "ppf_alpha_pct" in paper
    assert "ppf_final_value" in paper
    assert len(paper["timeline"]) > 10

    macro = spa_routes.run_macro_shock(
        spa_routes.MacroShockRequest(
            ticker="THYAO", usd_change_pct=15, rate_change_bps=250, oil_change_pct=20
        )
    )
    assert len(macro["tornado"]) == 3
    assert "total_impact_pct" in macro


def test_analytics_event_and_admin_key_protection(tmp_path, monkeypatch):
    store = str(tmp_path / "visitor_analytics.json")
    monkeypatch.setattr(visitor_analytics, "DEFAULT_ANALYTICS_PATH", store)
    monkeypatch.setenv("ADMIN_ANALYTICS_KEY", "test-admin-secret")

    fake_req = SimpleNamespace(
        headers={"user-agent": "Mozilla/5.0 (Windows NT 10.0)", "host": "localhost"},
        client=SimpleNamespace(host="127.0.0.1"),
    )
    ev = spa_routes.post_analytics_event(
        spa_routes.AnalyticsEventRequest(path="/", view="technical"),
        fake_req,
    )
    assert ev["recorded"] is True

    # Anahtarsız veya yanlış anahtarla 403 fırlatmalı
    with pytest.raises(HTTPException) as exc1:
        spa_routes.get_analytics_admin_summary(x_admin_key=None)
    assert exc1.value.status_code == 403

    with pytest.raises(HTTPException) as exc2:
        spa_routes.get_analytics_admin_summary(x_admin_key="wrong")
    assert exc2.value.status_code == 403

    # Doğru anahtarla özet dönmeli
    ok = spa_routes.get_analytics_admin_summary(x_admin_key="test-admin-secret")
    assert ok["total_views"] >= 1


def test_risk_desk_endpoint_returns_valid_kelly_and_levels():
    body = spa_routes.get_risk_desk("THYAO")
    assert body["ticker"] == "THYAO"
    assert body["current_price"] > 0
    assert "recommended_pct" in body["kelly"]
    assert "rationale" in body["kelly"]
    assert body["pivot"]["pivot"] is not None
    assert body["atr_exits"] is not None


def test_scanner_endpoint_returns_breadth_and_rows():
    body = spa_routes.get_market_scanner(
        refresh=True, capital=100_000.0, max_weight=0.35, live=False
    )
    assert len(body["rows"]) == 100
    assert "breadth" in body
    assert {"bull", "neutral", "bear", "avg_prob_pct", "regime_label"} <= set(
        body["breadth"].keys()
    )
    probs = [r["prob_pct"] for r in body["rows"]]
    assert max(probs) - min(probs) >= 6.0
    assert (body["breadth"]["bull"] + body["breadth"]["bear"]) >= 5


def test_walk_forward_returns_net_return_sweep_and_bist100_calibration():
    wf = spa_routes.run_walk_forward(spa_routes.WalkForwardRequest(ticker="THYAO"))
    assert len(wf["threshold_sweep"]) >= 4
    assert "Net Getiri (%)" in wf["threshold_sweep"][0]
    assert wf["calibration"] is not None
    assert wf["calibration"]["sample_count"] > 500
