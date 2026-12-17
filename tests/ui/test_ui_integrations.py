"""Modüler UI görünümleri ve diagnosis/risk_guard/rate_limiter/health entegrasyon testleri."""

from __future__ import annotations

import pandas as pd

from src.ui import components
from src.ui.views import fundamental_view, mlops_view, risk_desk_view, single_ticker


def test_shared_ui_constants_and_quotes_are_single_source_of_truth():
    """LOCKED_PLOTLY_CONFIG ve canlı fiyat cache'i components üzerinden tekilleşmiş olmalı."""
    assert single_ticker.LOCKED_PLOTLY_CONFIG is components.LOCKED_PLOTLY_CONFIG
    assert single_ticker.get_cached_live_market_quotes is components.get_cached_live_market_quotes
    assert not hasattr(components, "render_sidebar_model_info")


def test_mlops_postmortem_diagnosis_attaches_root_causes():
    """Gerçekleşen 1G yanılgı kayıtları diagnosis.py ile kök neden etiketlenmeli."""
    eval_df = pd.DataFrame(
        [
            {
                "Tarih": "2026-12-10",
                "Yön": "YÜKSELİŞ",
                "1G İsabet": "❌ Yanılgı",
                "1G Getiri (%)": -3.5,
            },
            {
                "Tarih": "2026-12-11",
                "Yön": "YÜKSELİŞ",
                "1G İsabet": "✅ Başarılı",
                "1G Getiri (%)": 2.1,
            },
        ]
    )
    full_df = pd.DataFrame(
        [
            {
                "Date": "2026-12-10",
                "xu100_ret": -0.032,
                "usdtry_change": 0.005,
                "vol_ratio": 1.1,
            },
            {
                "Date": "2026-12-11",
                "xu100_ret": 0.015,
                "usdtry_change": 0.001,
                "vol_ratio": 1.3,
            },
        ]
    )

    out_df, miss_causes = mlops_view._attach_postmortem_diagnosis(eval_df, full_df)
    assert "1G Kök Neden (XAI)" in out_df.columns
    assert "BIST 100" in out_df.loc[0, "1G Kök Neden (XAI)"]
    assert out_df.loc[1, "1G Kök Neden (XAI)"] == "Öngörülen Yön"
    assert sum(miss_causes.values()) == 1


def test_risk_shock_banner_detects_market_crash(monkeypatch):
    """BIST 100 -%3.5 çöküşünde risk_guard şok tespiti yapmalı ve uyarı göstermeli."""
    rendered_html: list[str] = []
    monkeypatch.setattr(
        risk_desk_view.st, "markdown", lambda html, **kw: rendered_html.append(str(html))
    )

    input_df = pd.DataFrame([{"xu100_ret": -0.04, "usdtry_change": 0.01}])
    full_df = pd.DataFrame([{"close": 100.0}, {"close": 92.0}])
    assessment = risk_desk_view.render_risk_shock_banner(input_df, full_df, prob=0.62, signal_int=1)

    assert assessment.is_shock is True
    assert len(rendered_html) == 1
    assert "Piyasa Şoku Koruma Kalkanı" in rendered_html[0]


def test_fundamental_llm_rate_limiter_enforces_session_quota(monkeypatch):
    """Ardışık LLM çağrıları 4/dk limitini aştığında rate_limiter engellemeli."""
    fake_state: dict = {}
    monkeypatch.setattr(fundamental_view.st, "session_state", fake_state)

    for _ in range(4):
        res = fundamental_view._consume_llm_quota()
        assert res.allowed is True

    blocked = fundamental_view._consume_llm_quota()
    assert blocked.allowed is False
    assert blocked.retry_after_seconds >= 1
