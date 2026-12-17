"""Otonom Günlük Tahmin & Ledger Güncelleme (src/daily_updater.py) birim testleri."""

import json

import pandas as pd
import pytest

from src.core import network
from src.services import daily_updater


@pytest.fixture
def mock_scan_results():
    """Örnek piyasa tarama sonuç tablosu."""
    return pd.DataFrame(
        [
            {
                "Hisse": "THYAO",
                "ticker_code": "THYAO.IS",
                "Son Fiyat (TL)": 310.50,
                "_prob": 0.65,
                "Tahmin": "YUKARI 🚀",
            },
            {
                "Hisse": "GARAN",
                "ticker_code": "GARAN.IS",
                "Son Fiyat (TL)": 125.00,
                "_prob": 0.42,
                "Tahmin": "DÜŞÜŞ 🔻",
            },
            {
                "Hisse": "KCHOL",
                "ticker_code": "KCHOL.IS",
                "Son Fiyat (TL)": 180.20,
                "_prob": 0.58,
                "Tahmin": "YUKARI 🚀",
            },
        ]
    )


def test_run_daily_forecast_dry_run(monkeypatch, mock_scan_results):
    from src.quant import scanner

    monkeypatch.setattr(scanner, "scan_market", lambda *args, **kwargs: (mock_scan_results, []))

    result = daily_updater.run_daily_forecast(dry_run=True, send_email=False)
    assert result["success"] is True
    assert result["recorded_count"] == 3
    assert result["dry_run"] is True
    assert len(result["failed_tickers"]) == 0
    assert len(result["top_picks"]) == 2  # prob >= 0.52 (THYAO %65, KCHOL %58)


def test_run_daily_forecast_records_to_audit_log(monkeypatch, mock_scan_results, tmp_path):
    from src.quant import scanner

    monkeypatch.setattr(scanner, "scan_market", lambda *args, **kwargs: (mock_scan_results, []))

    custom_log = str(tmp_path / "custom_audit.json")
    result = daily_updater.run_daily_forecast(
        dry_run=False,
        send_email=False,
        audit_log_path=custom_log,
    )

    assert result["success"] is True
    assert result["recorded_count"] == 3

    with open(custom_log, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 3
    tickers = {entry["ticker"] for entry in data}
    assert tickers == {"THYAO", "GARAN", "KCHOL"}


def test_run_daily_forecast_handles_market_unavailable(monkeypatch):
    from src.quant import scanner

    def failing_scan(*args, **kwargs):
        raise network.MarketDataUnavailableError("Sunucuya ulaşılamadı")

    monkeypatch.setattr(scanner, "scan_market", failing_scan)

    result = daily_updater.run_daily_forecast(dry_run=True, send_email=False)
    assert result["success"] is False
    assert result["recorded"] == 0
    assert "Sunucuya ulaşılamadı" in result["error"]


def test_run_daily_forecast_sends_email_when_configured(monkeypatch, mock_scan_results, tmp_path):
    from src.quant import scanner
    from src.services import email_alerts

    monkeypatch.setattr(scanner, "scan_market", lambda *args, **kwargs: (mock_scan_results, []))

    sent_emails = []

    def mock_send(*args, **kwargs):
        sent_emails.append(kwargs)
        return True

    monkeypatch.setattr(email_alerts, "send_email_alert", mock_send)
    monkeypatch.setenv("ALERT_RECIPIENT_EMAIL", "test@example.com")
    monkeypatch.setenv("SMTP_USER", "smtp_tester")

    custom_log = str(tmp_path / "custom_audit.json")
    result = daily_updater.run_daily_forecast(
        dry_run=False,
        send_email=True,
        audit_log_path=custom_log,
    )

    assert result["success"] is True
    assert result["email_sent"] is True
    assert len(sent_emails) == 1


def test_build_daily_newsletter_and_picks(mock_scan_results):
    html, picks = daily_updater.build_daily_newsletter(mock_scan_results, report_date="2026-11-09")
    assert "<!DOCTYPE html>" in html
    assert len(picks) == 2  # prob >= 0.52 (THYAO %65, KCHOL %58)
    assert picks[0]["ticker"] == "THYAO"
    assert picks[0]["prob_1d"] == 65.0
    assert "corridor_1d" in picks[0]
    assert "confluence" in picks[0]


def test_prepare_newsletter_picks_uses_real_multi_horizon_probs_when_present():
    df_with_horizons = pd.DataFrame(
        [
            {
                "Hisse": "THYAO",
                "ticker_code": "THYAO.IS",
                "Son Fiyat (TL)": 310.50,
                "_prob": 0.65,
                "_prob_5d": 0.592,
                "_prob_20d": 0.614,
                "Tahmin": "YUKARI 🚀",
            }
        ]
    )
    picks = daily_updater.prepare_newsletter_picks(df_with_horizons)
    assert len(picks) == 1
    assert picks[0]["prob_1d"] == 65.0
    assert picks[0]["prob_5d"] == 59.2
    assert picks[0]["prob_20d"] == 61.4
