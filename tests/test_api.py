# tests/test_api.py
"""Bağımsız FastAPI çıkarım ve MLOps telemetri servisi (api/main.py) birim testleri."""

import pytest
from fastapi import HTTPException

from api import main as api_main


def test_api_health_endpoint_returns_live_model_info():
    api_main._load_primary_model.cache_clear()
    api_main._load_ensemble.cache_clear()

    health = api_main.get_health()
    assert health.status == "ok"
    assert health.model_loaded is True
    assert health.feature_count == 24
    assert "xgboost" in health.ensemble_models
    assert health.test_accuracy is not None and health.test_accuracy > 0.50


def test_api_predict_ticker_returns_ensemble_and_horizons():
    api_main._load_primary_model.cache_clear()
    api_main._load_ensemble.cache_clear()
    api_main._load_horizon_models.cache_clear()

    before = api_main._METRICS_STATE["predictions_total"]
    resp = api_main.predict_ticker("thyao.is")

    assert resp.ticker == "THYAO"
    assert resp.last_close > 0.0
    assert 0.0 <= resp.probability_up <= 1.0
    assert resp.signal in {"Yükseliş", "Düşüş", "Nötr"}
    assert "xgboost" in resp.ensemble_votes
    assert "ensemble" in resp.ensemble_votes
    assert {"1d", "5d", "20d"} <= set(resp.horizons.keys())
    assert api_main._METRICS_STATE["predictions_total"] == before + 1


def test_api_predict_unknown_ticker_raises_404():
    with pytest.raises(HTTPException) as exc_info:
        api_main.predict_ticker("OLMAYAN_HISSE")
    assert exc_info.value.status_code == 404


def test_api_drift_and_prometheus_metrics_endpoints():
    drift_resp = api_main.get_drift_status()
    assert drift_resp.max_psi >= 0.0
    assert drift_resp.mean_psi >= 0.0
    assert isinstance(drift_resp.needs_retraining, bool)

    prom_text = api_main.get_prometheus_metrics()
    assert "bist_predictions_total" in prom_text
    assert "bist_model_test_accuracy" in prom_text
    assert "bist_model_roc_auc" in prom_text
    assert "bist_concept_drift_needs_retraining" in prom_text
    assert "TYPE bist_predictions_total counter" in prom_text


def test_api_verify_api_key_enforces_when_configured(monkeypatch):
    """BIST_API_KEY tanımlıysa geçersiz veya eksik anahtar 401 fırlatmalı."""
    monkeypatch.setenv("BIST_API_KEY", "secret-quant-key")
    with pytest.raises(HTTPException) as exc_missing:
        api_main.verify_api_key(x_api_key=None, authorization=None)
    assert exc_missing.value.status_code == 401

    with pytest.raises(HTTPException) as exc_wrong:
        api_main.verify_api_key(x_api_key="wrong", authorization=None)
    assert exc_wrong.value.status_code == 401

    # Hem X-API-Key hem Bearer geçerli kabul edilmeli
    api_main.verify_api_key(x_api_key="secret-quant-key", authorization=None)
    api_main.verify_api_key(x_api_key=None, authorization="Bearer secret-quant-key")
