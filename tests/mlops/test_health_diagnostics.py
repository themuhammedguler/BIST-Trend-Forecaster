"""Bileşen sağlık motoru, ControlCenter FastAPI uçları ve HMAC webhook testleri."""

from __future__ import annotations

import hashlib
import hmac
import json

from api import main as api_main
from scripts import notify_controlcenter
from src.core import config
from src.mlops import health_diagnostics


def test_collect_system_health_reports_all_core_components():
    """Tüm 7 çekirdek bileşen ControlCenter sözleşmesine uygun raporlanmalı."""
    report = health_diagnostics.collect_system_health(include_live_feed=False)
    assert report["status"] in {"ok", "degraded"}
    assert report["service"] == "bist-trend-forecaster"
    assert report["checked_at"]
    expected_components = {
        "xgb_primary_1d",
        "ensemble_3model",
        "multi_horizon_models",
        "market_dataset",
        "feature_pipeline",
        "audit_ledger",
        "concept_drift_14d",
    }
    assert expected_components.issubset(set(report["dependencies"].keys()))
    assert expected_components.issubset(set(report["components"].keys()))
    assert report["summary"]["total"] == len(report["components"])
    assert "health_ratio" in report["metrics"]
    assert "healthy_components" in report["metrics"]


def test_collect_system_health_detects_missing_primary_model(tmp_path, monkeypatch):
    """Birincil XGBoost modeli yoksa genel durum 'error' ve failing_components dolu olmalı."""
    monkeypatch.setattr(config, "MODEL_PATH", str(tmp_path / "missing_model.json"))
    report = health_diagnostics.collect_system_health(include_live_feed=False)
    assert report["status"] == "error"
    assert report["dependencies"]["xgb_primary_1d"] == "error"
    assert "xgb_primary_1d" in report["failing_components"]


def test_write_health_snapshot_creates_valid_json(tmp_path):
    """write_health_snapshot atomik ve geçerli JSON üretmeli."""
    out_file = tmp_path / "system_health.json"
    report = health_diagnostics.write_health_snapshot(
        output_path=str(out_file),
        include_live_feed=False,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["status"] == report["status"]
    assert loaded["dependencies"] == report["dependencies"]


def test_fastapi_health_observability_and_prometheus_endpoints():
    """ControlCenter /health, /api/v1/observability/summary ve /metrics uçları çalışmalı."""
    registered_paths = {getattr(r, "path", "") for r in api_main.app.routes}
    assert "/health" in registered_paths
    assert "/api/v1/observability/summary" in registered_paths
    assert "/metrics" in registered_paths

    # Taze önbellek ile çalıştır
    api_main._HEALTH_CACHE["report"] = None

    body = api_main.get_health(live_feed=False).model_dump()
    assert body["status"] in {"ok", "degraded"}
    assert body["model_loaded"] is True
    assert "xgb_primary_1d" in body["dependencies"]
    assert "ensemble_3model" in body["dependencies"]
    assert "market_dataset" in body["components"]

    summary = api_main.get_observability_summary(live_feed=False).model_dump()
    assert summary["service"] == "bist-trend-forecaster"
    assert "summary" in summary
    assert "metrics" in summary
    assert "inference_counters" in summary
    assert "dependencies" in summary

    metrics_text = api_main.get_prometheus_metrics()
    assert "bist_system_health_status" in metrics_text
    assert 'bist_component_health{component="xgb_primary_1d"}' in metrics_text
    assert 'bist_component_health{component="ensemble_3model"}' in metrics_text


def test_notify_controlcenter_hmac_and_payload_contract(tmp_path):
    """HMAC-SHA256 imzası ve webhook gövdesi ControlCenter kontratına birebir uymalı."""
    snap = tmp_path / "system_health.json"
    health_diagnostics.write_health_snapshot(output_path=str(snap), include_live_feed=False)

    metrics = notify_controlcenter.load_health_metrics(str(snap))
    assert metrics["health_status"] in {"ok", "degraded"}
    assert "xgb_primary_1d" in metrics["dependencies"]

    payload = notify_controlcenter.build_payload(
        project_id="bist-trend-forecaster",
        workflow="daily_forecast.yml",
        conclusion="success",
        heartbeat_id="bist-daily-forecast-cron",
        run_id="12345",
        branch="main",
        repo="themuhammedguler/BIST-Trend-Forecaster",
        metrics=metrics,
    )
    assert payload["project_id"] == "bist-trend-forecaster"
    assert payload["heartbeat_id"] == "bist-daily-forecast-cron"
    assert payload["html_url"].endswith("/actions/runs/12345")

    secret = "test_hmac_secret_key"
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sig = notify_controlcenter.compute_signature(raw, secret)
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    assert sig == expected
