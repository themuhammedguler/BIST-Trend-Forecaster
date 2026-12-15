# api/main.py
"""BIST-Trend-Forecaster Bağımsız FastAPI Çıkarım ve MLOps Telemetri Servisi (v4.0).

Model çıkarımını Streamlit arayüzünden ayırarak REST / OpenAPI (Swagger) ve
Prometheus metrikleri sunar:
  - GET /health          : Model, ensemble ve veri sağlığı
  - GET /predict/{ticker}: 1G + 3-Model Ensemble + 5G/20G çoklu vade tahmini
  - GET /drift           : Güncel PSI özellik sapması + 14G Kavram Kayması
  - GET /metrics         : Prometheus uyumlu metin metrikleri
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from api.schemas import DriftResponse, HealthResponse, PredictionResponse
from src import (
    config,
    drift,
    ensemble,
    features,
    model_metadata,
    multi_horizon,
    tracker,
)

app = FastAPI(
    title="BIST-Trend-Forecaster Inference API",
    description="BIST 30 Çoklu-Model (XGBoost + LightGBM + CatBoost) Çıkarım ve MLOps Servisi",
    version="4.0.0",
)

_METRICS_STATE: dict[str, int] = {
    "predictions_total": 0,
    "prediction_errors_total": 0,
}


@lru_cache(maxsize=1)
def _load_primary_model() -> xgb.XGBClassifier | None:
    if not os.path.exists(config.MODEL_PATH):
        return None
    m = xgb.XGBClassifier()
    m.load_model(config.MODEL_PATH)
    return m


@lru_cache(maxsize=1)
def _load_ensemble() -> ensemble.EnsemblePredictor | None:
    primary = _load_primary_model()
    return ensemble.load_ensemble_predictor(xgb_model=primary)


@lru_cache(maxsize=1)
def _load_horizon_models() -> dict[str, Any]:
    models_dir = os.path.dirname(config.MODEL_PATH)
    out: dict[str, Any] = {}
    for key, fname in (("5d", "xgb_5d_model.json"), ("20d", "xgb_20d_model.json")):
        fpath = os.path.join(models_dir, fname)
        if os.path.exists(fpath):
            try:
                m = xgb.XGBClassifier()
                m.load_model(fpath)
                out[key] = m
            except Exception:
                continue
    return out


def _load_dataset() -> pd.DataFrame:
    if not os.path.exists(config.DATA_PATH):
        raise HTTPException(status_code=503, detail="Tarihsel piyasa veri seti bulunamadı.")
    return pd.read_csv(config.DATA_PATH)


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".IS", "")


def _classify_signal(prob_up: float) -> tuple[str, str]:
    if prob_up >= config.PROB_THRESHOLD_HIGH:
        band = "Yüksek Güven" if prob_up >= 0.58 else "Orta Güven"
        return "Yükseliş", band
    if prob_up <= config.PROB_THRESHOLD_LOW:
        band = "Yüksek Güven" if prob_up <= 0.42 else "Orta Güven"
        return "Düşüş", band
    return "Nötr", "Belirsiz Bant"


@app.get("/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    """Servis, birincil model ve 3-model Ensemble sağlık durumunu döndürür."""
    primary = _load_primary_model()
    ens = _load_ensemble()
    meta = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
    return HealthResponse(
        status="ok" if primary is not None else "degraded",
        model_loaded=primary is not None,
        ensemble_models=sorted(ens.models.keys()) if ens is not None else [],
        model_version=str(meta.get("version", "1.0")),
        data_cutoff_date=meta.get("data_cutoff_date"),
        feature_count=len(meta.get("features") or config.FEATURES),
        test_accuracy=meta.get("test_accuracy"),
    )


@app.get("/predict/{ticker}", response_model=PredictionResponse, tags=["Inference"])
def predict_ticker(ticker: str) -> PredictionResponse:
    """Verilen BIST 30 hissesi için 1G + 3-Model Ensemble + 5G/20G tahmin döndürür."""
    norm = _normalize_ticker(ticker)
    primary = _load_primary_model()
    if primary is None:
        _METRICS_STATE["prediction_errors_total"] += 1
        raise HTTPException(status_code=503, detail="Birincil tahmin modeli yüklü değil.")

    raw_df = _load_dataset()
    macro_tickers = {"XU100", "USDTRY", "XU100.IS", "USDTRY=X"}
    ticker_norm_series = (
        raw_df["ticker"].astype(str).str.upper().str.replace(".IS", "", regex=False)
    )
    ticker_df = raw_df[ticker_norm_series == norm].copy()
    if ticker_df.empty:
        _METRICS_STATE["prediction_errors_total"] += 1
        raise HTTPException(
            status_code=404,
            detail=f"'{norm}' hissesi BIST 30 veri setinde bulunamadı.",
        )

    macro_df = raw_df[raw_df["ticker"].isin(macro_tickers)].copy()
    processed = features.add_features(
        ticker_df,
        macro_df=macro_df if not macro_df.empty else None,
        drop_incomplete_target=False,
    )
    if processed.empty:
        _METRICS_STATE["prediction_errors_total"] += 1
        raise HTTPException(status_code=422, detail=f"'{norm}' için yeterli öznitelik üretilemedi.")

    latest = processed.iloc[[-1]]
    X_pred = features.align_model_features(primary, latest)
    prob_up = float(primary.predict_proba(X_pred)[0, 1])
    signal, band = _classify_signal(prob_up)

    votes: dict[str, float] = {}
    ens = _load_ensemble()
    if ens is not None:
        raw_votes = ens.predict_model_votes(latest)
        votes = {k: round(float(v), 4) for k, v in raw_votes.items()}

    horizons: dict[str, float] = {"1d": round(prob_up, 4)}
    for h_key, h_model in _load_horizon_models().items():
        try:
            X_h = features.align_model_features(h_model, latest)
            horizons[h_key] = round(float(h_model.predict_proba(X_h)[0, 1]), 4)
        except Exception:
            continue
    # Eksik vade varsa çoklu-vade kestiricisiyle uyumlu tut
    if "5d" not in horizons or "20d" not in horizons:
        fallback_h = multi_horizon.predict_multi_horizon(primary, latest)
        for item in fallback_h:
            key = "5d" if item.horizon_days == 5 else ("20d" if item.horizon_days == 20 else "")
            if key and key not in horizons:
                horizons[key] = round(float(item.prob_up), 4)

    meta = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
    _METRICS_STATE["predictions_total"] += 1

    return PredictionResponse(
        ticker=norm,
        as_of_date=pd.to_datetime(latest["Date"].iloc[0]).strftime("%Y-%m-%d"),
        last_close=round(float(latest["close"].iloc[0]), 2),
        signal=signal,
        probability_up=round(prob_up, 4),
        confidence_band=band,
        ensemble_votes=votes,
        horizons=horizons,
        model_version=str(meta.get("version", "1.0")),
    )


@app.get("/drift", response_model=DriftResponse, tags=["Monitoring"])
def get_drift_status() -> DriftResponse:
    """Güncel PSI öznitelik sapması ve son 14 günlük Kavram Kayması durumunu döndürür."""
    raw_df = _load_dataset()
    feat_df = features.add_features(raw_df, drop_incomplete_target=False)
    _, summary = drift.compute_series_drift_by_split(feat_df, recent_rows=60)
    preds = tracker.load_predictions()
    cd = drift.evaluate_concept_drift(preds, raw_df, window_days=14, min_samples=10)
    return DriftResponse(
        feature_drift_status=str(summary["overall_status"]),
        max_psi=round(float(summary["max_psi"]), 4),
        mean_psi=round(float(summary["mean_psi"]), 4),
        critical_features=list(summary["critical_features"]),
        concept_drift_status=str(cd["status"]),
        concept_drift_hit_rate_14d=cd["hit_rate_1d_pct"],
        concept_drift_samples=int(cd["sample_count"]),
        needs_retraining=bool(cd["needs_retraining"]),
    )


@app.get("/metrics", response_class=PlainTextResponse, tags=["Monitoring"])
def get_prometheus_metrics() -> str:
    """Prometheus uyumlu metin formatında çıkarım ve model metriklerini sunar."""
    meta = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
    acc = float(meta.get("test_accuracy") or 0.0)
    roc = float((meta.get("metrics") or {}).get("roc_auc") or 0.0)
    preds = tracker.load_predictions()
    cd_hit = -1.0
    cd_retrain = 0
    if os.path.exists(config.DATA_PATH) and preds:
        try:
            cd = drift.evaluate_concept_drift(
                preds, pd.read_csv(config.DATA_PATH), window_days=14, min_samples=10
            )
            if cd["hit_rate_1d_pct"] is not None:
                cd_hit = float(cd["hit_rate_1d_pct"])
            cd_retrain = 1 if cd["needs_retraining"] else 0
        except Exception:
            pass

    lines = [
        "# HELP bist_predictions_total Total predictions served by the FastAPI inference service.",
        "# TYPE bist_predictions_total counter",
        f"bist_predictions_total {_METRICS_STATE['predictions_total']}",
        "# HELP bist_prediction_errors_total Total failed prediction requests.",
        "# TYPE bist_prediction_errors_total counter",
        f"bist_prediction_errors_total {_METRICS_STATE['prediction_errors_total']}",
        "# HELP bist_model_test_accuracy Out-of-sample test accuracy of active Champion model.",
        "# TYPE bist_model_test_accuracy gauge",
        f"bist_model_test_accuracy {acc:.4f}",
        "# HELP bist_model_roc_auc Out-of-sample ROC-AUC of active Champion model.",
        "# TYPE bist_model_roc_auc gauge",
        f"bist_model_roc_auc {roc:.4f}",
        "# HELP bist_concept_drift_hit_rate_14d Realized 14-day 1D hit rate pct (-1 if N/A).",
        "# TYPE bist_concept_drift_hit_rate_14d gauge",
        f"bist_concept_drift_hit_rate_14d {cd_hit:.2f}",
        "# HELP bist_concept_drift_needs_retraining 1 if 14d realized hit rate < 45% else 0.",
        "# TYPE bist_concept_drift_needs_retraining gauge",
        f"bist_concept_drift_needs_retraining {cd_retrain}",
    ]
    return "\n".join(lines) + "\n"
