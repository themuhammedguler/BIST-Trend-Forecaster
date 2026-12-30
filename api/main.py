# api/main.py
"""BIST-Trend-Forecaster Bağımsız FastAPI Çıkarım ve MLOps Telemetri Servisi (v4.0).

Model çıkarımını Streamlit arayüzünden ayırarak REST / OpenAPI (Swagger) ve
Prometheus metrikleri sunar:
  - GET /health                       : Bileşen bazlı sağlık durumu (ControlCenter uyumlu)
  - GET /api/v1/observability/summary : Ayrıntılı bileşen & telemetri özeti
  - GET /predict/{ticker}             : 1G + 3-Model Ensemble + 5G/20G (?live=true opsiyonlu)
  - GET /drift                        : Güncel PSI özellik sapması + 14G Kavram Kayması
  - GET /metrics                      : Prometheus uyumlu metin metrikleri
"""

from __future__ import annotations

import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

import pandas as pd
import xgboost as xgb
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    ComponentHealth,
    DriftResponse,
    HealthResponse,
    ObservabilitySummaryResponse,
    PredictionResponse,
)
from api.spa_routes import router as spa_router
from src.core import config
from src.data import features, live_data, live_market


def _load_dotenv_once() -> None:
    """Yerel .env dosyasındaki değişkenleri mevcut ortamı ezmeden yükler."""
    env_path = os.path.join(config.BASE_DIR, ".env")
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = v.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except OSError:
        pass


_load_dotenv_once()
from src.mlops import drift, health_diagnostics, tracker  # noqa: E402
from src.modeling import cross_sectional, ensemble, multi_horizon  # noqa: E402
from src.modeling import metadata as model_metadata  # noqa: E402

logger = logging.getLogger(__name__)

_METRICS_STATE: dict[str, int] = {
    "predictions_total": 0,
    "prediction_errors_total": 0,
}

_HEALTH_CACHE: dict[str, Any] = {"ts": 0.0, "live_feed": False, "report": None}
_HEALTH_CACHE_TTL_SEC = 30.0

_DATASET_CACHE: dict[str, Any] = {"path": "", "mtime": 0.0, "df": None}
_DRIFT_CACHE: dict[str, Any] = {"ts": 0.0, "summary": None, "cd": None}
_DRIFT_CACHE_TTL_SEC = 60.0


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    """`BIST_API_KEY` ortam değişkeni tanımlıysa istekleri Bearer veya X-API-Key ile doğrular."""
    expected = os.getenv("BIST_API_KEY", "").strip()
    if not expected:
        return
    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Geçersiz veya eksik API anahtarı.")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Servis açılışında veri setini ve modelleri belleğe önceden ısıtır."""
    import threading

    from api import spa_routes

    try:
        _load_dataset()
        _load_primary_model()
        _load_ensemble()
        _load_horizon_models()
        _load_scanner_model()
        threading.Thread(target=spa_routes._prewarm_heavy_caches, daemon=True).start()
    except Exception as exc:
        logger.warning("Başlangıç model ön-ısıtması tamamlanamadı: %s", exc)
    yield


app = FastAPI(
    title="BIST-Trend-Forecaster Inference API",
    description="BIST 100 Çoklu-Model (XGBoost + LightGBM + CatBoost) Çıkarım ve MLOps Servisi",
    version="4.0.0",
    lifespan=_lifespan,
)

_raw_origins = os.getenv("BIST_CORS_ORIGINS", "").strip()
_cors_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
if os.getenv("BIST_DEV_CORS", "").strip() == "1":
    for dev_origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        if dev_origin not in _cors_origins:
            _cors_origins.append(dev_origin)
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "X-API-Key", "X-Admin-Key", "Content-Type"],
    )

app.include_router(spa_router)


@app.get("/favicon.ico", include_in_schema=False)
def get_favicon() -> FileResponse:
    """Tarayıcı sekmesi için marka favicon.ico dosyasını sunar."""
    for candidate in (
        os.path.join(config.BASE_DIR, "web", "public", "favicon.ico"),
        os.path.join(config.BASE_DIR, "assets", "favicon.ico"),
    ):
        if os.path.exists(candidate):
            return FileResponse(candidate, media_type="image/x-icon")
    raise HTTPException(status_code=404, detail="favicon.ico bulunamadı.")


@app.get("/brand/avatar.png", include_in_schema=False)
def get_brand_avatar() -> FileResponse:
    """Marka avatar logosunu PNG olarak sunar."""
    for candidate in (
        os.path.join(config.BASE_DIR, "assets", "avatar.png"),
        os.path.join(config.BASE_DIR, "web", "public", "avatar.png"),
        os.path.join(config.BASE_DIR, "assets", "logo.png"),
    ):
        if os.path.exists(candidate):
            return FileResponse(candidate, media_type="image/png")
    raise HTTPException(status_code=404, detail="Marka logosu bulunamadı.")


def _get_cached_health(include_live_feed: bool = False) -> dict[str, Any]:
    """ControlCenter /health yoklamalarını <200ms tutmak için kısa TTL önbellek."""
    now = time.monotonic()
    cached = _HEALTH_CACHE["report"]
    if (
        cached is not None
        and (now - float(_HEALTH_CACHE["ts"])) < _HEALTH_CACHE_TTL_SEC
        and (_HEALTH_CACHE["live_feed"] or not include_live_feed)
    ):
        return cached
    report = health_diagnostics.collect_system_health(include_live_feed=include_live_feed)
    _HEALTH_CACHE["ts"] = now
    _HEALTH_CACHE["live_feed"] = include_live_feed
    _HEALTH_CACHE["report"] = report
    return report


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
def _load_scanner_model():
    return cross_sectional.load_cross_sectional_model()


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
            except Exception as exc:
                logger.warning("Çoklu vade modeli yüklenemedi (%s): %s", fpath, exc)
    return out


def _load_dataset() -> pd.DataFrame:
    """Tarihsel CSV veri setini mtime değişmedikçe bellekten sunar."""
    from src.data import ingestion

    path = config.DATA_PATH
    if not os.path.exists(path):
        raise HTTPException(status_code=503, detail="Tarihsel piyasa veri seti bulunamadı.")
    mtime = ingestion.dataset_mtime(path)
    if (
        _DATASET_CACHE["df"] is not None
        and _DATASET_CACHE["path"] == path
        and _DATASET_CACHE["mtime"] == mtime
    ):
        return _DATASET_CACHE["df"]
    df = ingestion.load_dataset(path)
    _DATASET_CACHE["path"] = path
    _DATASET_CACHE["mtime"] = mtime
    _DATASET_CACHE["df"] = df
    return df


def _get_cached_drift_and_concept() -> tuple[dict[str, Any], dict[str, Any]]:
    """PSI ve 14G Kavram Kayması hesabını 60 sn önbellekte tutar."""
    now = time.monotonic()
    if (
        _DRIFT_CACHE["summary"] is not None
        and _DRIFT_CACHE["cd"] is not None
        and (now - float(_DRIFT_CACHE["ts"])) < _DRIFT_CACHE_TTL_SEC
    ):
        return _DRIFT_CACHE["summary"], _DRIFT_CACHE["cd"]
    raw_df = _load_dataset()
    feat_df = features.add_features(raw_df, drop_incomplete_target=False)
    _, summary = drift.compute_series_drift_by_split(feat_df, recent_rows=60)
    preds = tracker.load_predictions()
    cd = drift.evaluate_concept_drift(preds, raw_df, window_days=14, min_samples=10)
    _DRIFT_CACHE["ts"] = now
    _DRIFT_CACHE["summary"] = summary
    _DRIFT_CACHE["cd"] = cd
    return summary, cd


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
def get_health(live_feed: bool = False) -> HealthResponse:
    """ControlCenter uyumlu servis, model, veri ve bileşen bazlı sağlık durumunu döndürür."""
    report = _get_cached_health(include_live_feed=live_feed)
    primary_details = report["components"].get("xgb_primary_1d", {}).get("details", {})
    ensemble_details = report["components"].get("ensemble_3model", {}).get("details", {})
    primary_ok = report["dependencies"].get("xgb_primary_1d") != "error"
    return HealthResponse(
        status=str(report["status"]),
        version=str(report["version"]),
        checked_at=str(report["checked_at"]),
        model_loaded=primary_ok,
        ensemble_models=list(ensemble_details.get("loaded_models") or []),
        model_version=str(primary_details.get("version", "1.0")),
        data_cutoff_date=report.get("data_cutoff_date"),
        feature_count=int(primary_details.get("feature_count") or len(config.FEATURES)),
        test_accuracy=primary_details.get("test_accuracy"),
        dependencies=dict(report["dependencies"]),
        failing_components=list(report["failing_components"]),
        degraded_components=list(report["degraded_components"]),
        components={name: ComponentHealth(**comp) for name, comp in report["components"].items()},
    )


@app.get(
    "/api/v1/observability/summary",
    response_model=ObservabilitySummaryResponse,
    tags=["Monitoring"],
    dependencies=[Depends(verify_api_key)],
)
def get_observability_summary(live_feed: bool = False) -> ObservabilitySummaryResponse:
    """ControlCenter `metrics_url` sözleşmesine uygun ayrıntılı bileşen & telemetri özeti."""
    report = _get_cached_health(include_live_feed=live_feed)
    total_preds = _METRICS_STATE["predictions_total"]
    err_preds = _METRICS_STATE["prediction_errors_total"]
    err_rate = round(err_preds / total_preds, 4) if total_preds > 0 else 0.0
    return ObservabilitySummaryResponse(
        status=str(report["status"]),
        service=str(report["service"]),
        version=str(report["version"]),
        checked_at=str(report["checked_at"]),
        total_latency_ms=float(report["total_latency_ms"]),
        dependencies=dict(report["dependencies"]),
        failing_components=list(report["failing_components"]),
        degraded_components=list(report["degraded_components"]),
        summary=dict(report["summary"]),
        metrics=dict(report["metrics"]),
        inference_counters={
            "predictions_total": float(total_preds),
            "prediction_errors_total": float(err_preds),
            "error_rate": err_rate,
        },
        components={name: ComponentHealth(**comp) for name, comp in report["components"].items()},
    )


@app.get(
    "/predict/{ticker}",
    response_model=PredictionResponse,
    tags=["Inference"],
    dependencies=[Depends(verify_api_key)],
)
def predict_ticker(ticker: str, live: bool = False) -> PredictionResponse:
    """Verilen BIST 100 hissesi için 1G + 3-Model Ensemble + 5G/20G tahmin döndürür."""
    norm = _normalize_ticker(ticker)
    primary = _load_primary_model()
    if primary is None:
        _METRICS_STATE["prediction_errors_total"] += 1
        raise HTTPException(status_code=503, detail="Birincil tahmin modeli yüklü değil.")

    processed: pd.DataFrame | None = None
    if live:
        try:
            macro_df = live_data.fetch_macro_frame()
            proc_live, full_live = live_data.fetch_live_frame(f"{norm}.IS", macro_data=macro_df)
            live_q = live_market.fetch_live_quotes([f"{norm}.IS"]).get(norm)
            if live_q is not None and live_market.is_live_frame_recent(full_live):
                proc_live, _ = live_market.apply_live_quote_to_frames(
                    proc_live, full_live, live_q, macro_data=macro_df
                )
            processed = proc_live
        except Exception as exc:
            logger.warning(
                "Canlı veri çekimi başarısız (%s), CSV yedeğine düşülüyor: %s", norm, exc
            )

    if processed is None:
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
                detail=f"'{norm}' hissesi BIST 100 veri setinde bulunamadı.",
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

    votes: dict[str, float] = {}
    ens = _load_ensemble()
    if ens is not None:
        raw_votes = ens.predict_model_votes(latest)
        votes = {k: round(float(v), 4) for k, v in raw_votes.items()}

    signal, band = _classify_signal(prob_up)

    horizons: dict[str, float] = {"1d": round(prob_up, 4)}
    for h_key, h_model in _load_horizon_models().items():
        try:
            X_h = features.align_model_features(h_model, latest)
            horizons[h_key] = round(float(h_model.predict_proba(X_h)[0, 1]), 4)
        except Exception as exc:
            logger.warning("Çoklu vade çıkarım hatası (%s/%s): %s", norm, h_key, exc)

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


@app.get(
    "/drift",
    response_model=DriftResponse,
    tags=["Monitoring"],
    dependencies=[Depends(verify_api_key)],
)
def get_drift_status() -> DriftResponse:
    """Güncel PSI öznitelik sapması ve son 14 günlük Kavram Kayması durumunu döndürür."""
    summary, cd = _get_cached_drift_and_concept()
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
    report = _get_cached_health(include_live_feed=False)
    cd_details = report["components"].get("concept_drift_14d", {}).get("details", {})
    raw_hit = cd_details.get("hit_rate_1d_pct")
    cd_hit = float(raw_hit) if isinstance(raw_hit, (int, float)) else -1.0
    cd_retrain = 1 if cd_details.get("needs_retraining") else 0
    overall_gauge = health_diagnostics.component_status_to_gauge(str(report["status"]))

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
        "# HELP bist_system_health_status Overall service health (1=ok, 0.5=degraded, 0=error).",
        "# TYPE bist_system_health_status gauge",
        f"bist_system_health_status {overall_gauge:.1f}",
        "# HELP bist_component_health Per-subsystem health (1=ok, 0.5=degraded, 0=error).",
        "# TYPE bist_component_health gauge",
    ]
    for comp_name, comp_status in sorted(report["dependencies"].items()):
        gauge_val = health_diagnostics.component_status_to_gauge(comp_status)
        lines.append(f'bist_component_health{{component="{comp_name}"}} {gauge_val:.1f}')
    return "\n".join(lines) + "\n"


_WEB_DIST_DIR = os.path.join(config.BASE_DIR, "web", "dist")
_WEB_ASSETS_DIR = os.path.join(_WEB_DIST_DIR, "assets")
if os.path.isdir(_WEB_ASSETS_DIR):
    app.mount("/assets", StaticFiles(directory=_WEB_ASSETS_DIR), name="web-assets")

_RESERVED_PREFIXES = (
    "api/",
    "health",
    "predict/",
    "drift",
    "metrics",
    "docs",
    "redoc",
    "openapi.json",
    "favicon.ico",
    "brand/",
)


@app.get("/{full_path:path}", include_in_schema=False)
def serve_react_spa(full_path: str) -> FileResponse:
    """Derlenmiş React 19 SPA statik dosyalarını ve istemci rotalarını sunar."""
    if any(full_path == p.rstrip("/") or full_path.startswith(p) for p in _RESERVED_PREFIXES):
        raise HTTPException(status_code=404, detail="Kaynak bulunamadı.")
    if not os.path.isdir(_WEB_DIST_DIR):
        raise HTTPException(
            status_code=404,
            detail="React SPA henüz derlenmedi (`cd web && npm run build`).",
        )
    candidate = os.path.normpath(os.path.join(_WEB_DIST_DIR, full_path))
    if (
        full_path
        and candidate.startswith(os.path.normpath(_WEB_DIST_DIR))
        and os.path.isfile(candidate)
    ):
        return FileResponse(candidate)
    index_html = os.path.join(_WEB_DIST_DIR, "index.html")
    if os.path.isfile(index_html):
        return FileResponse(index_html)
    raise HTTPException(status_code=404, detail="SPA index.html bulunamadı.")
