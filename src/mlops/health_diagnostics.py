# src/mlops/health_diagnostics.py
"""BIST-Trend-Forecaster Bileşen Bazlı Sağlık ve Öz-Teşhis Motoru (ControlCenter Uyumlu).

Uygulamanın hangi alt sistemlerinin çalıştığını, hangilerinin bozulduğunu veya
bayatladığını (stale) tek bir standart JSON sözleşmesinde toplar:

  - FastAPI `/health` ve `/api/v1/observability/summary` uçları için canlı teşhis
  - `data/system_health.json` anlık görüntüsü (GitHub `github_json_artifact` probe'u için)
  - ControlCenter HMAC-SHA256 webhook bildirimleri için kompakt özet metrikleri

Kontrol edilen alt sistemler:
  1. xgb_primary_1d      : Birincil XGBoost 1G modeli, metadata & 1 satır smoke çıkarım
  2. ensemble_3model     : 3-Model Topluluk (XGBoost + LightGBM + CatBoost) yükleme & oy kontrolü
  3. multi_horizon_models: 5G (1H) ve 20G (1A) çoklu vade modelleri
  4. market_dataset      : data/bist100/*.csv bütünlüğü, BIST 100 + makro kapsamı
  5. feature_pipeline    : 24 öznitelik üretim hattı duman testi (NaN / şema kontrolü)
  6. audit_ledger        : data/prediction_audit.json bütünlüğü & son kayıt güncelliği
  7. concept_drift_14d   : Son 14 günlük gerçekleşen isabet oranı & yeniden eğitim ihtiyacı
  8. external_market_feed: (İsteğe bağlı `--check-live-feed`) canlı yfinance erişim testi
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src.core import config
from src.data import features
from src.mlops import drift, tracker
from src.modeling import ensemble
from src.modeling import metadata as model_metadata

SERVICE_VERSION = "4.0.0"
HEALTH_SNAPSHOT_PATH = os.path.join(os.path.dirname(config.DATA_PATH), "system_health.json")

_STATUS_RANK = {"ok": 0, "degraded": 1, "error": 2}
_STATUS_TO_GAUGE = {"ok": 1.0, "degraded": 0.5, "error": 0.0}

# Kritik bileşenler hata verdiğinde genel durum 'error' olur;
# yardımcı bileşenler hata verdiğinde genel durum 'degraded' olur.
_CRITICAL_COMPONENTS = {
    "xgb_primary_1d",
    "market_dataset",
    "feature_pipeline",
}


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_utc(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _component_result(
    status: str,
    message: str,
    start_ts: float,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "latency_ms": round((time.perf_counter() - start_ts) * 1000, 1),
        "message": message,
        "details": details or {},
    }


def _check_primary_model() -> tuple[dict[str, Any], xgb.XGBClassifier | None, dict[str, Any]]:
    t0 = time.perf_counter()
    if not os.path.exists(config.MODEL_PATH):
        return (
            _component_result("error", f"Model dosyası eksik: {config.MODEL_PATH}", t0),
            None,
            {},
        )
    try:
        model = xgb.XGBClassifier()
        model.load_model(config.MODEL_PATH)
        meta = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
        n_features = getattr(model, "n_features_in_", len(config.FEATURES))
        expected_features = len(meta.get("features") or config.FEATURES)

        # 1 satırlık sentetik duman testi (hızlı < 5ms)
        sample_cols = list(meta.get("features") or config.FEATURES)
        smoke_df = pd.DataFrame([np.zeros(len(sample_cols), dtype=float)], columns=sample_cols)
        X_smoke = features.align_model_features(model, smoke_df)
        prob = float(model.predict_proba(X_smoke)[0, 1])
        if not (0.0 <= prob <= 1.0):
            return (
                _component_result("error", f"Geçersiz olasılık çıktısı: {prob}", t0),
                model,
                meta,
            )

        status = "ok"
        msg = (
            f"XGBoost 1G yüklü ({n_features} öznitelik, "
            f"test_acc={meta.get('test_accuracy', 'N/A')})"
        )
        if not meta:
            status = "degraded"
            msg = "XGBoost 1G yüklü ancak metadata dosyası eksik"
        elif n_features != expected_features:
            status = "degraded"
            msg = f"Öznitelik sayısı uyuşmuyor (model={n_features}, meta={expected_features})"

        return (
            _component_result(
                status,
                msg,
                t0,
                {
                    "version": str(meta.get("version", "1.0")),
                    "feature_count": int(n_features),
                    "test_accuracy": meta.get("test_accuracy"),
                    "roc_auc": (meta.get("metrics") or {}).get("roc_auc"),
                    "data_cutoff_date": meta.get("data_cutoff_date"),
                    "trained_at": meta.get("trained_at"),
                },
            ),
            model,
            meta,
        )
    except Exception as exc:
        return (
            _component_result("error", f"XGBoost yükleme/çıkarım hatası: {exc}", t0),
            None,
            {},
        )


def _check_ensemble(primary_model: xgb.XGBClassifier | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        ens = ensemble.load_ensemble_predictor(xgb_model=primary_model)
        if ens is None or not ens.models:
            return _component_result("error", "Hiçbir topluluk (ensemble) modeli yüklenemedi", t0)

        loaded = sorted(ens.models.keys())
        expected = ["catboost", "lightgbm", "xgboost"]
        missing = [m for m in expected if m not in loaded]

        # Sentetik oy testi
        smoke_df = pd.DataFrame(
            [np.zeros(len(config.FEATURES), dtype=float)], columns=list(config.FEATURES)
        )
        votes = ens.predict_model_votes(smoke_df)
        if not votes or any(not (0.0 <= float(v) <= 1.0) for v in votes.values()):
            return _component_result(
                "error",
                "Ensemble tahmin oyları geçersiz aralıkta",
                t0,
                {"loaded_models": loaded},
            )

        if missing:
            return _component_result(
                "degraded",
                f"Kısmi ensemble aktif ({len(loaded)}/3): eksik={', '.join(missing)}",
                t0,
                {"loaded_models": loaded, "missing_models": missing},
            )

        return _component_result(
            "ok",
            f"3-Model Ensemble aktif ({', '.join(loaded)})",
            t0,
            {"loaded_models": loaded, "weights": ens.weights},
        )
    except Exception as exc:
        return _component_result("error", f"Ensemble kontrol hatası: {exc}", t0)


def _check_multi_horizon() -> dict[str, Any]:
    t0 = time.perf_counter()
    models_dir = os.path.dirname(config.MODEL_PATH)
    loaded: list[str] = []
    missing: list[str] = []
    for key, fname in (("5d", "xgb_5d_model.json"), ("20d", "xgb_20d_model.json")):
        fpath = os.path.join(models_dir, fname)
        if not os.path.exists(fpath):
            missing.append(key)
            continue
        try:
            m = xgb.XGBClassifier()
            m.load_model(fpath)
            loaded.append(key)
        except Exception:
            missing.append(key)

    if not loaded:
        return _component_result(
            "degraded",
            "5G ve 20G çoklu vade modelleri eksik (istatistiksel fallback devrede)",
            t0,
            {"loaded": loaded, "missing": missing},
        )
    if missing:
        return _component_result(
            "degraded",
            f"Eksik çoklu vade modeli: {', '.join(missing)}",
            t0,
            {"loaded": loaded, "missing": missing},
        )
    return _component_result(
        "ok",
        "Çoklu vade modelleri (5G, 20G) yüklü ve hazır",
        t0,
        {"loaded": loaded},
    )


def _check_market_dataset() -> tuple[dict[str, Any], pd.DataFrame | None]:
    t0 = time.perf_counter()
    if not os.path.exists(config.DATA_PATH):
        return (
            _component_result("error", f"Piyasa veri seti bulunamadı: {config.DATA_PATH}", t0),
            None,
        )
    try:
        from src.data import ingestion

        df = ingestion.load_dataset(config.DATA_PATH)
        if df.empty:
            return _component_result("error", "Piyasa veri seti boş", t0), df

        required_cols = {"Date", "open", "high", "low", "close", "volume", "ticker"}
        missing_cols = sorted(required_cols - set(df.columns))
        if missing_cols:
            return (
                _component_result(
                    "error",
                    f"Veri setinde eksik sütunlar: {', '.join(missing_cols)}",
                    t0,
                ),
                df,
            )

        tickers = {str(t).upper().replace(".IS", "") for t in df["ticker"].dropna().unique()}
        expected_bist = {t.upper().replace(".IS", "") for t in config.TICKERS}
        covered_bist = len(expected_bist.intersection(tickers))
        has_xu100 = "XU100" in tickers
        has_usdtry = "USDTRY=X" in tickers or "USDTRY" in tickers

        dates = pd.to_datetime(df["Date"], errors="coerce").dropna()
        latest_date = dates.max().strftime("%Y-%m-%d") if not dates.empty else None

        details = {
            "row_count": int(len(df)),
            "bist100_covered": covered_bist,
            "bist100_expected": len(expected_bist),
            "has_xu100": has_xu100,
            "has_usdtry": has_usdtry,
            "latest_date": latest_date,
        }

        min_required = max(1, int(len(expected_bist) * 0.85))
        if covered_bist < min_required or not has_xu100 or not has_usdtry:
            return (
                _component_result(
                    "degraded",
                    f"Kısmi veri kapsamı: {covered_bist}/{len(expected_bist)} BIST 100, "
                    f"XU100={has_xu100}, USDTRY={has_usdtry}",
                    t0,
                    details,
                ),
                df,
            )

        return (
            _component_result(
                "ok",
                f"{len(df):,} satır · {covered_bist}/{len(expected_bist)} BIST 100 + Makro "
                f"(son tarih: {latest_date})",
                t0,
                details,
            ),
            df,
        )
    except Exception as exc:
        return _component_result("error", f"Veri seti okuma hatası: {exc}", t0), None


def _check_feature_pipeline(raw_df: pd.DataFrame | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    if raw_df is None or raw_df.empty:
        return _component_result("error", "Öznitelik testi atlandı: piyasa verisi yok", t0)
    try:
        sample_ticker = config.TICKERS[0]
        ticker_df = raw_df[raw_df["ticker"] == sample_ticker].tail(260).copy()
        if ticker_df.empty:
            ticker_df = (
                raw_df[
                    raw_df["ticker"].astype(str).str.replace(".IS", "", regex=False)
                    == sample_ticker.replace(".IS", "")
                ]
                .tail(260)
                .copy()
            )
        if ticker_df.empty:
            non_macro = raw_df[~raw_df["ticker"].isin({"XU100.IS", "USDTRY=X", "XU100", "USDTRY"})]
            first_t = str(non_macro["ticker"].iloc[0])
            ticker_df = non_macro[non_macro["ticker"] == first_t].tail(260).copy()
            sample_ticker = first_t

        macro_df = raw_df[raw_df["ticker"].isin({"XU100.IS", "USDTRY=X", "XU100", "USDTRY"})].copy()
        feat_df = features.add_features(
            ticker_df,
            macro_df=macro_df if not macro_df.empty else None,
            drop_incomplete_target=False,
        )
        missing_feats = [f for f in config.FEATURES if f not in feat_df.columns]
        if missing_feats or feat_df.empty:
            return _component_result(
                "error",
                f"Öznitelik üretimi eksik ({len(missing_feats)} eksik sütun)",
                t0,
                {"missing_features": missing_feats},
            )

        latest_nans = int(feat_df[list(config.FEATURES)].iloc[-1].isna().sum())
        if latest_nans > 0:
            return _component_result(
                "degraded",
                f"Son satırda {latest_nans} adet NaN öznitelik tespit edildi ({sample_ticker})",
                t0,
                {"sample_ticker": sample_ticker, "latest_nan_count": latest_nans},
            )

        return _component_result(
            "ok",
            f"{len(config.FEATURES)} öznitelik temiz üretildi ({sample_ticker})",
            t0,
            {"sample_ticker": sample_ticker, "feature_count": len(config.FEATURES)},
        )
    except Exception as exc:
        return _component_result("error", f"Öznitelik üretim hattı hatası: {exc}", t0)


def _check_audit_ledger(max_stale_hours: float = 120.0) -> tuple[dict[str, Any], list[dict]]:
    t0 = time.perf_counter()
    try:
        ledger_path = tracker.DEFAULT_AUDIT_LOG_PATH
        if not os.path.exists(ledger_path):
            return (
                _component_result(
                    "ok",
                    "Denetim defteri henüz başlatılmadı (ilk seans bekleniyor)",
                    t0,
                    {"total_entries": 0, "initialized": False},
                ),
                [],
            )
        preds = tracker.load_predictions()
        if not preds:
            return (
                _component_result(
                    "degraded",
                    "Denetim defteri dosyası mevcut ancak kayıt içermiyor",
                    t0,
                    {"total_entries": 0, "initialized": True},
                ),
                [],
            )

        latest_dt: datetime | None = None
        latest_date: str | None = None
        for item in preds:
            dt = _parse_iso_utc(item.get("created_at"))
            if dt and (latest_dt is None or dt > latest_dt):
                latest_dt = dt
            d_val = item.get("date")
            if isinstance(d_val, str) and (latest_date is None or d_val > latest_date):
                latest_date = d_val

        age_hours = (
            round((datetime.now(timezone.utc) - latest_dt).total_seconds() / 3600.0, 1)
            if latest_dt is not None
            else None
        )
        details = {
            "total_entries": len(preds),
            "latest_date": latest_date,
            "latest_created_at": latest_dt.isoformat() if latest_dt else None,
            "age_hours": age_hours,
        }

        if age_hours is not None and age_hours > max_stale_hours:
            return (
                _component_result(
                    "degraded",
                    f"Denetim defteri güncel değil ({age_hours} saattir güncelleme yok)",
                    t0,
                    details,
                ),
                preds,
            )

        return (
            _component_result(
                "ok",
                f"{len(preds)} kayıt · son tarih {latest_date} ({age_hours}s önce)",
                t0,
                details,
            ),
            preds,
        )
    except Exception as exc:
        return _component_result("error", f"Denetim defteri okuma hatası: {exc}", t0), []


def _check_concept_drift(
    preds: list[dict],
    raw_df: pd.DataFrame | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not preds or raw_df is None or raw_df.empty:
        return _component_result(
            "ok",
            "Kavram kayması izleme için yeterli gerçekleşen örnek bekleniyor",
            t0,
            {"sample_count": 0, "hit_rate_1d_pct": None, "needs_retraining": False},
        )
    try:
        cd = drift.evaluate_concept_drift(preds, raw_df, window_days=14, min_samples=10)
        details = {
            "concept_status": cd["status"],
            "sample_count": int(cd["sample_count"]),
            "hit_rate_1d_pct": cd["hit_rate_1d_pct"],
            "avg_return_1d_pct": cd["avg_return_1d_pct"],
            "needs_retraining": bool(cd["needs_retraining"]),
        }
        if cd["needs_retraining"]:
            return _component_result(
                "degraded",
                f"Kavram kayması tespit edildi: 14G isabet %{cd['hit_rate_1d_pct']} (< %45)",
                t0,
                details,
            )
        if cd["status"] == "İzlenmeli":
            return _component_result(
                "degraded",
                f"14G isabet zayıflıyor: %{cd['hit_rate_1d_pct']} ({cd['sample_count']} örnek)",
                t0,
                details,
            )
        hit_label = (
            f"%{cd['hit_rate_1d_pct']}" if cd["hit_rate_1d_pct"] is not None else "Yetersiz örnek"
        )
        return _component_result(
            "ok",
            f"14G model isabeti sağlıklı ({hit_label}, {cd['sample_count']} örnek)",
            t0,
            details,
        )
    except Exception as exc:
        return _component_result("degraded", f"Kavram kayması hesaplama hatası: {exc}", t0)


def _check_external_market_feed() -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        from src.core import network

        df = network.download_with_retry("XU100.IS", period="5d", interval="1d", progress=False)
        if df is None or df.empty:
            return _component_result("degraded", "yfinance XU100.IS için boş veri döndürdü", t0)
        return _component_result(
            "ok",
            f"Canlı yfinance akışı aktif (XU100.IS: {len(df)} bar)",
            t0,
            {"probe_ticker": "XU100.IS", "bars": int(len(df))},
        )
    except Exception as exc:
        return _component_result("degraded", f"Canlı yfinance erişim uyarısı: {exc}", t0)


def collect_system_health(include_live_feed: bool = False) -> dict[str, Any]:
    """Tüm alt bileşenleri denetleyip ControlCenter uyumlu birleşik sağlık raporu döndürür."""
    started = time.perf_counter()

    primary_comp, primary_model, meta = _check_primary_model()
    ensemble_comp = _check_ensemble(primary_model)
    horizon_comp = _check_multi_horizon()
    dataset_comp, raw_df = _check_market_dataset()
    feature_comp = _check_feature_pipeline(raw_df)
    ledger_comp, preds = _check_audit_ledger()
    drift_comp = _check_concept_drift(preds, raw_df)

    components: dict[str, dict[str, Any]] = {
        "xgb_primary_1d": primary_comp,
        "ensemble_3model": ensemble_comp,
        "multi_horizon_models": horizon_comp,
        "market_dataset": dataset_comp,
        "feature_pipeline": feature_comp,
        "audit_ledger": ledger_comp,
        "concept_drift_14d": drift_comp,
    }
    if include_live_feed:
        components["external_market_feed"] = _check_external_market_feed()

    dependencies = {name: comp["status"] for name, comp in components.items()}

    failing = [name for name, st in dependencies.items() if st == "error"]
    degraded = [name for name, st in dependencies.items() if st == "degraded"]
    healthy = [name for name, st in dependencies.items() if st == "ok"]

    if any(name in _CRITICAL_COMPONENTS for name in failing):
        overall_status = "error"
    elif failing or degraded:
        overall_status = "degraded"
    else:
        overall_status = "ok"

    # ControlCenter GithubJsonArtifactProbe otomatik metrik ayrıştırması için sayısal `metrics`
    numeric_metrics: dict[str, float] = {
        "healthy_components": float(len(healthy)),
        "degraded_components": float(len(degraded)),
        "failing_components": float(len(failing)),
        "total_components": float(len(components)),
        "health_ratio": round(len(healthy) / max(1, len(components)), 4),
    }
    if isinstance(meta.get("test_accuracy"), (int, float)):
        numeric_metrics["accuracy"] = round(float(meta["test_accuracy"]), 4)
    roc = (meta.get("metrics") or {}).get("roc_auc")
    if isinstance(roc, (int, float)):
        numeric_metrics["roc_auc"] = round(float(roc), 4)
    hit_14d = drift_comp.get("details", {}).get("hit_rate_1d_pct")
    if isinstance(hit_14d, (int, float)):
        numeric_metrics["hit_rate_14d_pct"] = round(float(hit_14d), 2)

    return {
        "status": overall_status,
        "service": "bist-trend-forecaster",
        "version": SERVICE_VERSION,
        "checked_at": _now_utc_iso(),
        "total_latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "data_cutoff_date": meta.get("data_cutoff_date"),
        "train_rows": meta.get("train_rows"),
        "test_rows": meta.get("test_rows"),
        "dependencies": dependencies,
        "failing_components": failing,
        "degraded_components": degraded,
        "summary": {
            "healthy": len(healthy),
            "degraded": len(degraded),
            "error": len(failing),
            "total": len(components),
        },
        "metrics": numeric_metrics,
        "components": components,
    }


def component_status_to_gauge(status: str) -> float:
    """Prometheus metriği için durum -> sayısal değer (ok=1, degraded=0.5, error=0)."""
    return _STATUS_TO_GAUGE.get(status, 0.0)


def write_health_snapshot(
    output_path: str = HEALTH_SNAPSHOT_PATH,
    include_live_feed: bool = False,
) -> dict[str, Any]:
    """Sağlık raporunu atomik olarak JSON dosyasına yazar (ControlCenter artifact probe için)."""
    report = collect_system_health(include_live_feed=include_live_feed)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(os.path.abspath(output_path)),
        prefix=".health_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_path, output_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="BIST-Trend-Forecaster bileşen bazlı sağlık raporu oluşturucu"
    )
    parser.add_argument(
        "--output",
        default=HEALTH_SNAPSHOT_PATH,
        help="Çıktı JSON yolu (varsayılan: data/system_health.json)",
    )
    parser.add_argument(
        "--check-live-feed",
        action="store_true",
        help="Canlı yfinance erişim kontrolünü de dahil et",
    )
    parser.add_argument(
        "--stdout-only",
        action="store_true",
        help="Dosyaya yazmadan yalnızca JSON çıktısını ekrana bas",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Genel durum 'error' ise çıkış kodunu 1 yap",
    )
    args = parser.parse_args()

    if args.stdout_only:
        report = collect_system_health(include_live_feed=args.check_live_feed)
    else:
        report = write_health_snapshot(
            output_path=args.output,
            include_live_feed=args.check_live_feed,
        )

    print(
        f"[Health] status={report['status']} | "
        f"ok={report['summary']['healthy']}/{report['summary']['total']} | "
        f"degraded={report['degraded_components']} | failing={report['failing_components']}"
    )
    if args.stdout_only:
        print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.strict and report["status"] == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
