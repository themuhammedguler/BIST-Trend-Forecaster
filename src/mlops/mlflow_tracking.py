# src/mlops/mlflow_tracking.py
"""Hibrit MLflow Deney Takibi, Model Registry ve Hafif JSON Deney Tarihçesi.

Mimari:
- Yerelde sıfır kurulumla `sqlite:///mlflow.db` kullanır.
- `MLFLOW_TRACKING_URI` ortam değişkeni (örn. ücretsiz DagsHub MLflow URL'si)
  tanımlıysa otomatik olarak uzak bulut MLflow sunucusuna loglar.
- MLflow kurulu olmayan ortamlarda (örn. Streamlit Cloud) sessiz ve güvenli
  biçimde devre dışı kalır (`HAS_MLFLOW = False`); canlı arayüz ise sıfır
  bağımlılıkla `models/experiment_history.json` dosyasını okur.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import mlflow
    import mlflow.xgboost
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    HAS_MLFLOW = True
except ImportError:  # pragma: no cover
    mlflow = None  # type: ignore[assignment]
    infer_signature = None  # type: ignore[assignment]
    MlflowClient = None  # type: ignore[assignment,misc]
    HAS_MLFLOW = False

try:
    from src.core import config
except ImportError:
    from src.core import config

logger = logging.getLogger(__name__)


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Aktif MLflow tracking URI değerini çözer (Parametre > Env > Config > Yerel SQLite)."""
    explicit = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "") or config.MLFLOW_TRACKING_URI
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    db_path = Path(config.BASE_DIR) / "mlflow.db"
    return f"sqlite:///{db_path.as_posix()}"


def configure_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> str | None:
    """MLflow tracking URI ve deney adını yapılandırır; MLflow yoksa None döner."""
    if not HAS_MLFLOW:
        return None
    uri = resolve_tracking_uri(tracking_uri)
    if uri.startswith(("http://", "https://")):
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "15")
    mlflow.set_tracking_uri(uri)
    exp_name = experiment_name or getattr(config, "MLFLOW_EXPERIMENT_NAME", "BIST-Trend-Forecaster")
    mlflow.set_experiment(exp_name)
    return uri


@contextmanager
def start_run_if_enabled(
    enabled: bool = True,
    run_name: str | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    tags: dict[str, str] | None = None,
):
    """MLflow etkin ve kuruluysa bir ana run başlatır; uzak sunucu düşerse yerel SQLite'a döner."""
    if not enabled or not HAS_MLFLOW:
        yield None
        return

    try:
        configure_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name)
        run_ctx = mlflow.start_run(run_name=run_name, tags=tags)
        active = run_ctx.__enter__()
    except Exception as exc:
        logger.warning("Uzak MLflow bağlantısı başarısız (%s); yerel SQLite'a dönülüyor.", exc)
        local_uri = f"sqlite:///{(Path(config.BASE_DIR) / 'mlflow.db').as_posix()}"
        try:
            configure_mlflow(tracking_uri=local_uri, experiment_name=experiment_name)
            run_ctx = mlflow.start_run(run_name=run_name, tags=tags)
            active = run_ctx.__enter__()
        except Exception as fallback_exc:
            logger.warning("MLflow başlatılamadı, loglama atlanıyor: %s", fallback_exc)
            yield None
            return

    try:
        yield active
    finally:
        run_ctx.__exit__(None, None, None)


def _sanitize_metrics(raw_metrics: dict[str, Any]) -> dict[str, float]:
    """NaN veya sonlu olmayan değerleri ayıklayarak MLflow uyumlu metrik sözlüğü döner."""
    clean: dict[str, float] = {}
    for k, v in raw_metrics.items():
        if v is None:
            continue
        try:
            fval = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            clean[str(k)] = round(fval, 6)
    return clean


def log_nested_child_run(
    run_name: str,
    params: dict[str, Any] | None = None,
    metrics_dict: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> None:
    """Aktif bir ana MLflow run'ı içinde alt (nested) deney kaydı oluşturur."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return
    try:
        with mlflow.start_run(run_name=run_name, nested=True, tags=tags):
            if params:
                mlflow.log_params({str(k): str(v) for k, v in params.items()})
            if metrics_dict:
                clean = _sanitize_metrics(metrics_dict)
                if clean:
                    mlflow.log_metrics(clean)
    except Exception as exc:
        logger.debug("MLflow nested run loglanamadı (%s): %s", run_name, exc)


def log_optuna_trial(
    trial_number: int,
    params: dict[str, Any],
    score: float,
    metric_name: str = "accuracy",
) -> None:
    """Optuna denemesini aktif MLflow run altına nested run olarak kaydeder."""
    log_nested_child_run(
        run_name=f"optuna-trial-{trial_number}",
        params=params,
        metrics_dict={f"cv_{metric_name}": score},
        tags={"stage": "optuna_tuning"},
    )


def generate_evaluation_plots(
    y_true: np.ndarray | pd.Series,
    proba: np.ndarray,
    feature_importances: dict[str, float] | None,
    out_dir: str | Path,
) -> list[str]:
    """Koyu tema uyumlu Confusion Matrix ve Feature Importance grafiklerini PNG olarak üretir."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    bg_color = "#0E141B"
    panel_color = "#161F28"
    text_color = "#F2EDE4"
    muted_color = "#9CA39B"
    border_color = "#2C3B49"

    y_arr = np.asarray(y_true)
    preds = (np.asarray(proba, dtype=float) >= 0.5).astype(int)
    cm = confusion_matrix(y_arr, preds, labels=[0, 1])

    # 1. Confusion Matrix PNG (Dark Theme)
    fig_cm, ax_cm = plt.subplots(figsize=(5.4, 4.3), dpi=130)
    fig_cm.patch.set_facecolor(bg_color)
    ax_cm.set_facecolor(panel_color)
    im = ax_cm.imshow(cm, cmap="YlGnBu")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Tahmin: Düşüş (0)", "Tahmin: Yükseliş (1)"], color=text_color)
    ax_cm.set_yticklabels(["Gerçek: Düşüş (0)", "Gerçek: Yükseliş (1)"], color=text_color)
    ax_cm.set_title("BIST 100 Test Seti — Karışıklık Matrisi", color=text_color, pad=12)
    ax_cm.tick_params(colors=text_color)
    for spine in ax_cm.spines.values():
        spine.set_color(border_color)
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(2):
        for j in range(2):
            txt_col = "#0E141B" if cm[i, j] < thresh else "#F2EDE4"
            ax_cm.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color=txt_col,
                fontsize=12,
                fontweight="bold",
            )
    cbar = fig_cm.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=muted_color)
    plt.setp(cbar.ax.get_yticklabels(), color=muted_color)
    fig_cm.tight_layout()
    cm_file = str(out_path / "confusion_matrix.png")
    fig_cm.savefig(cm_file, facecolor=bg_color)
    plt.close(fig_cm)
    saved.append(cm_file)

    # 2. Feature Importance PNG (Dark Theme)
    if feature_importances:
        sorted_items = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)[:20]
        labels = [k for k, _ in reversed(sorted_items)]
        vals = [float(v) for _, v in reversed(sorted_items)]

        fig_fi, ax_fi = plt.subplots(figsize=(7.2, 5.2), dpi=130)
        fig_fi.patch.set_facecolor(bg_color)
        ax_fi.set_facecolor(panel_color)
        ax_fi.barh(labels, vals, color="#5B9AA0", edgecolor="#D49B54", linewidth=0.7)
        ax_fi.set_xlabel("Önem Skoru (Gain / Importance)", color=muted_color)
        ax_fi.set_title("XGBoost Öznitelik Önem Sıralaması (Top 20)", color=text_color, pad=10)
        ax_fi.tick_params(colors=text_color, labelsize=9)
        ax_fi.grid(axis="x", linestyle="--", color=border_color, alpha=0.6)
        for spine in ax_fi.spines.values():
            spine.set_color(border_color)
        fig_fi.tight_layout()
        fi_file = str(out_path / "feature_importance.png")
        fig_fi.savefig(fi_file, facecolor=bg_color)
        plt.close(fig_fi)
        saved.append(fi_file)

    return saved


def register_xgb_model(
    model: Any,
    X_sample: pd.DataFrame,
    model_name: str | None = None,
    promotion_status: str = "champion",
) -> str | None:
    """XGBoost modelini MLflow'a loglar, Model Registry'ye kaydeder ve alias atar."""
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return None

    reg_name = model_name or getattr(config, "MLFLOW_MODEL_NAME", "bist100-trend-xgb")
    sample = X_sample.head(5) if len(X_sample) > 5 else X_sample
    signature = None
    try:
        preds = model.predict_proba(sample)
        signature = infer_signature(sample, preds)
    except Exception:
        signature = None

    model_info = None
    try:
        model_info = mlflow.xgboost.log_model(
            xgb_model=model,
            name="xgb_bist_model",
            signature=signature,
            registered_model_name=reg_name,
        )
    except TypeError:
        model_info = mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="xgb_bist_model",
            signature=signature,
            registered_model_name=reg_name,
        )
    except Exception as exc:
        logger.debug("MLflow model kayıt hatası: %s", exc)
        return None

    version = getattr(model_info, "registered_model_version", None)
    try:
        client = MlflowClient()
        if version is None:
            versions = client.search_model_versions(f"name='{reg_name}'")
            if versions:
                version = str(max(int(v.version) for v in versions))
        if version is not None:
            alias = "champion" if promotion_status == "champion" else "challenger-rejected"
            client.set_registered_model_alias(reg_name, alias, str(version))
            return str(version)
    except Exception as exc:
        logger.debug("MLflow Registry alias atama hatası: %s", exc)
    return str(version) if version is not None else None


def log_training_run_details(
    *,
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    proba: np.ndarray,
    params: dict[str, Any],
    ext_scores: dict[str, float],
    cutoff_date: str,
    train_rows: int,
    test_rows: int,
    promotion_decision: Any = None,
    feature_importances: dict[str, float] | None = None,
    ensemble_comparison: pd.DataFrame | None = None,
    horizon_accuracies: dict[str, float] | None = None,
    artifact_paths: list[str] | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Aktif MLflow run içerisine parametre, metrik, grafik, nested run ve model kaydeder."""
    result: dict[str, Any] = {"run_id": None, "registered_version": None}
    if not HAS_MLFLOW or mlflow.active_run() is None:
        return result

    active = mlflow.active_run()
    result["run_id"] = active.info.run_id if active is not None else None

    # 1. Parametreler ve Etiketler
    log_params = {
        "data_cutoff_date": str(cutoff_date),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "n_features": int(X_test.shape[1]),
        **{str(k): str(v) for k, v in params.items()},
    }
    mlflow.log_params(log_params)

    status = getattr(promotion_decision, "status", "champion")
    tags = {
        "pandera_validation": "passed",
        "promotion_status": status,
        "promoted": str(bool(getattr(promotion_decision, "promoted", True))).lower(),
    }
    if promotion_decision is not None:
        tags["promotion_reason"] = str(promotion_decision.reason)[:250]
    mlflow.set_tags(tags)

    # 2. Metrikler + Champion vs. Challenger Farkları
    metrics_payload: dict[str, Any] = dict(ext_scores)
    if promotion_decision is not None:
        metrics_payload["challenger_composite"] = promotion_decision.challenger_composite
        if promotion_decision.champion_composite is not None:
            metrics_payload["champion_composite"] = promotion_decision.champion_composite
        if promotion_decision.delta_composite is not None:
            metrics_payload["delta_composite"] = promotion_decision.delta_composite
        if promotion_decision.delta_accuracy is not None:
            metrics_payload["delta_accuracy"] = promotion_decision.delta_accuracy
        if promotion_decision.delta_roc_auc is not None:
            metrics_payload["delta_roc_auc"] = promotion_decision.delta_roc_auc
    mlflow.log_metrics(_sanitize_metrics(metrics_payload))

    # 3. Görsel Artifact'lar (Confusion Matrix + Feature Importance)
    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            plot_files = generate_evaluation_plots(y_test, proba, feature_importances, tmp_dir)
            for pf in plot_files:
                mlflow.log_artifact(pf, artifact_path="plots")
        except Exception as exc:
            logger.debug("MLflow değerlendirme grafikleri üretilemedi: %s", exc)

    # 4. Meta-veri JSON Artifact'ları
    if artifact_paths:
        for ap in artifact_paths:
            if ap and os.path.exists(ap):
                try:
                    mlflow.log_artifact(ap, artifact_path="metadata")
                except Exception as exc:
                    logger.debug("MLflow artifact yüklenemedi (%s): %s", ap, exc)

    # 5. Model Registry Kaydı (XGBoost)
    if hasattr(model, "save_model") and "XGB" in type(model).__name__:
        reg_ver = register_xgb_model(
            model,
            X_test,
            model_name=model_name,
            promotion_status=status,
        )
        result["registered_version"] = reg_ver

    # 6. Ensemble Nested Runs
    if ensemble_comparison is not None and not ensemble_comparison.empty:
        for _, row in ensemble_comparison.iterrows():
            m_name = str(row.get("Model", "model"))
            log_nested_child_run(
                run_name=f"ensemble-{m_name.lower().replace(' ', '-')}",
                params={"architecture": m_name},
                metrics_dict={
                    "accuracy": row.get("Doğruluk (Accuracy)"),
                    "balanced_accuracy": row.get("Dengeli Doğruluk"),
                    "roc_auc": row.get("ROC-AUC"),
                    "log_loss": row.get("Log Loss"),
                },
                tags={"stage": "ensemble_comparison"},
            )

    # 7. Çoklu Vade (5G / 20G) Nested Runs
    if horizon_accuracies:
        for h_key, h_acc in horizon_accuracies.items():
            log_nested_child_run(
                run_name=f"horizon-{h_key}",
                params={"horizon": h_key},
                metrics_dict={"accuracy": h_acc},
                tags={"stage": "multi_horizon"},
            )

    return result


def load_experiment_history(path: str | None = None) -> list[dict[str, Any]]:
    """Hafif Git-takipli MLOps deney tarihçesini (experiment_history.json) okur."""
    target = path or getattr(config, "EXPERIMENT_HISTORY_PATH", "")
    if not target or not os.path.exists(target):
        return []
    try:
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def append_experiment_history(
    entry: dict[str, Any],
    path: str | None = None,
    max_entries: int = 100,
) -> list[dict[str, Any]]:
    """Yeni bir eğitim deney özetini experiment_history.json dosyasına ekler."""
    target = path or config.EXPERIMENT_HISTORY_PATH
    os.makedirs(os.path.dirname(target), exist_ok=True)
    history = load_experiment_history(target)

    record = dict(entry)
    record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    history.append(record)
    if len(history) > max_entries:
        history = history[-max_entries:]

    with open(target, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    return history
