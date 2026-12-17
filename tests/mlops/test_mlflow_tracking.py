# tests/test_mlflow_tracking.py
"""Hibrit MLflow takip, PNG grafik, Model Registry ve JSON deney tarihçesi testleri."""

import os

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.mlops import mlflow_tracking
from src.mlops import promotion as model_promotion


def test_experiment_history_append_and_load_roundtrip(tmp_path):
    hist_path = str(tmp_path / "experiment_history.json")
    assert mlflow_tracking.load_experiment_history(hist_path) == []

    mlflow_tracking.append_experiment_history(
        {"cutoff_date": "2026-01-13", "accuracy": 0.5439, "status": "champion"},
        path=hist_path,
    )
    mlflow_tracking.append_experiment_history(
        {"cutoff_date": "2026-01-20", "accuracy": 0.5100, "status": "challenger-rejected"},
        path=hist_path,
    )

    loaded = mlflow_tracking.load_experiment_history(hist_path)
    assert len(loaded) == 2
    assert loaded[0]["cutoff_date"] == "2026-01-13"
    assert loaded[1]["status"] == "challenger-rejected"
    assert "timestamp" in loaded[0]


def test_generate_evaluation_plots_creates_png_files(tmp_path):
    y_true = np.array([0, 0, 1, 1, 0, 1])
    proba = np.array([0.2, 0.4, 0.7, 0.8, 0.6, 0.3])
    importances = {"rsi": 0.35, "macd": 0.25, "xu100_ret": 0.40}

    files = mlflow_tracking.generate_evaluation_plots(y_true, proba, importances, tmp_path)
    assert len(files) == 2
    for f in files:
        assert os.path.exists(f)
        assert f.endswith(".png")
        assert os.path.getsize(f) > 0


@pytest.mark.skipif(not mlflow_tracking.HAS_MLFLOW, reason="mlflow kurulu değil")
def test_mlflow_end_to_end_logging_and_registry(tmp_path):
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = f"sqlite:///{(tmp_path / 'mlops_e2e.db').as_posix()}"
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=["f1", "f2", "f3", "f4"])
    y = pd.Series((X["f1"] > 0).astype(int))

    model = xgb.XGBClassifier(n_estimators=10, max_depth=2, random_state=42)
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]

    decision = model_promotion.PromotionDecision(
        promoted=True,
        status="champion",
        reason="Test terfisi",
        challenger_scores={"accuracy": 0.90, "roc_auc": 0.95},
        challenger_composite=0.925,
    )
    ens_df = pd.DataFrame(
        [
            {
                "Model": "Topluluk (Ensemble)",
                "Doğruluk (Accuracy)": 0.91,
                "Dengeli Doğruluk": 0.90,
                "ROC-AUC": 0.94,
                "Log Loss": 0.31,
            }
        ]
    )

    with mlflow_tracking.start_run_if_enabled(
        enabled=True,
        run_name="unit-test-run",
        tracking_uri=uri,
        experiment_name="Test-BIST-MLOps",
    ):
        mlflow_tracking.log_optuna_trial(0, {"max_depth": 2}, 0.88, metric_name="accuracy")
        info = mlflow_tracking.log_training_run_details(
            model=model,
            X_test=X,
            y_test=y,
            proba=proba,
            params={"n_estimators": 10, "max_depth": 2},
            ext_scores={
                "accuracy": 0.90,
                "balanced_accuracy": 0.90,
                "roc_auc": 0.95,
                "log_loss": 0.30,
                "precision": 0.90,
                "recall": 0.90,
                "f1": 0.90,
                "f1_macro": 0.90,
            },
            cutoff_date="2026-01-13",
            train_rows=30,
            test_rows=10,
            promotion_decision=decision,
            feature_importances={"f1": 0.6, "f2": 0.2, "f3": 0.1, "f4": 0.1},
            ensemble_comparison=ens_df,
            horizon_accuracies={"5d": 0.52, "20d": 0.55},
            model_name="test-bist30-xgb",
        )

    assert info["run_id"] is not None
    assert info["registered_version"] is not None

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    run = client.get_run(info["run_id"])
    assert run.data.tags["promotion_status"] == "champion"
    assert run.data.metrics["accuracy"] == pytest.approx(0.90)
    assert run.data.metrics["f1_macro"] == pytest.approx(0.90)

    # Model Registry @champion alias doğrulaması
    mv = client.get_model_version_by_alias("test-bist30-xgb", "champion")
    assert str(mv.version) == str(info["registered_version"])


@pytest.mark.skipif(not mlflow_tracking.HAS_MLFLOW, reason="mlflow kurulu değil")
def test_start_run_falls_back_to_local_sqlite_on_unreachable_remote(tmp_path, monkeypatch):
    """Uzak MLflow sunucusu erişilemezse eğitim çökmeden yerel SQLite'a düşmelidir."""
    import mlflow

    from src.core import config
    from src.core import config as src_config

    for cfg in (config, src_config):
        monkeypatch.setattr(cfg, "BASE_DIR", str(tmp_path))

    orig_set_exp = mlflow.set_experiment
    calls = {"n": 0}

    def flaky_set_experiment(name):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("Uzak MLflow sunucusuna erişilemedi")
        return orig_set_exp(name)

    monkeypatch.setattr(mlflow, "set_experiment", flaky_set_experiment)

    with mlflow_tracking.start_run_if_enabled(
        enabled=True,
        run_name="fallback-test",
        tracking_uri="https://unreachable.example.com/mlflow",
        experiment_name="Fallback-Test",
    ) as active_run:
        assert active_run is not None
        assert calls["n"] == 2
        assert (tmp_path / "mlflow.db").exists()
