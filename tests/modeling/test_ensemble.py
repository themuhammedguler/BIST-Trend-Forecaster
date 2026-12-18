"""Çoklu model ve topluluk (Ensemble) tahmin motoru birim testleri."""

import numpy as np
import pandas as pd
import pytest

from src.modeling import ensemble


def _make_dummy_dataset():
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
            "f3": np.random.randn(n),
        }
    )
    y = pd.Series((X["f1"] + X["f2"] > 0).astype(int))
    return X[:80], y[:80], X[80:], y[80:]


def test_build_classifiers():
    xgb_clf = ensemble.build_xgb_classifier({"n_estimators": 10})
    lgb_clf = ensemble.build_lgbm_classifier({"n_estimators": 10})
    cat_clf = ensemble.build_catboost_classifier({"iterations": 10})

    assert xgb_clf is not None
    assert lgb_clf is not None
    assert cat_clf is not None


def test_ensemble_predictor_predict_proba():
    X_train, y_train, X_test, _ = _make_dummy_dataset()

    xgb_clf = ensemble.build_xgb_classifier({"n_estimators": 5})
    lgb_clf = ensemble.build_lgbm_classifier({"n_estimators": 5})
    cat_clf = ensemble.build_catboost_classifier({"iterations": 5})

    xgb_clf.fit(X_train, y_train)
    lgb_clf.fit(X_train, y_train)
    cat_clf.fit(X_train, y_train)

    predictor = ensemble.EnsemblePredictor(
        models={"xgb": xgb_clf, "lgb": lgb_clf, "cat": cat_clf},
        weights={"xgb": 0.5, "lgb": 0.3, "cat": 0.2},
    )

    probs = predictor.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)
    # Olasılık toplamı her satır için 1.0 olmalıdır
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_test)), atol=1e-5)

    preds = predictor.predict(X_test, threshold=0.5)
    assert len(preds) == len(X_test)
    assert set(np.unique(preds)).issubset({0, 1})


def test_evaluate_models_comparison():
    X_train, y_train, X_test, y_test = _make_dummy_dataset()

    trained_models, df_comparison = ensemble.evaluate_models_comparison(
        X_train, y_train, X_test, y_test
    )

    assert "xgboost" in trained_models
    assert "lightgbm" in trained_models
    assert "catboost" in trained_models

    assert isinstance(df_comparison, pd.DataFrame)
    assert len(df_comparison) == 4  # XGB, LGB, Cat, Ensemble
    assert "Model" in df_comparison.columns
    assert "Doğruluk (Accuracy)" in df_comparison.columns
    assert "ROC-AUC" in df_comparison.columns


def test_save_ensemble_models(tmp_path):
    X_train, y_train, X_test, y_test = _make_dummy_dataset()
    trained_models, df_comp = ensemble.evaluate_models_comparison(X_train, y_train, X_test, y_test)

    save_dir = str(tmp_path / "models")
    ensemble.save_ensemble_models(trained_models, save_dir, comparison_df=df_comp)

    import os

    assert os.path.exists(os.path.join(save_dir, "xgb_bist_model.json"))
    assert os.path.exists(os.path.join(save_dir, "lgbm_bist_model.txt"))
    assert os.path.exists(os.path.join(save_dir, "catboost_bist_model.cbm"))
    assert os.path.exists(os.path.join(save_dir, "ensemble_meta.json"))

    loaded_ens = ensemble.load_ensemble_predictor(models_dir=save_dir)
    assert loaded_ens is not None
    assert set(loaded_ens.models.keys()) == {"xgboost", "lightgbm", "catboost"}
    votes = loaded_ens.predict_model_votes(X_test.iloc[[0]])
    assert {"xgboost", "lightgbm", "catboost", "ensemble"} <= set(votes.keys())
    assert all(0.0 <= v <= 1.0 for v in votes.values())


def test_ensemble_weights_and_temperature_roundtrip(tmp_path):
    """save_ensemble_models ve load_ensemble_predictor öğrenilen ağırlık + sıcaklığı korumalı."""
    rng = np.random.default_rng(99)
    X = pd.DataFrame(rng.normal(size=(120, 4)), columns=["f1", "f2", "f3", "f4"])
    y = pd.Series((X["f1"] + rng.normal(scale=0.5, size=120) > 0).astype(int))
    dates = pd.Series(pd.bdate_range("2025-01-01", periods=120))

    weights, temp = ensemble.optimize_ensemble_weights_oof(X, y, dates, n_splits=2)
    assert set(weights.keys()) == {"xgboost", "lightgbm", "catboost"}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert 0.8 <= temp <= 1.35

    trained, cmp_df = ensemble.evaluate_models_comparison(
        X.iloc[:90], y.iloc[:90], X.iloc[90:], y.iloc[90:], weights=weights, temperature=temp
    )
    ensemble.save_ensemble_models(
        trained, str(tmp_path), comparison_df=cmp_df, weights=weights, temperature=temp
    )

    loaded = ensemble.load_ensemble_predictor(models_dir=str(tmp_path))
    assert loaded is not None
    assert loaded.temperature == pytest.approx(temp, abs=1e-4)
    for k, v in weights.items():
        assert loaded.weights[k] == pytest.approx(v, abs=1e-3)
