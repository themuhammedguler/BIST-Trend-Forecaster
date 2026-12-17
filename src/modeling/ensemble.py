"""Çoklu Model ve Topluluk (Ensemble) Tahmin Motoru.

XGBoost, LightGBM ve CatBoost algoritmalarını birleştirerek
finansal zaman serilerinde varyansı düşürür ve daha dengeli
yön tahmin olasılıkları üretir.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score

logger = logging.getLogger(__name__)


def build_xgb_classifier(params: dict[str, Any] | None = None) -> Any:
    """XGBClassifier örneği oluşturur."""
    import xgboost as xgb

    default_params = {
        "n_estimators": 200,
        "max_depth": 4,
        "min_child_weight": 10,
        "reg_lambda": 2.0,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "eval_metric": "logloss",
    }
    if params:
        default_params.update(params)
    return xgb.XGBClassifier(**default_params)


def build_lgbm_classifier(params: dict[str, Any] | None = None) -> Any:
    """LightGBM LGBMClassifier örneği oluşturur."""
    import lightgbm as lgb

    default_params = {
        "n_estimators": 200,
        "max_depth": 6,
        "num_leaves": 31,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }
    if params:
        default_params.update(params)
    return lgb.LGBMClassifier(**default_params)


def build_catboost_classifier(params: dict[str, Any] | None = None) -> Any:
    """CatBoostClassifier örneği oluşturur."""
    from catboost import CatBoostClassifier

    default_params = {
        "iterations": 150,
        "depth": 3,
        "learning_rate": 0.03,
        "random_seed": 42,
        "verbose": 0,
    }
    if params:
        default_params.update(params)
    return CatBoostClassifier(**default_params)


class EnsemblePredictor:
    """XGBoost, LightGBM ve CatBoost modellerini ağırlıklandıran topluluk sınıfı."""

    def __init__(
        self,
        models: dict[str, Any],
        weights: dict[str, float] | None = None,
    ):
        self.models = models
        if weights is None:
            # Varsayılan eşit ağırlıklar
            n = max(1, len(models))
            self.weights = {name: 1.0 / n for name in models}
        else:
            # Ağırlıkları normalize et
            total = sum(weights.values())
            self.weights = (
                {k: v / total for k, v in weights.items()} if total > 0 else weights.copy()
            )

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Her modelin sınıf olasılıklarını ağırlıklı ortalama ile birleştirir."""
        try:
            from src.data import features as feat_mod
        except ImportError:
            from src.data import features as feat_mod

        combined_prob_1 = np.zeros(len(X), dtype=float)
        total_w = 0.0

        for name, model in self.models.items():
            w = self.weights.get(name, 0.0)
            if w <= 0:
                continue
            X_in = feat_mod.align_model_features(model, X) if isinstance(X, pd.DataFrame) else X
            probs = model.predict_proba(X_in)
            p1 = probs[:, 1] if probs.ndim == 2 else probs
            combined_prob_1 += w * p1
            total_w += w

        if total_w > 0 and abs(total_w - 1.0) > 1e-6:
            combined_prob_1 = combined_prob_1 / total_w
        combined_prob_0 = 1.0 - combined_prob_1
        return np.column_stack([combined_prob_0, combined_prob_1])

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Kompozit olasılığa göre ikili yön tahminini (0 veya 1) döndürür."""
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)

    def predict_model_votes(self, X: pd.DataFrame) -> dict[str, float]:
        """Tek satırlık veri için her alt modelin ve topluluğun yükseliş olasılığını döner."""
        try:
            from src.data import features as feat_mod
        except ImportError:
            from src.data import features as feat_mod

        votes: dict[str, float] = {}
        weighted_sum = 0.0
        total_w = 0.0
        for name, model in self.models.items():
            w = self.weights.get(name, 0.0)
            if w <= 0:
                continue
            X_in = feat_mod.align_model_features(model, X) if isinstance(X, pd.DataFrame) else X
            probs = model.predict_proba(X_in)
            p1 = float(probs[0, 1] if probs.ndim == 2 else probs[0])
            votes[name] = round(p1, 4)
            weighted_sum += w * p1
            total_w += w
        votes["ensemble"] = round(weighted_sum / total_w, 4) if total_w > 0 else 0.5
        return votes


class _LGBMBoosterAdapter:
    """Diskten yüklenen LightGBM Booster nesnesine scikit-learn predict_proba arayüzü kazandırır."""

    def __init__(self, booster: Any):
        self._booster = booster
        try:
            self.feature_names_in_ = list(booster.feature_name())
        except Exception:
            self.feature_names_in_ = None

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        raw = np.asarray(self._booster.predict(X), dtype=float)
        if raw.ndim == 2 and raw.shape[1] >= 2:
            return raw
        p1 = np.clip(raw.ravel(), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])


def load_ensemble_predictor(
    models_dir: str | None = None,
    xgb_model: Any = None,
    weights: dict[str, float] | None = None,
) -> EnsemblePredictor | None:
    """Diskteki XGBoost, LightGBM ve CatBoost modellerini canlı EnsemblePredictor olarak yükler."""
    import os

    try:
        from src.core import config as cfg
    except ImportError:
        from src.core import config as cfg

    target_dir = models_dir or os.path.dirname(cfg.MODEL_PATH)
    loaded: dict[str, Any] = {}

    if xgb_model is not None:
        loaded["xgboost"] = xgb_model
    else:
        xgb_path = os.path.join(target_dir, "xgb_bist_model.json")
        if os.path.exists(xgb_path):
            try:
                import xgboost as xgb

                m_xgb = xgb.XGBClassifier()
                m_xgb.load_model(xgb_path)
                loaded["xgboost"] = m_xgb
            except Exception as exc:
                logger.debug("Ensemble XGBoost yüklenemedi: %s", exc)

    lgb_path = os.path.join(target_dir, "lgbm_bist_model.txt")
    if os.path.exists(lgb_path):
        try:
            import lightgbm as lgb

            with open(lgb_path, "r", encoding="utf-8") as f:
                model_str = f.read().replace("\r\n", "\n")
            booster = lgb.Booster(model_str=model_str)
            loaded["lightgbm"] = _LGBMBoosterAdapter(booster)
        except Exception as exc:
            logger.debug("Ensemble LightGBM yüklenemedi: %s", exc)

    cb_path = os.path.join(target_dir, "catboost_bist_model.cbm")
    if os.path.exists(cb_path):
        try:
            from catboost import CatBoostClassifier

            m_cb = CatBoostClassifier()
            m_cb.load_model(cb_path)
            loaded["catboost"] = m_cb
        except Exception as exc:
            logger.debug("Ensemble CatBoost yüklenemedi: %s", exc)

    if not loaded:
        return None

    default_w = weights or {"xgboost": 0.50, "lightgbm": 0.30, "catboost": 0.20}
    active_w = {k: default_w.get(k, 1.0) for k in loaded}
    return EnsemblePredictor(loaded, active_w)


def evaluate_models_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    weights: dict[str, float] | None = None,
    sample_weight: np.ndarray | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """XGBoost, LightGBM ve CatBoost modellerini eğitip karşılaştırma tablosu üretir."""
    models: dict[str, Any] = {
        "XGBoost": build_xgb_classifier(),
        "LightGBM": build_lgbm_classifier(),
        "CatBoost": build_catboost_classifier(),
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        logger.info("%s modeli eğitiliyor...", name)
        if sample_weight is not None:
            model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)
        trained_models[name.lower()] = model

        proba = model.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)

        acc = accuracy_score(y_test, preds)
        bal_acc = balanced_accuracy_score(y_test, preds)
        roc = roc_auc_score(y_test, proba)
        loss = log_loss(y_test, proba)

        results.append(
            {
                "Model": name,
                "Doğruluk (Accuracy)": round(acc, 4),
                "Dengeli Doğruluk": round(bal_acc, 4),
                "ROC-AUC": round(roc, 4),
                "Log Loss": round(loss, 4),
            }
        )

    # Topluluk Modeli
    ensemble_weights = weights or {"xgboost": 0.50, "lightgbm": 0.30, "catboost": 0.20}
    ensemble = EnsemblePredictor(trained_models, ensemble_weights)
    ens_proba = ensemble.predict_proba(X_test)[:, 1]
    ens_preds = (ens_proba >= 0.5).astype(int)

    ens_acc = accuracy_score(y_test, ens_preds)
    ens_bal_acc = balanced_accuracy_score(y_test, ens_preds)
    ens_roc = roc_auc_score(y_test, ens_proba)
    ens_loss = log_loss(y_test, ens_proba)

    results.append(
        {
            "Model": "Topluluk (Ensemble)",
            "Doğruluk (Accuracy)": round(ens_acc, 4),
            "Dengeli Doğruluk": round(ens_bal_acc, 4),
            "ROC-AUC": round(ens_roc, 4),
            "Log Loss": round(ens_loss, 4),
        }
    )

    df_comparison = pd.DataFrame(results)
    return trained_models, df_comparison


def save_ensemble_models(
    trained_models: dict[str, Any],
    models_dir: str,
    comparison_df: pd.DataFrame | None = None,
) -> None:
    """Eğitilen modelleri (XGBoost, LightGBM, CatBoost) ve karşılaştırma özetini kaydeder."""
    import json
    import os

    os.makedirs(models_dir, exist_ok=True)
    if "xgboost" in trained_models:
        xgb_m = trained_models["xgboost"]
        xgb_path = os.path.join(models_dir, "xgb_bist_model.json")
        if hasattr(xgb_m, "save_model"):
            xgb_m.save_model(xgb_path)

    if "lightgbm" in trained_models:
        lgb_m = trained_models["lightgbm"]
        lgb_path = os.path.join(models_dir, "lgbm_bist_model.txt")
        if hasattr(lgb_m, "booster_") and hasattr(lgb_m.booster_, "model_to_string"):
            with open(lgb_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(lgb_m.booster_.model_to_string())

    if "catboost" in trained_models:
        cb_m = trained_models["catboost"]
        cb_path = os.path.join(models_dir, "catboost_bist_model.cbm")
        if hasattr(cb_m, "save_model"):
            cb_m.save_model(cb_path)

    if comparison_df is not None:
        meta_path = os.path.join(models_dir, "ensemble_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(comparison_df.to_dict(orient="records"), f, indent=2, ensure_ascii=False)
