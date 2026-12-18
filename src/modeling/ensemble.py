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

from src.modeling import calibration
from src.modeling import tune as tune_module

logger = logging.getLogger(__name__)


def build_xgb_classifier(params: dict[str, Any] | None = None) -> Any:
    """XGBClassifier örneği oluşturur."""
    import xgboost as xgb

    default_params = {
        "n_estimators": 260,
        "max_depth": 3,
        "min_child_weight": 35,
        "reg_lambda": 8.0,
        "reg_alpha": 1.5,
        "learning_rate": 0.02,
        "subsample": 0.75,
        "colsample_bytree": 0.7,
        "random_state": 42,
        "eval_metric": "logloss",
    }
    if params:
        default_params.update(params)
    return xgb.XGBClassifier(**default_params)


def build_lgbm_classifier(params: dict[str, Any] | None = None) -> Any:
    """LightGBM LGBMClassifier örneği oluşturur (v4.1 düzenli hiperparametreler)."""
    import lightgbm as lgb

    default_params = {
        "n_estimators": 260,
        "max_depth": 4,
        "num_leaves": 12,
        "min_child_samples": 80,
        "reg_lambda": 8.0,
        "reg_alpha": 1.5,
        "learning_rate": 0.02,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "random_state": 42,
        "verbose": -1,
    }
    if params:
        default_params.update(params)
    return lgb.LGBMClassifier(**default_params)


def build_catboost_classifier(params: dict[str, Any] | None = None) -> Any:
    """CatBoostClassifier örneği oluşturur (v4.1 sığ düzenli ağaçlar)."""
    from catboost import CatBoostClassifier

    default_params = {
        "iterations": 180,
        "depth": 3,
        "learning_rate": 0.03,
        "l2_leaf_reg": 8.0,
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
        temperature: float = 1.0,
    ):
        self.models = models
        self.temperature = float(temperature)
        self._scaler = calibration.TemperatureScaler(temperature=self.temperature)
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
        """Model olasılıklarını ağırlıklı ortalama ve sıcaklık ölçekleme ile birleştirir."""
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
        if abs(self.temperature - 1.0) >= 1e-6:
            combined_prob_1 = self._scaler.predict_proba(combined_prob_1)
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
        raw_ens = weighted_sum / total_w if total_w > 0 else 0.5
        if abs(self.temperature - 1.0) >= 1e-6:
            raw_ens = float(self._scaler.predict_proba(np.array([raw_ens]))[0])
        votes["ensemble"] = round(raw_ens, 4)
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

    learned_w: dict[str, float] | None = None
    learned_temp = 1.0
    weights_path = os.path.join(target_dir, "ensemble_weights.json")
    if os.path.exists(weights_path):
        try:
            import json

            with open(weights_path, "r", encoding="utf-8") as f:
                w_payload = json.load(f)
            if isinstance(w_payload, dict):
                if isinstance(w_payload.get("weights"), dict):
                    learned_w = {k: float(v) for k, v in w_payload["weights"].items()}
                if "temperature" in w_payload:
                    learned_temp = float(w_payload["temperature"])
        except Exception as exc:
            logger.debug("ensemble_weights.json okunamadı, varsayılan kullanılacak: %s", exc)

    default_w = weights or learned_w or {"xgboost": 0.40, "lightgbm": 0.30, "catboost": 0.30}
    active_w = {k: default_w.get(k, 1.0) for k in loaded}
    return EnsemblePredictor(loaded, active_w, temperature=learned_temp)


def optimize_ensemble_weights_oof(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    dates_train: pd.Series,
    xgb_params: dict[str, Any] | None = None,
    half_life_days: float | None = None,
    n_splits: int = 3,
    weight_bounds: tuple[float, float] = (0.20, 0.50),
    diversity_l2: float = 0.01,
) -> tuple[dict[str, float], float]:
    """Eğitim verisi içinde strict Out-of-Fold (OOF) walk-forward katları ile
    çeşitlilik-kısıtlı optimal topluluk ağırlıklarını (ROC-AUC + LogLoss dengesi)
    ve Temperature Scaling katsayısını öğrenir (test setinden sıfır sızıntı).
    """
    names = ("xgboost", "lightgbm", "catboost")
    try:
        folds = list(tune_module.time_series_folds(dates_train, n_splits=n_splits))
    except ValueError:
        return {"xgboost": 0.40, "lightgbm": 0.35, "catboost": 0.25}, 1.0

    dates_s = pd.Series(dates_train).reset_index(drop=True)
    oof_probs: dict[str, list[np.ndarray]] = {k: [] for k in names}
    oof_y: list[np.ndarray] = []

    for train_idx, val_idx in folds:
        sw_f = (
            tune_module.compute_time_decay_weights(dates_s.iloc[train_idx], half_life_days)
            if half_life_days and half_life_days > 0
            else None
        )
        fold_models = {
            "xgboost": build_xgb_classifier(xgb_params),
            "lightgbm": build_lgbm_classifier(),
            "catboost": build_catboost_classifier(),
        }
        for m_name, m_obj in fold_models.items():
            if sw_f is not None:
                m_obj.fit(X_train.iloc[train_idx], y_train.iloc[train_idx], sample_weight=sw_f)
            else:
                m_obj.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            oof_probs[m_name].append(m_obj.predict_proba(X_train.iloc[val_idx])[:, 1])
        oof_y.append(y_train.iloc[val_idx].to_numpy())

    y_all = np.concatenate(oof_y)
    if len(y_all) < 20 or len(np.unique(y_all)) < 2:
        return {"xgboost": 0.40, "lightgbm": 0.35, "catboost": 0.25}, 1.0

    oof_mat = np.column_stack([np.concatenate(oof_probs[k]) for k in names])
    # Her alt modelin OOF olasılığını kendi sıcaklığıyla kalibre ederek çekingen
    # modelin (örn. 0.50 civarına sıkışan) salt LogLoss üzerinden haksız ağırlık
    # kapmasını engelle; ağırlıkları sıralama gücü (ROC-AUC) + LogLoss dengesiyle bul.
    cal_cols = []
    for i in range(len(names)):
        sc_i = calibration.TemperatureScaler(bounds=(0.6, 2.5)).fit(oof_mat[:, i], y_all)
        cal_cols.append(sc_i.predict_proba(oof_mat[:, i]))
    oof_cal_mat = np.column_stack(cal_cols)
    uniform = np.full(len(names), 1.0 / len(names))

    # Basit ve kararlı grid + SLSQP hibrit araması (ROC-AUC pürüzlü olduğu için)
    best_w = uniform.copy()
    best_obj = float("inf")
    grid_vals = np.linspace(weight_bounds[0], weight_bounds[1], 13)
    for w0 in grid_vals:
        for w1 in grid_vals:
            w2 = 1.0 - w0 - w1
            if w2 < weight_bounds[0] - 1e-9 or w2 > weight_bounds[1] + 1e-9:
                continue
            w = np.array([w0, w1, max(0.0, w2)], dtype=float)
            w /= w.sum()
            p = np.clip(oof_cal_mat @ w, 1e-6, 1.0 - 1e-6)
            score = (
                float(log_loss(y_all, p))
                - 0.35 * float(roc_auc_score(y_all, p))
                + float(diversity_l2) * float(np.sum((w - uniform) ** 2))
            )
            if score < best_obj:
                best_obj = score
                best_w = w

    weights_dict = {k: round(float(v), 4) for k, v in zip(names, best_w)}

    oof_ens = np.clip(oof_mat @ best_w, 1e-6, 1.0 - 1e-6)
    scaler = calibration.TemperatureScaler(bounds=(0.8, 1.35)).fit(oof_ens, y_all)
    return weights_dict, round(float(scaler.temperature), 4)


def evaluate_models_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    weights: dict[str, float] | None = None,
    sample_weight: np.ndarray | None = None,
    xgb_params: dict[str, Any] | None = None,
    temperature: float = 1.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """XGBoost, LightGBM ve CatBoost modellerini eğitip karşılaştırma tablosu üretir."""
    models: dict[str, Any] = {
        "XGBoost": build_xgb_classifier(xgb_params),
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

    # Topluluk Modeli (öğrenilen ağırlık + sıcaklık kalibrasyonu)
    ensemble_weights = weights or {"xgboost": 0.40, "lightgbm": 0.30, "catboost": 0.30}
    ensemble = EnsemblePredictor(trained_models, ensemble_weights, temperature=temperature)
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
    weights: dict[str, float] | None = None,
    temperature: float | None = None,
) -> None:
    """Eğitilen modelleri (XGBoost, LightGBM, CatBoost), OOF ağırlıklarını ve özetini kaydeder."""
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

    if weights is not None or temperature is not None:
        weights_path = os.path.join(models_dir, "ensemble_weights.json")
        payload = {
            "weights": weights or {"xgboost": 0.40, "lightgbm": 0.30, "catboost": 0.30},
            "temperature": round(float(temperature if temperature is not None else 1.0), 4),
        }
        with open(weights_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
