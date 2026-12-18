# src/modeling/tune.py
# Optuna ile XGBoost hiperparametre optimizasyonu
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

try:
    from src.mlops import mlflow_tracking
    from src.modeling import metrics
except ImportError:
    from src.mlops import mlflow_tracking
    from src.modeling import metrics

# model_train.py'deki v4.1 düzenlileştirilmiş parametreler (24 öznitelik + time-decay için kalibre)
DEFAULT_PARAMS = {
    "n_estimators": 260,
    "learning_rate": 0.02,
    "max_depth": 3,
    "min_child_weight": 35,
    "reg_lambda": 8.0,
    "reg_alpha": 1.5,
    "subsample": 0.75,
    "colsample_bytree": 0.7,
}

# Optuna'nın maksimize edebileceği CV metrikleri ('composite' = 0.5*roc_auc + 0.5*balanced_accuracy)
METRICS = ("accuracy", "balanced_accuracy", "roc_auc", "composite")

# XGBoost'a her denemede sabit geçilen parametreler
FIXED_PARAMS = {
    "objective": "binary:logistic",
    "random_state": 42,
    "n_jobs": -1,
}


def suggest_params(trial):
    """Optuna denemesi için finansal zaman serisine uygun düzenli XGBoost parametreleri."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 360),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.04, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_int("min_child_weight", 15, 60),
        "subsample": trial.suggest_float("subsample", 0.65, 0.90),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.85),
        "gamma": trial.suggest_float("gamma", 0.0, 2.5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 2.0, 20.0, log=True),
    }


def time_series_folds(dates, n_splits=3):
    """
    Tarihe göre ileri doğru (walk-forward) CV katları üretir.
    Aynı günün satırları (farklı hisseler) hep aynı katta kalır, böylece
    doğrulama seti her zaman eğitim setinden sonraki günleri içerir.
    """
    dates = np.asarray(dates)
    unique_dates = np.unique(dates)
    if len(unique_dates) < n_splits + 1:
        raise ValueError(f"{n_splits} kat için en az {n_splits + 1} farklı gün gerekli.")

    fold_size = len(unique_dates) // (n_splits + 1)
    for i in range(1, n_splits + 1):
        train_end = unique_dates[i * fold_size]
        val_end = unique_dates[(i + 1) * fold_size] if i < n_splits else None
        train_idx = np.where(dates < train_end)[0]
        if val_end is None:
            val_idx = np.where(dates >= train_end)[0]
        else:
            val_idx = np.where((dates >= train_end) & (dates < val_end))[0]
        yield train_idx, val_idx


# Zaman ağırlıklı eğitim (exponential time-decay) için varsayılan yarı ömür (gün)
DEFAULT_HALF_LIFE_DAYS = 730.0


def compute_time_decay_weights(dates, half_life_days: float | None = None) -> np.ndarray:
    """Yakın dönem piyasa rejimine daha yüksek ağırlık veren üstel zaman sönümleme vektörü.

    half_life_days <= 0 veya None ise tüm satırlara eşit 1.0 ağırlık döndürür.
    Ağırlıklar ortalaması 1.0 olacak şekilde normalize edilir; böylece ağaç düğüm
    eşikleri (min_child_weight) ve öğrenme oranı ölçeği korunur.
    """
    n = len(dates)
    if n == 0:
        return np.array([], dtype=float)
    if half_life_days is None or float(half_life_days) <= 0.0:
        return np.ones(n, dtype=float)

    ts = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    max_dt = ts.max()
    age_days = (max_dt - ts).dt.days.clip(lower=0).to_numpy(dtype=float)
    raw = np.power(0.5, age_days / float(half_life_days))
    mean_w = float(raw.mean())
    return raw / mean_w if mean_w > 0 else np.ones(n, dtype=float)


def class_weight_params(y, balance):
    """balance=True ise eğitim etiketlerinden scale_pos_weight üretir."""
    if not balance:
        return {}
    return {"scale_pos_weight": metrics.scale_pos_weight(y)}


def make_objective(
    X,
    y,
    dates,
    n_splits=3,
    metric="accuracy",
    balance_classes=False,
    log_mlflow=False,
    half_life_days: float | None = None,
):
    """Zaman serisi CV'sindeki seçilen metriğin ortalamasını maksimize eden objective fonksiyonu."""
    if metric not in METRICS:
        raise ValueError(f"Bilinmeyen metric: {metric!r}. Seçenekler: {', '.join(METRICS)}")
    folds = list(time_series_folds(dates, n_splits))
    dates_series = pd.Series(dates).reset_index(drop=True)

    def objective(trial):
        params = suggest_params(trial)
        scores = []
        for step, (train_idx, val_idx) in enumerate(folds):
            y_train = y.iloc[train_idx]
            # Ağırlık yalnızca bu katın eğitim tarih/etiketlerinden hesaplanır (sızıntı yok)
            sw = (
                compute_time_decay_weights(dates_series.iloc[train_idx], half_life_days)
                if half_life_days and half_life_days > 0
                else None
            )
            model = xgb.XGBClassifier(
                **params, **FIXED_PARAMS, **class_weight_params(y_train, balance_classes)
            )
            model.fit(X.iloc[train_idx], y_train, sample_weight=sw)
            proba = model.predict_proba(X.iloc[val_idx])[:, 1]
            eval_res = metrics.evaluate(y.iloc[val_idx], proba)
            if metric == "composite":
                auc = eval_res["roc_auc"]
                bal = eval_res["balanced_accuracy"]
                fold_score = 0.5 * auc + 0.5 * bal if not np.isnan(auc) else bal
            else:
                fold_score = eval_res[metric]
            scores.append(fold_score)

            # Kötü giden denemeleri erkenden buda
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        mean_score = float(np.mean(scores))
        if log_mlflow:
            mlflow_tracking.log_optuna_trial(
                trial_number=trial.number,
                params=params,
                score=mean_score,
                metric_name=metric,
            )
        return mean_score

    return objective


def run_study(
    X,
    y,
    dates,
    n_trials=50,
    n_splits=3,
    seed=42,
    timeout=None,
    metric="accuracy",
    balance_classes=False,
    log_mlflow=False,
    half_life_days: float | None = None,
):
    """
    Optuna çalışmasını başlatır ve tamamlanmış study nesnesini döndürür.
    En iyi parametreler: study.best_params
    """
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    study.set_user_attr("metric", metric)
    study.set_user_attr("balance_classes", balance_classes)
    study.set_user_attr("half_life_days", half_life_days)
    # Mevcut manuel parametreleri ilk deneme olarak ekle (baseline)
    study.enqueue_trial(DEFAULT_PARAMS)
    study.optimize(
        make_objective(
            X,
            y,
            dates,
            n_splits,
            metric,
            balance_classes,
            log_mlflow=log_mlflow,
            half_life_days=half_life_days,
        ),
        n_trials=n_trials,
        timeout=timeout,
    )
    return study
