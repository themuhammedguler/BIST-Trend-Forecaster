# src/modeling/train.py
import argparse
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report

try:
    from src.core import config
    from src.data import features, ingestion
    from src.data import validation as data_validation
    from src.mlops import mlflow_tracking
    from src.mlops import promotion as model_promotion
    from src.modeling import ensemble, metrics
    from src.modeling import metadata as model_metadata
    from src.modeling import tune as tune_module
except ImportError:
    from src.core import config
    from src.data import features, ingestion
    from src.data import validation as data_validation
    from src.mlops import mlflow_tracking
    from src.mlops import promotion as model_promotion
    from src.modeling import ensemble, metrics
    from src.modeling import metadata as model_metadata
    from src.modeling import tune as tune_module


def get_temporal_split(df_processed, features_list, train_ratio=0.9):
    """
    Veriyi benzersiz tarihlere göre (walk-forward mantığıyla) eğitim ve test setlerine ayırır.

    Tüm hisselerin belirli bir tarihten önceki verilerini eğitim, o tarih ve sonrasındaki
    verilerini ise test seti yapar. Böylece 'look-ahead bias' ve hisse bazlı veri sızıntısı
    (data leakage) engellenir.
    """
    unique_dates = np.sort(df_processed["Date"].unique())
    if len(unique_dates) < 2:
        raise ValueError(
            "Zaman serisi ayrımı (temporal split) için en az 2 farklı tarih gereklidir."
        )

    cutoff_index = max(1, min(int(len(unique_dates) * train_ratio), len(unique_dates) - 1))
    cutoff_date = unique_dates[cutoff_index]

    train_mask = df_processed["Date"] < cutoff_date
    test_mask = df_processed["Date"] >= cutoff_date

    X_train = df_processed.loc[train_mask, features_list].reset_index(drop=True)
    X_test = df_processed.loc[test_mask, features_list].reset_index(drop=True)
    y_train = df_processed.loc[train_mask, "target"].reset_index(drop=True)
    y_test = df_processed.loc[test_mask, "target"].reset_index(drop=True)
    dates_train = df_processed.loc[train_mask, "Date"].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, dates_train, cutoff_date


def train_horizon_models(
    df_processed: pd.DataFrame,
    models_dir: str,
    params: dict | None = None,
    balance_classes: bool = False,
    half_life_days: float | None = None,
) -> dict[str, float]:
    """5 Günlük (1 Hafta) ve 20 Günlük (1 Ay) çoklu vade XGBoost modellerini eğitir ve kaydeder."""
    os.makedirs(models_dir, exist_ok=True)
    xgb_params = dict(params if params is not None else tune_module.DEFAULT_PARAMS)
    horizon_Map = {
        "5d": ("xgb_5d_model.json", 5),
        "20d": ("xgb_20d_model.json", 20),
    }
    accuracies: dict[str, float] = {}

    df_sorted = df_processed.sort_values(by=["ticker", "Date"]).copy()
    for h_key, (filename, days) in horizon_Map.items():
        future_close = df_sorted.groupby("ticker")["close"].shift(-days)
        valid_mask = future_close.notna()
        df_h = df_sorted.loc[valid_mask].copy()
        df_h["target"] = (future_close.loc[valid_mask] > df_h["close"]).astype(int)

        X_tr, X_te, y_tr, y_te, dates_tr, _ = get_temporal_split(
            df_h, config.FEATURES, train_ratio=0.9
        )
        sw_h = (
            tune_module.compute_time_decay_weights(dates_tr, half_life_days)
            if half_life_days and half_life_days > 0
            else None
        )
        w_params = tune_module.class_weight_params(y_tr, balance_classes)
        h_model = xgb.XGBClassifier(**xgb_params, **tune_module.FIXED_PARAMS, **w_params)
        print(f"Çoklu vade ({h_key} / {days} iş günü) XGBoost modeli eğitiliyor...")
        h_model.fit(X_tr, y_tr, sample_weight=sw_h)

        h_proba = h_model.predict_proba(X_te)[:, 1]
        h_acc = float(metrics.evaluate(y_te, h_proba)["accuracy"])
        accuracies[h_key] = h_acc

        out_path = os.path.join(models_dir, filename)
        if hasattr(h_model, "save_model"):
            h_model.save_model(out_path)
        elif hasattr(h_model, "booster_") and hasattr(h_model.booster_, "save_model"):
            h_model.booster_.save_model(out_path)
        print(f"✅ {h_key} modeli kaydedildi: {out_path} (Test Doğruluğu: {h_acc:.4f})")

    return accuracies


def train_model(
    tune=False,
    n_trials=50,
    metric="accuracy",
    balance_classes=False,
    min_accuracy=None,
    model_type="xgb",
    include_ensemble=False,
    include_horizons=False,
    force_promote=False,
    enable_mlflow=True,
    mlflow_tracking_uri=None,
    experiment_history_path=None,
    half_life_days: float | None = None,
):
    # 1. Veriyi Yükle ve Pandera Şeması ile Doğrula
    print("Veri yükleniyor...")
    df = ingestion.load_dataset(config.DATA_PATH)
    data_validation.validate_ohlcv_frame(df, context="training")
    print("✅ Pandera OHLCV şema doğrulaması başarılı.")

    # 2. Feature Engineering ve Öznitelik Doğrulaması
    print("Feature Engineering uygulanıyor...")
    df_processed = features.add_features(df)
    data_validation.validate_features_frame(df_processed, context="training_features")
    print(f"✅ Pandera {len(config.FEATURES)}-öznitelik kalite doğrulaması başarılı.")

    # 3. Eğitim Seti Hazırlığı
    # Geleceği görmeyi engellemek için tarihsel kesim yapıyoruz (TimeSeries Split mantığı)
    X_train, X_test, y_train, y_test, dates_train, cutoff_date = get_temporal_split(
        df_processed, config.FEATURES, train_ratio=0.9
    )

    cutoff_str = pd.to_datetime(cutoff_date).strftime("%Y-%m-%d")
    train_start = pd.to_datetime(dates_train.min()).strftime("%Y-%m-%d")
    train_end = pd.to_datetime(dates_train.max()).strftime("%Y-%m-%d")
    test_dates = df_processed.loc[df_processed["Date"] >= cutoff_date, "Date"]
    test_start = pd.to_datetime(test_dates.min()).strftime("%Y-%m-%d")
    test_end = pd.to_datetime(test_dates.max()).strftime("%Y-%m-%d")

    print(f"Tarih Kesimi (Cutoff): {cutoff_str}")
    print(f"Eğitim Verisi: {X_train.shape} (Tarih Aralığı: {train_start} - {train_end})")
    print(f"Test Verisi: {X_test.shape} (Tarih Aralığı: {test_start} - {test_end})")
    for name, y_part in (("Eğitim", y_train), ("Test", y_test)):
        dist = metrics.class_distribution(y_part)
        print(f"{name} Sınıf Dağılımı: Yükseliş %{dist[1] * 100:.1f} / Düşüş %{dist[0] * 100:.1f}")

    # Mevcut canlı Champion modelini kaydetmeden önce yükle (Head-to-Head yarış için)
    champion_model = model_promotion.load_champion_model(config.MODEL_PATH)
    sample_weight = (
        tune_module.compute_time_decay_weights(dates_train, half_life_days)
        if half_life_days and half_life_days > 0
        else None
    )
    if sample_weight is not None:
        print(
            f"⏱️ Zaman ağırlıklı eğitim etkin (half_life_days={half_life_days}, "
            f"ağırlık aralığı: {sample_weight.min():.3f} - {sample_weight.max():.3f})"
        )
    run_name = f"retrain-{model_type}-{cutoff_str}"

    with mlflow_tracking.start_run_if_enabled(
        enabled=enable_mlflow,
        run_name=run_name,
        tracking_uri=mlflow_tracking_uri,
        tags={"model_type": model_type, "cutoff_date": cutoff_str},
    ):
        # 4. Model Tanımlama ve Eğitim (XGBoost / LightGBM / CatBoost / Ensemble)
        df_comparison = None
        oof_weights: dict[str, float] | None = None
        oof_temp: float = 1.0
        if model_type == "ensemble":
            print("Çoklu model ve topluluk (XGBoost + LightGBM + CatBoost) eğitiliyor...")
            oof_weights, oof_temp = ensemble.optimize_ensemble_weights_oof(
                X_train, y_train, dates_train, half_life_days=half_life_days
            )
            print(f"⚖️ OOF Optimal Ağırlıklar: {oof_weights} | Temperature: {oof_temp:.4f}")
            trained_models, df_comparison = ensemble.evaluate_models_comparison(
                X_train,
                y_train,
                X_test,
                y_test,
                weights=oof_weights,
                sample_weight=sample_weight,
                temperature=oof_temp,
            )
            print("\n📊 Çoklu Model Karşılaştırma Karnesi:")
            print(df_comparison.to_string(index=False))
            model = trained_models["xgboost"]
        elif model_type == "lgbm":
            print("LightGBM modeli eğitiliyor...")
            model = ensemble.build_lgbm_classifier()
            model.fit(X_train, y_train, sample_weight=sample_weight)
        elif model_type == "catboost":
            print("CatBoost modeli eğitiliyor...")
            model = ensemble.build_catboost_classifier()
            model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            # Varsayılan: XGBoost
            params = dict(tune_module.DEFAULT_PARAMS)
            if tune:
                print(
                    f"Optuna ile hiperparametre optimizasyonu "
                    f"({n_trials} deneme, hedef: {metric})..."
                )
                study = tune_module.run_study(
                    X_train,
                    y_train,
                    dates_train,
                    n_trials=n_trials,
                    metric=metric,
                    balance_classes=balance_classes,
                    log_mlflow=enable_mlflow,
                    half_life_days=half_life_days,
                )
                print(f"En iyi CV skoru ({metric}): {study.best_value:.4f}")
                print(f"En iyi parametreler: {study.best_params}")
                params = study.best_params

            weight_params = tune_module.class_weight_params(y_train, balance_classes)
            if weight_params:
                spw = weight_params["scale_pos_weight"]
                print(f"Sınıf ağırlıklandırma: scale_pos_weight={spw:.4f}")
            model = xgb.XGBClassifier(**params, **tune_module.FIXED_PARAMS, **weight_params)

            print("XGBoost modeli eğitiliyor...")
            model.fit(X_train, y_train, sample_weight=sample_weight)

        # 5. Değerlendirme
        proba = model.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        scores = metrics.evaluate(y_test, proba)
        ext_scores = metrics.evaluate_extended(y_test, proba)
        acc = scores["accuracy"]
        print(f"\n🎯 Model Doğruluğu (Test Seti): {acc:.4f}")
        print(f"Dengeli Doğruluk (Balanced Accuracy): {scores['balanced_accuracy']:.4f}")
        print(f"ROC-AUC: {scores['roc_auc']:.4f}")
        print(f"Log Loss: {scores['log_loss']:.4f}")
        print(f"Kesinlik (Precision, Yükseliş): {scores['precision']:.4f}")
        print(f"Duyarlılık (Recall, Yükseliş): {ext_scores['recall']:.4f}")
        print(f"F1-Skoru (Yükseliş / Macro): {ext_scores['f1']:.4f} / {ext_scores['f1_macro']:.4f}")
        print("\nSınıflandırma Raporu:")
        print(classification_report(y_test, preds))

        # Feature Importance (PDF Maddesi: Model Evaluation)
        importance = dict(zip(config.FEATURES, model.feature_importances_))
        print("\nÖnem Düzeyleri:")
        for k, v in sorted(importance.items(), key=lambda item: item[1], reverse=True):
            print(f"{k}: {v:.4f}")

        # Kalite Kapısı 1: Minimum doğruluk eşiği kontrolü (#20)
        if min_accuracy is not None and acc < min_accuracy:
            raise ValueError(
                f"Model doğruluğu ({acc:.4f}) belirlenen minimum kalite eşiğinin "
                f"({min_accuracy:.4f}) altında kaldı. Model kaydedilmedi."
            )

        # Kalite Kapısı 2: Head-to-Head Champion vs. Challenger Terfi Kontrolü
        decision = model_promotion.evaluate_champion_vs_challenger(
            champion_model=champion_model,
            challenger_model=model,
            X_test=X_test,
            y_test=y_test,
            force_promote=force_promote,
        )
        print(f"\n🏆 Champion vs. Challenger Kararı: [{decision.status.upper()}] {decision.reason}")

        models_dir = os.path.dirname(config.MODEL_PATH)
        horizon_accuracies: dict[str, float] | None = None
        artifact_paths: list[str] = []

        # 6. Terfi Onaylandıysa Modeli ve Meta-verisini Kaydet
        if decision.promoted:
            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            if model_type == "ensemble":
                ensemble.save_ensemble_models(
                    trained_models,
                    models_dir,
                    comparison_df=df_comparison,
                    weights=oof_weights,
                    temperature=oof_temp,
                )

            if hasattr(model, "save_model"):
                model.save_model(config.MODEL_PATH)
            elif hasattr(model, "booster_") and hasattr(model.booster_, "save_model"):
                model.booster_.save_model(config.MODEL_PATH)

            print(f"\n✅ Model kaydedildi: {config.MODEL_PATH}")

            model_params = params if "params" in locals() else {"model_type": model_type}
            meta = model_metadata.build_metadata(
                cutoff_date=cutoff_str,
                train_rows=len(X_train),
                test_rows=len(X_test),
                test_accuracy=acc,
                metrics=scores,
                features=config.FEATURES,
                best_params=model_params,
                version="1.0",
            )
            model_metadata.save_metadata(meta, config.MODEL_META_PATH)
            print(f"✅ Model meta-verisi kaydedildi: {config.MODEL_META_PATH}")
            artifact_paths.append(config.MODEL_META_PATH)

            # Canlı Streamlit MLOps vitrini için Champion grafiklerini kaydet (models/plots/)
            plots_dir = os.path.join(models_dir, "plots")
            try:
                mlflow_tracking.generate_evaluation_plots(y_test, proba, importance, plots_dir)
                print(f"✅ Champion değerlendirme grafikleri kaydedildi: {plots_dir}")
            except Exception as exc:
                print(f"⚠️ Değerlendirme grafikleri üretilemedi: {exc}")

            # 7. İsteğe Bağlı: Topluluk (LightGBM + CatBoost + Ensemble) Eğitimi
            if include_ensemble and model_type != "ensemble":
                print("\nÇoklu model topluluğu (LightGBM + CatBoost + Ensemble) güncelleniyor...")
                active_xgb_params = params if "params" in locals() else None
                oof_weights, oof_temp = ensemble.optimize_ensemble_weights_oof(
                    X_train,
                    y_train,
                    dates_train,
                    xgb_params=active_xgb_params,
                    half_life_days=half_life_days,
                )
                print(f"⚖️ OOF Optimal Ağırlıklar: {oof_weights} | Temperature: {oof_temp:.4f}")
                trained_models, df_comparison = ensemble.evaluate_models_comparison(
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    weights=oof_weights,
                    sample_weight=sample_weight,
                    xgb_params=active_xgb_params,
                    temperature=oof_temp,
                )
                print("\n📊 Çoklu Model Karşılaştırma Karnesi:")
                print(df_comparison.to_string(index=False))
                remaining_models = {k: v for k, v in trained_models.items() if k != "xgboost"}
                ensemble.save_ensemble_models(
                    remaining_models,
                    models_dir,
                    comparison_df=df_comparison,
                    weights=oof_weights,
                    temperature=oof_temp,
                )
                for fname in ("ensemble_meta.json", "ensemble_weights.json"):
                    fpath = os.path.join(models_dir, fname)
                    if os.path.exists(fpath):
                        artifact_paths.append(fpath)

            # 8. İsteğe Bağlı: Çoklu Vade (5G ve 20G) Modellerinin Eğitimi
            if include_horizons:
                print("\nÇoklu vade (5G ve 20G) modelleri güncelleniyor...")
                active_params = params if "params" in locals() else None
                horizon_accuracies = train_horizon_models(
                    df_processed,
                    models_dir=models_dir,
                    params=active_params,
                    balance_classes=balance_classes,
                    half_life_days=half_life_days,
                )
        else:
            model_params = params if "params" in locals() else {"model_type": model_type}
            print("🛡️ Mevcut canlı Champion ağırlıkları diskte korundu (yeni model yazılmadı).")
            # Veri seti güncellendiğinde mevcut Champion'ın yeni zamansal test kesitindeki
            # gerçek ölçümlerini meta-veri ve grafiklere yansıt (UI ve CI tutarlılığı için).
            if champion_model is not None and decision.champion_scores is not None:
                existing_meta = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
                booster_features = (
                    list(champion_model.get_booster().feature_names)
                    if hasattr(champion_model, "get_booster")
                    and champion_model.get_booster().feature_names
                    else None
                )
                champ_features = (
                    existing_meta.get("features") or booster_features or list(config.FEATURES)
                )
                X_champ_aligned = features.align_model_features(champion_model, X_test)
                champ_proba = champion_model.predict_proba(X_champ_aligned)[:, 1]
                champ_eval_scores = metrics.evaluate(y_test, champ_proba)
                refreshed_meta = model_metadata.build_metadata(
                    cutoff_date=cutoff_str,
                    train_rows=len(X_train),
                    test_rows=len(X_test),
                    test_accuracy=champ_eval_scores["accuracy"],
                    metrics=champ_eval_scores,
                    features=champ_features,
                    best_params=existing_meta.get("best_params") or {"model_type": "xgboost"},
                    version=existing_meta.get("version", "1.0"),
                    trained_at=existing_meta.get("trained_at"),
                )
                model_metadata.save_metadata(refreshed_meta, config.MODEL_META_PATH)
                print(
                    "✅ Mevcut Champion meta-verisi güncel test kesitine göre yenilendi: "
                    f"{config.MODEL_META_PATH} "
                    f"(Kesim: {cutoff_str}, Doğruluk: {champ_eval_scores['accuracy']:.4f})"
                )
                artifact_paths.append(config.MODEL_META_PATH)

                plots_dir = os.path.join(models_dir, "plots")
                try:
                    champ_imp = (
                        dict(zip(champ_features, champion_model.feature_importances_))
                        if hasattr(champion_model, "feature_importances_")
                        else importance
                    )
                    mlflow_tracking.generate_evaluation_plots(
                        y_test, champ_proba, champ_imp, plots_dir
                    )
                except Exception as exc:
                    print(f"⚠️ Champion değerlendirme grafikleri yenilenemedi: {exc}")

        # 9. MLflow Kayıt + Hafif JSON Deney Tarihçesi
        mlflow_info = mlflow_tracking.log_training_run_details(
            model=model,
            X_test=X_test,
            y_test=y_test,
            proba=proba,
            params=model_params,
            ext_scores=ext_scores,
            cutoff_date=cutoff_str,
            train_rows=len(X_train),
            test_rows=len(X_test),
            promotion_decision=decision,
            feature_importances=importance,
            ensemble_comparison=df_comparison,
            horizon_accuracies=horizon_accuracies,
            artifact_paths=artifact_paths,
        )

        ens_acc_val = None
        if df_comparison is not None and not df_comparison.empty:
            ens_rows = df_comparison[df_comparison["Model"] == "Topluluk (Ensemble)"]
            if not ens_rows.empty:
                ens_acc_val = round(float(ens_rows["Doğruluk (Accuracy)"].iloc[0]), 4)

        history_entry = {
            "cutoff_date": cutoff_str,
            "model_type": model_type,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "promoted": decision.promoted,
            "status": decision.status,
            "reason": decision.reason,
            "accuracy": round(float(ext_scores["accuracy"]), 4),
            "balanced_accuracy": round(float(ext_scores["balanced_accuracy"]), 4),
            "precision": round(float(ext_scores["precision"]), 4),
            "recall": round(float(ext_scores["recall"]), 4),
            "f1": round(float(ext_scores["f1"]), 4),
            "f1_macro": round(float(ext_scores["f1_macro"]), 4),
            "roc_auc": round(float(ext_scores["roc_auc"]), 4),
            "log_loss": round(float(ext_scores["log_loss"]), 4),
            "composite_score": decision.challenger_composite,
            "champion_composite": decision.champion_composite,
            "delta_composite": decision.delta_composite,
            "ensemble_accuracy": ens_acc_val,
            "horizon_5d_accuracy": (
                round(float(horizon_accuracies["5d"]), 4)
                if horizon_accuracies and "5d" in horizon_accuracies
                else None
            ),
            "horizon_20d_accuracy": (
                round(float(horizon_accuracies["20d"]), 4)
                if horizon_accuracies and "20d" in horizon_accuracies
                else None
            ),
            "mlflow_run_id": mlflow_info.get("run_id"),
            "registered_version": mlflow_info.get("registered_version"),
        }
        mlflow_tracking.append_experiment_history(history_entry, path=experiment_history_path)

    return model, acc


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="BIST Makine Öğrenmesi Model Eğitimi")
    parser.add_argument(
        "--model",
        choices=["xgb", "lgbm", "catboost", "ensemble"],
        default="xgb",
        help="Eğitilecek model mimarisi (xgb, lgbm, catboost, ensemble)",
    )
    parser.add_argument(
        "--tune", action="store_true", help="Optuna ile hiperparametre optimizasyonu yap"
    )
    parser.add_argument("--n-trials", type=int, default=50, help="Optuna deneme sayısı")
    parser.add_argument(
        "--metric",
        choices=tune_module.METRICS,
        default="accuracy",
        help="Optuna'nın maksimize edeceği CV metriği",
    )
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="Sınıf oranına göre scale_pos_weight ile ağırlıklandır",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Modelin kaydedilmesi için gereken minimum test doğruluğu eşiği (örn: 0.50)",
    )
    parser.add_argument(
        "--include-ensemble",
        action="store_true",
        help="Ana modele ek olarak LightGBM, CatBoost ve ensemble_meta.json dosyalarını da eğit",
    )
    parser.add_argument(
        "--include-horizons",
        action="store_true",
        help="1 günlük modele ek olarak 5 günlük (1H) ve 20 günlük (1A) modelleri de eğit",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="Champion vs. Challenger kapısını aşarak yeni modeli zorunlu terfi ettir",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="MLflow deney ve Model Registry loglamasını devre dışı bırak",
    )
    parser.add_argument(
        "--half-life-days",
        type=float,
        default=tune_module.DEFAULT_HALF_LIFE_DAYS,
        help="Üstel zaman ağırlıklı eğitim yarı ömrü (gün; 0 ise kapalı, varsayılan: 730)",
    )
    args = parser.parse_args()
    train_model(
        tune=args.tune,
        n_trials=args.n_trials,
        metric=args.metric,
        balance_classes=args.balance_classes,
        min_accuracy=args.min_accuracy,
        model_type=args.model,
        include_ensemble=args.include_ensemble,
        include_horizons=args.include_horizons,
        force_promote=args.force_promote,
        enable_mlflow=not args.no_mlflow,
        half_life_days=args.half_life_days if args.half_life_days > 0 else None,
    )
