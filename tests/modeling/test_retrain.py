# tests/test_retrain.py - Model yeniden eğitimi ve kalite kapısı testleri (#20)
import os

import pytest

from src.core import config
from src.modeling import train as model_train

pytestmark = pytest.mark.skipif(not os.path.exists(config.DATA_PATH), reason="veri seti yok")


def test_train_model_aborts_when_accuracy_below_threshold(small_dataset):
    """Model doğruluğu belirlenen kalite eşiğinin altındaysa model
    kaydedilmeden hata fırlatılmalıdır."""
    with pytest.raises(ValueError, match="minimum kalite eşiğinin"):
        model_train.train_model(min_accuracy=0.999)

    # Model ve metaveri dosyası yazılmamalı
    assert not os.path.exists(config.MODEL_PATH)
    assert not os.path.exists(config.MODEL_META_PATH)


def test_train_model_succeeds_when_accuracy_meets_threshold(small_dataset):
    """Model doğruluğu kalite eşiğini aştığında başarıyla kaydedilmelidir."""
    model, acc = model_train.train_model(min_accuracy=0.40)
    assert acc >= 0.40
    assert os.path.exists(config.MODEL_PATH)
    assert os.path.exists(config.MODEL_META_PATH)


def test_rejected_challenger_preserves_champion_and_refreshes_metadata(small_dataset, monkeypatch):
    """Challenger reddedildiğinde mevcut Champion ağırlıkları korunmalı, ancak
    meta-veri dosyası güncel test kesitindeki gerçek Champion skorlarıyla yenilenmelidir."""
    import pandas as pd
    import xgboost as xgb

    from src.data import features
    from src.mlops import promotion as model_promotion
    from src.modeling import metadata as model_metadata
    from src.modeling import metrics

    # 1. İlk Champion modelini eğit ve kaydet
    model_train.train_model(min_accuracy=0.30, enable_mlflow=False)
    orig_model_bytes = open(config.MODEL_PATH, "rb").read()
    orig_meta = model_metadata.load_metadata(config.MODEL_META_PATH)
    assert orig_meta is not None

    # Meta-veriyi eski bir tarih kesimiyle simüle et (yeni veri eklenmiş gibi)
    stale_meta = dict(orig_meta)
    stale_meta["data_cutoff_date"] = "2020-01-01"
    stale_meta["trained_at"] = "2026-01-01T00:00:00+00:00"
    model_metadata.save_metadata(stale_meta, config.MODEL_META_PATH)

    # 2. Challenger'ın reddedileceği bir terfi kararı zorla
    def fake_reject(champion_model, challenger_model, X_test, y_test, **kwargs):
        return model_promotion.PromotionDecision(
            promoted=False,
            status="challenger-rejected",
            reason="Test amaçlı reddedildi",
            challenger_scores={"accuracy": 0.50, "roc_auc": 0.50},
            challenger_composite=0.50,
            champion_scores={"accuracy": 0.60, "roc_auc": 0.60},
            champion_composite=0.60,
            delta_composite=-0.10,
        )

    monkeypatch.setattr(model_promotion, "evaluate_champion_vs_challenger", fake_reject)
    monkeypatch.setattr(model_train.model_promotion, "evaluate_champion_vs_challenger", fake_reject)

    model_train.train_model(min_accuracy=0.30, enable_mlflow=False)

    # 3. Champion ağırlıkları değişmemiş olmalı
    assert open(config.MODEL_PATH, "rb").read() == orig_model_bytes

    # 4. Meta-veri güncel kesim ve gerçek Champion ölçümleriyle senkronize olmalı
    refreshed = model_metadata.load_metadata(config.MODEL_META_PATH)
    assert refreshed is not None
    assert refreshed["trained_at"] == "2026-01-01T00:00:00+00:00"

    champ = xgb.XGBClassifier()
    champ.load_model(config.MODEL_PATH)
    from src.data import ingestion

    processed = features.add_features(ingestion.load_dataset(config.DATA_PATH))
    X_train, X_test, _, y_test, _, cutoff = model_train.get_temporal_split(
        processed, refreshed["features"]
    )
    measured = metrics.evaluate(y_test, champ.predict_proba(X_test)[:, 1])

    assert refreshed["data_cutoff_date"] == pd.to_datetime(cutoff).strftime("%Y-%m-%d")
    assert (refreshed["train_rows"], refreshed["test_rows"]) == (len(X_train), len(X_test))
    assert refreshed["test_accuracy"] == round(measured["accuracy"], 4)
    for key, val in refreshed["metrics"].items():
        assert val == round(measured[key], 4), key
