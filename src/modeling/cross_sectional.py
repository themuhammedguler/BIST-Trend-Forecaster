"""BIST 100 Fırsat Radarı için Kesitsel Göreceli Alfa (Cross-Sectional Alpha) Modeli.

Tekil yön modelinde toplam varyansın ~%96'sı piyasa-geneli ve takvim özniteliklerinden
geldiği için aynı gün içindeki 100 hisse dar bir banda sıkışır. Bu modül, yalnızca
hisseye özgü teknik göstergeler ve günlük kesitsel yüzdelik sıralamalarla (rank)
'ertesi gün BIST 100 medyan getirisini yenme' (outperformance) olasılığını üretir.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score

from src.core import config
from src.data import features, ingestion
from src.quant import signals

logger = logging.getLogger(__name__)

DEFAULT_Z_THRESHOLD = 0.85

MARKET_WIDE_FEATURES = {
    "day_of_week",
    "month",
    "xu100_ret",
    "xu100_trend_20",
    "usdtry_change",
}
STOCK_FEATURES = [f for f in config.FEATURES if f not in MARKET_WIDE_FEATURES]
RANK_BASE_FEATURES = [
    "rsi",
    "roc_5",
    "dist_high_20",
    "rel_strength_bist",
    "vol_ratio",
    "ret_vol_10",
]
CS_FEATURES = STOCK_FEATURES + [f"{c}_rank" for c in RANK_BASE_FEATURES]

SCANNER_MODEL_PATH = os.path.join(os.path.dirname(config.MODEL_PATH), "xgb_scanner_alpha.json")
SCANNER_META_PATH = os.path.join(os.path.dirname(config.MODEL_PATH), "xgb_scanner_alpha_meta.json")


def add_cross_sectional_ranks(df: pd.DataFrame, group_by_date: bool = True) -> pd.DataFrame:
    """Seçili hisse göstergelerinin aynı gün içindeki [0, 1] yüzdelik sıralamasını ekler."""
    out = df.copy()
    use_groups = group_by_date and "Date" in out.columns and out["Date"].nunique() > 1
    for col in RANK_BASE_FEATURES:
        rank_col = f"{col}_rank"
        if col not in out.columns:
            out[rank_col] = 0.5
            continue
        if use_groups:
            out[rank_col] = out.groupby("Date")[col].rank(pct=True).fillna(0.5)
        else:
            out[rank_col] = out[col].rank(pct=True).fillna(0.5)
    return out


def train_cross_sectional_model(
    raw_df: pd.DataFrame | None = None,
    cutoff_date: str = "2026-02-06",
    save: bool = True,
) -> tuple[xgb.XGBClassifier, dict[str, Any]]:
    """Kesitsel Göreceli Alfa XGBoost modelini sıfır look-ahead ile eğitir ve doğrular."""
    if raw_df is None:
        raw_df = ingestion.load_dataset(config.DATA_PATH)

    dt = pd.to_datetime(raw_df["Date"])
    sub = raw_df[dt >= "2021-01-01"].copy()
    feat_df = features.add_features(sub, drop_incomplete_target=False)
    feat_df = feat_df.sort_values(["ticker", "Date"]).reset_index(drop=True)
    feat_df["next_ret"] = feat_df.groupby("ticker")["close"].shift(-1) / feat_df["close"] - 1.0
    feat_df = feat_df.dropna(subset=["next_ret"] + STOCK_FEATURES).copy()

    feat_df["med_ret"] = feat_df.groupby("Date")["next_ret"].transform("median")
    feat_df["target_cs"] = (feat_df["next_ret"] > feat_df["med_ret"]).astype(int)
    feat_df = add_cross_sectional_ranks(feat_df, group_by_date=True)

    cutoff_ts = pd.to_datetime(cutoff_date)
    train_df = feat_df[feat_df["Date"] < cutoff_ts]
    test_df = feat_df[feat_df["Date"] >= cutoff_ts].copy()

    model = xgb.XGBClassifier(
        n_estimators=220,
        max_depth=3,
        min_child_weight=40,
        reg_lambda=10.0,
        reg_alpha=1.5,
        learning_rate=0.03,
        subsample=0.75,
        colsample_bytree=0.7,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(train_df[CS_FEATURES], train_df["target_cs"])

    probs_oos = model.predict_proba(test_df[CS_FEATURES])[:, 1]
    test_df["p_cs"] = probs_oos
    oos_auc = float(roc_auc_score(test_df["target_cs"], probs_oos))
    oos_acc = float(accuracy_score(test_df["target_cs"], (probs_oos >= 0.5).astype(int)))

    ics: list[float] = []
    top10_rets: list[float] = []
    bot10_rets: list[float] = []
    for _, grp in test_df.groupby("Date"):
        if len(grp) < 40:
            continue
        ic, _ = spearmanr(grp["p_cs"], grp["next_ret"])
        if np.isfinite(ic):
            ics.append(float(ic))
        gs = grp.sort_values("p_cs", ascending=False)
        top10_rets.append(float(gs.head(10)["next_ret"].mean()))
        bot10_rets.append(float(gs.tail(10)["next_ret"].mean()))

    top10_cum = (float(np.prod(1.0 + np.array(top10_rets))) - 1.0) * 100.0 if top10_rets else 0.0
    bot10_cum = (float(np.prod(1.0 + np.array(bot10_rets))) - 1.0) * 100.0 if bot10_rets else 0.0

    daily_std_pp = float(test_df.groupby("Date")["p_cs"].std().mean() * 100.0)
    daily_range_pp = float(
        (test_df.groupby("Date")["p_cs"].max() - test_df.groupby("Date")["p_cs"].min()).mean()
        * 100.0
    )

    meta: dict[str, Any] = {
        "model_type": "cross_sectional_alpha",
        "target": "next_ret > daily_median_ret",
        "cutoff_date": cutoff_date,
        "features": CS_FEATURES,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "oos_auc": round(oos_auc, 4),
        "oos_accuracy": round(oos_acc, 4),
        "mean_daily_rank_ic": round(float(np.mean(ics)) if ics else 0.0, 4),
        "daily_std_pp": round(daily_std_pp, 2),
        "daily_range_pp": round(daily_range_pp, 2),
        "top10_vs_bot10_spread_pct": round(top10_cum - bot10_cum, 2),
    }

    if save:
        os.makedirs(os.path.dirname(SCANNER_MODEL_PATH), exist_ok=True)
        model.save_model(SCANNER_MODEL_PATH)
        with open(SCANNER_META_PATH, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        load_cross_sectional_model.cache_clear()

    return model, meta


@lru_cache(maxsize=1)
def load_cross_sectional_model() -> xgb.XGBClassifier | None:
    """Eğitilmiş kesitsel tarama modelini diskten bir kez yükler."""
    if not os.path.exists(SCANNER_MODEL_PATH):
        return None
    try:
        m = xgb.XGBClassifier()
        m.load_model(SCANNER_MODEL_PATH)
        return m
    except Exception as exc:
        logger.warning("Kesitsel alfa modeli yüklenemedi: %s", exc)
        return None


def score_cross_sectional_snapshot(
    latest_feat_df: pd.DataFrame,
    model: xgb.XGBClassifier,
) -> np.ndarray:
    """Tek günlük BIST 100 kesitinde her hisse için endeksi yenme olasılığını hesaplar."""
    ranked = add_cross_sectional_ranks(latest_feat_df, group_by_date=False)
    for col in CS_FEATURES:
        if col not in ranked.columns:
            ranked[col] = 0.0
    X = ranked[CS_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return model.predict_proba(X)[:, 1]


def compute_cross_sectional_signals(
    probs: np.ndarray | pd.Series,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> pd.DataFrame:
    """Günlük kesitteki ham olasılıkları Z-skoru ve 0–100 yüzdelik sıraya dönüştürür.

    Sabit olasılık eşikleri yerine kesitsel dağılımın standart sapmasına göre:
      - z_score >= +z_threshold -> signals.UP (Alım / Yükseliş)
      - z_score <= -z_threshold -> signals.DOWN (Risk / Düşüş)
      - arası -> signals.NEUTRAL (Nötr)
    """
    arr = np.asarray(probs, dtype=float).ravel()
    n = len(arr)
    if n == 0:
        return pd.DataFrame(columns=["raw_prob", "z_score", "percentile", "signal_code"])

    mean_p = float(np.mean(arr))
    std_p = float(np.std(arr))
    if std_p < 1e-6 or n < 3:
        z_scores = np.zeros(n, dtype=float)
    else:
        z_scores = np.clip((arr - mean_p) / std_p, -3.5, 3.5)

    pct_series = pd.Series(arr).rank(pct=True, method="average") * 100.0
    sig_codes = [
        signals.UP if z >= z_threshold else (signals.DOWN if z <= -z_threshold else signals.NEUTRAL)
        for z in z_scores
    ]
    return pd.DataFrame(
        {
            "raw_prob": arr,
            "z_score": np.round(z_scores, 3),
            "percentile": np.round(pct_series.to_numpy(dtype=float), 1),
            "signal_code": sig_codes,
        }
    )


def compute_distribution_stats(
    probs: np.ndarray | pd.Series,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> dict[str, Any]:
    """Kesit olasılıklarının dağılım özetini (min, max, mean, std, kantiller) döner."""
    arr = np.asarray(probs, dtype=float).ravel()
    if len(arr) == 0:
        return {
            "method": "cross_sectional_zscore",
            "z_threshold": round(float(z_threshold), 2),
            "min": 0.5,
            "max": 0.5,
            "mean": 0.5,
            "std": 0.0,
            "q10": 0.5,
            "q25": 0.5,
            "q50": 0.5,
            "q75": 0.5,
            "q90": 0.5,
        }
    q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "method": "cross_sectional_zscore",
        "z_threshold": round(float(z_threshold), 2),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "q10": round(float(q10), 4),
        "q25": round(float(q25), 4),
        "q50": round(float(q50), 4),
        "q75": round(float(q75), 4),
        "q90": round(float(q90), 4),
    }


if __name__ == "__main__":
    _, summary = train_cross_sectional_model()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
