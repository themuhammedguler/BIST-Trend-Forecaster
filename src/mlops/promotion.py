# src/mlops/promotion.py
"""Champion vs. Challenger Head-to-Head Model Terfi Kapısı (MLOps Promotion Gate).

Yeni eğitilen aday modeli (Challenger), mevcut üretim modeliyle (Champion)
AYNI güncel zaman serisi test kesiti (X_test, y_test) üzerinde yarıştırır.
Bileşik kalite skorunda (0.5 * ROC-AUC + 0.5 * Accuracy) belirlenen tazelik
toleransı içinde kalan veya Champion'ı geçen aday otomatik terfi eder; aksi
hâlde mevcut canlı model korunur ve aday reddedilir.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import pandas as pd
import xgboost as xgb

try:
    from src.core import config
    from src.data import features
    from src.modeling import metrics
except ImportError:
    from src.core import config
    from src.data import features
    from src.modeling import metrics


@dataclass(frozen=True)
class PromotionDecision:
    """Champion vs. Challenger değerlendirme ve terfi karar çıktısı."""

    promoted: bool
    status: str  # "champion" | "challenger-rejected"
    reason: str
    challenger_scores: dict[str, float]
    challenger_composite: float
    champion_scores: dict[str, float] | None = None
    champion_composite: float | None = None
    delta_composite: float | None = None
    delta_accuracy: float | None = None
    delta_roc_auc: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Karar özetini serileştirilebilir sözlüğe dönüştürür."""
        return {
            "promoted": self.promoted,
            "status": self.status,
            "reason": self.reason,
            "challenger_composite": self.challenger_composite,
            "champion_composite": self.champion_composite,
            "delta_composite": self.delta_composite,
            "delta_accuracy": self.delta_accuracy,
            "delta_roc_auc": self.delta_roc_auc,
        }


def compute_composite_score(scores: dict[str, float]) -> float:
    """ROC-AUC ve Accuracy ortalamasından bileşik kalite skorunu hesaplar."""
    acc = float(scores.get("accuracy", 0.0))
    auc = float(scores.get("roc_auc", float("nan")))
    if math.isnan(auc):
        return round(acc, 4)
    return round(0.5 * auc + 0.5 * acc, 4)


def load_champion_model(model_path: str | None = None) -> xgb.XGBClassifier | None:
    """Diskteki mevcut üretim (Champion) XGBoost modelini yükler; yoksa None döner."""
    target = model_path or config.MODEL_PATH
    if not target or not os.path.exists(target):
        return None
    try:
        model = xgb.XGBClassifier()
        model.load_model(target)
        return model
    except Exception:
        return None


def _evaluate_model_safely(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float] | None:
    """Modeli hizalanmış özniteliklerle test seti üzerinde değerlendirir."""
    if model is None:
        return None
    try:
        X_aligned = features.align_model_features(model, X_test)
        proba = model.predict_proba(X_aligned)[:, 1]
        return metrics.evaluate_extended(y_test, proba)
    except Exception:
        return None


def evaluate_champion_vs_challenger(
    champion_model: Any,
    challenger_model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    tolerance: float | None = None,
    force_promote: bool = False,
) -> PromotionDecision:
    """Mevcut Champion ile yeni Challenger modelini aynı güncel test setinde yarıştırır."""
    tol = (
        float(tolerance)
        if tolerance is not None
        else float(getattr(config, "PROMOTION_TOLERANCE", 0.003))
    )

    challenger_scores = _evaluate_model_safely(challenger_model, X_test, y_test)
    if challenger_scores is None:
        raise ValueError("Challenger modeli test seti üzerinde değerlendirilemedi.")
    challenger_comp = compute_composite_score(challenger_scores)

    champion_scores = _evaluate_model_safely(champion_model, X_test, y_test)
    if champion_scores is None:
        return PromotionDecision(
            promoted=True,
            status="champion",
            reason="Mevcut Champion bulunamadı veya şeması uyumsuz; aday doğrudan Champion atandı.",
            challenger_scores=challenger_scores,
            challenger_composite=challenger_comp,
        )

    champion_comp = compute_composite_score(champion_scores)
    delta_comp = round(challenger_comp - champion_comp, 4)
    delta_acc = round(
        float(challenger_scores["accuracy"]) - float(champion_scores["accuracy"]),
        4,
    )
    chall_auc = float(challenger_scores.get("roc_auc", float("nan")))
    champ_auc = float(champion_scores.get("roc_auc", float("nan")))
    delta_auc = (
        round(chall_auc - champ_auc, 4)
        if not (math.isnan(chall_auc) or math.isnan(champ_auc))
        else None
    )

    if force_promote:
        return PromotionDecision(
            promoted=True,
            status="champion",
            reason=(
                f"Zorunlu terfi (--force-promote) etkin: Challenger ({challenger_comp:.4f}) "
                f"vs Champion ({champion_comp:.4f}, Δ={delta_comp:+.4f})."
            ),
            challenger_scores=challenger_scores,
            challenger_composite=challenger_comp,
            champion_scores=champion_scores,
            champion_composite=champion_comp,
            delta_composite=delta_comp,
            delta_accuracy=delta_acc,
            delta_roc_auc=delta_auc,
        )

    if challenger_comp >= champion_comp - tol:
        return PromotionDecision(
            promoted=True,
            status="champion",
            reason=(
                f"Challenger ({challenger_comp:.4f}) terfi eşiğini "
                f"({champion_comp - tol:.4f}) geçti (Δ={delta_comp:+.4f})."
            ),
            challenger_scores=challenger_scores,
            challenger_composite=challenger_comp,
            champion_scores=champion_scores,
            champion_composite=champion_comp,
            delta_composite=delta_comp,
            delta_accuracy=delta_acc,
            delta_roc_auc=delta_auc,
        )

    return PromotionDecision(
        promoted=False,
        status="challenger-rejected",
        reason=(
            f"Challenger ({challenger_comp:.4f}) Champion'ın ({champion_comp:.4f}, "
            f"tolerans {tol:.3f}) gerisinde kaldı (Δ={delta_comp:+.4f}); canlı model korundu."
        ),
        challenger_scores=challenger_scores,
        challenger_composite=challenger_comp,
        champion_scores=champion_scores,
        champion_composite=champion_comp,
        delta_composite=delta_comp,
        delta_accuracy=delta_acc,
        delta_roc_auc=delta_auc,
    )
