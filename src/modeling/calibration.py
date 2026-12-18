# src/modeling/calibration.py
"""Olasılık Kalibrasyonu (Platt Scaling), Brier Score ve Güvenilirlik Eğrisi (v4.0).

Ham ağaç modeli olasılıklarını (XGBoost / LightGBM / CatBoost) lojistik (Platt)
kalibrasyon ile gerçek olasılık ölçeğine hizalar ve Expected Calibration Error (ECE)
ile güvenilirlik (reliability) diyagram verisi üretir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def _to_logits(probs: np.ndarray) -> np.ndarray:
    """[0, 1] olasılıklarını sayısal olarak kararlı logit uzayına çevirir."""
    p = np.clip(np.asarray(probs, dtype=float).ravel(), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


class PlattCalibrator:
    """Tek boyutlu logit-uzayı Platt Scaling olasılık kalibratörü."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, solver="lbfgs")
        self._is_fitted = False

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        """Doğrulama kümesindeki ham olasılık ve etiketlerden kalibrasyon eğrisini öğrenir."""
        y = np.asarray(y_true, dtype=int).ravel()
        logits = _to_logits(raw_probs).reshape(-1, 1)
        if len(y) < 10 or len(np.unique(y)) < 2:
            self._is_fitted = False
            return self
        self._lr.fit(logits, y)
        self._is_fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        """Ham olasılıkları kalibre edilmiş [0, 1] olasılıklarına dönüştürür."""
        p = np.clip(np.asarray(raw_probs, dtype=float).ravel(), 0.0, 1.0)
        if not self._is_fitted:
            return p
        logits = _to_logits(p).reshape(-1, 1)
        return np.asarray(self._lr.predict_proba(logits)[:, 1], dtype=float)


class TemperatureScaler:
    """Tek parametreli logit Sıcaklık Ölçekleyici (Temperature Scaling).

    Serbest kesim (intercept) eklemediği için 0.50 karar sınırını ve yön
    doğruluğunu (Accuracy) rejim kayması altında kesin olarak korurken,
    aşırı güvenli ağaç olasılıklarını yumuşatarak Log Loss ve Brier skorunu düşürür.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        bounds: tuple[float, float] = (0.8, 1.35),
    ) -> None:
        self.temperature = float(temperature)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self._is_fitted = temperature != 1.0

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        """Out-of-fold doğrulama olasılıklarında Log Loss'u minimize eden sıcaklığı öğrenir."""
        y = np.asarray(y_true, dtype=int).ravel()
        logits = _to_logits(raw_probs)
        if len(y) < 10 or len(np.unique(y)) < 2:
            self.temperature = 1.0
            self._is_fitted = False
            return self

        def _loss(t_arr: np.ndarray) -> float:
            t = float(t_arr[0])
            scaled = 1.0 / (1.0 + np.exp(-logits / t))
            return float(log_loss(y, np.clip(scaled, 1e-6, 1.0 - 1e-6)))

        res = minimize(_loss, x0=np.array([1.0]), bounds=[self.bounds], method="L-BFGS-B")
        self.temperature = float(np.clip(res.x[0], self.bounds[0], self.bounds[1]))
        self._is_fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        """Ham olasılıkları öğrenilen sıcaklık katsayısıyla ölçekler."""
        p = np.clip(np.asarray(raw_probs, dtype=float).ravel(), 0.0, 1.0)
        if abs(self.temperature - 1.0) < 1e-6:
            return p
        logits = _to_logits(p)
        return np.asarray(1.0 / (1.0 + np.exp(-logits / self.temperature)), dtype=float)

    def to_dict(self) -> dict[str, float]:
        return {"temperature": round(float(self.temperature), 4)}

    @classmethod
    def from_dict(cls, data: dict | None) -> "TemperatureScaler":
        if not isinstance(data, dict) or "temperature" not in data:
            return cls(temperature=1.0)
        return cls(temperature=float(data["temperature"]))


def compute_reliability_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 8,
) -> tuple[pd.DataFrame, float]:
    """Olasılık kovalarına göre güvenilirlik eğrisi ve Expected Calibration Error (ECE) üretir."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(probs, dtype=float).ravel(), 0.0, 1.0)
    if len(y) == 0 or len(y) != len(p):
        empty = pd.DataFrame(columns=["bin_center", "mean_predicted", "observed_rate", "count"])
        return empty, 0.0

    # Olasılık aralığına uyumlu eşit aralıklı kovalar
    lo = float(max(0.0, np.floor(p.min() * 20.0) / 20.0))
    hi = float(min(1.0, np.ceil(p.max() * 20.0) / 20.0))
    if hi - lo < 0.05:
        lo, hi = 0.0, 1.0

    edges = np.linspace(lo, hi, int(n_bins) + 1)
    rows = []
    ece = 0.0
    total = float(len(y))

    for i in range(len(edges) - 1):
        left, right = float(edges[i]), float(edges[i + 1])
        if i == len(edges) - 2:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_pred = float(p[mask].mean())
        obs_rate = float(y[mask].mean())
        ece += (cnt / total) * abs(obs_rate - mean_pred)
        rows.append(
            {
                "bin_center": round(0.5 * (left + right), 4),
                "mean_predicted": round(mean_pred, 4),
                "observed_rate": round(obs_rate, 4),
                "count": cnt,
            }
        )

    return pd.DataFrame(rows), round(float(ece), 5)


def evaluate_calibration(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray | None = None,
    n_bins: int = 8,
) -> dict[str, float]:
    """Ham ve (varsa) kalibre edilmiş olasılıkların Brier Score ve ECE karşılaştırmasını döner."""
    y = np.asarray(y_true, dtype=int).ravel()
    raw_p = np.clip(np.asarray(raw_probs, dtype=float).ravel(), 0.0, 1.0)
    raw_brier = float(brier_score_loss(y, raw_p))
    _, raw_ece = compute_reliability_curve(y, raw_p, n_bins=n_bins)

    result: dict[str, float] = {
        "raw_brier": round(raw_brier, 5),
        "raw_ece": round(raw_ece, 5),
    }
    if calibrated_probs is not None:
        cal_p = np.clip(np.asarray(calibrated_probs, dtype=float).ravel(), 0.0, 1.0)
        cal_brier = float(brier_score_loss(y, cal_p))
        _, cal_ece = compute_reliability_curve(y, cal_p, n_bins=n_bins)
        result["calibrated_brier"] = round(cal_brier, 5)
        result["calibrated_ece"] = round(cal_ece, 5)
        result["brier_improvement"] = round(raw_brier - cal_brier, 5)
    return result
