# tests/test_calibration.py
"""Olasılık kalibrasyonu (Platt Scaling), Brier Score ve güvenilirlik eğrisi testleri."""

import numpy as np
import pytest

from src.modeling import calibration


def test_platt_calibrator_improves_overconfident_probabilities():
    rng = np.random.default_rng(42)
    n = 600
    true_p = rng.uniform(0.35, 0.65, n)
    y = (rng.uniform(0.0, 1.0, n) < true_p).astype(int)
    # Aşırı özgüvenli ham olasılıklar (logit ölçeği 3x büyütülmüş)
    raw_logits = np.log(true_p / (1.0 - true_p)) * 3.0
    raw_p = 1.0 / (1.0 + np.exp(-raw_logits))

    cal = calibration.PlattCalibrator().fit(raw_p[:400], y[:400])
    cal_p = cal.predict_proba(raw_p[400:])

    assert cal_p.shape == (200,)
    assert np.all((cal_p >= 0.0) & (cal_p <= 1.0))

    summary = calibration.evaluate_calibration(y[400:], raw_p[400:], cal_p)
    assert summary["calibrated_brier"] < summary["raw_brier"]
    assert summary["brier_improvement"] > 0.0
    assert summary["calibrated_ece"] <= summary["raw_ece"] + 0.02


def test_platt_calibrator_graceful_fallback_on_single_class():
    cal = calibration.PlattCalibrator().fit(np.array([0.4, 0.6, 0.7]), np.array([1, 1, 1]))
    raw = np.array([0.3, 0.8])
    np.testing.assert_allclose(cal.predict_proba(raw), raw)


def test_compute_reliability_curve_returns_bins_and_ece():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 0.95])
    curve_df, ece = calibration.compute_reliability_curve(y, p, n_bins=4)

    assert not curve_df.empty
    assert {"bin_center", "mean_predicted", "observed_rate", "count"} <= set(curve_df.columns)
    assert curve_df["count"].sum() == len(y)
    assert 0.0 <= ece <= 1.0

    empty_df, empty_ece = calibration.compute_reliability_curve(np.array([]), np.array([]))
    assert empty_df.empty
    assert empty_ece == pytest.approx(0.0)


def test_temperature_scaler_preserves_boundary_and_lowers_logloss():
    from sklearn.metrics import log_loss

    rng = np.random.default_rng(7)
    n = 600
    true_p = rng.uniform(0.38, 0.62, n)
    y = (rng.uniform(0.0, 1.0, n) < true_p).astype(int)
    raw_logits = np.log(true_p / (1.0 - true_p)) * 3.0
    raw_p = 1.0 / (1.0 + np.exp(-raw_logits))

    scaler = calibration.TemperatureScaler(bounds=(0.8, 2.5)).fit(raw_p[:400], y[:400])
    assert scaler.temperature > 1.0

    cal_p = scaler.predict_proba(raw_p[400:])
    # Tek parametreli sıcaklık ölçekleme 0.50 karar sınırını kesin olarak korumalı
    np.testing.assert_array_equal(cal_p >= 0.5, raw_p[400:] >= 0.5)
    assert log_loss(y[400:], cal_p) < log_loss(y[400:], raw_p[400:])

    # Serileştirme round-trip
    restored = calibration.TemperatureScaler.from_dict(scaler.to_dict())
    assert restored.temperature == pytest.approx(scaler.temperature, abs=1e-4)
