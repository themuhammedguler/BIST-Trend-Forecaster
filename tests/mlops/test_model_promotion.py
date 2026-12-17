# tests/test_model_promotion.py
"""Champion vs. Challenger Head-to-Head terfi kapısı birim testleri."""

import numpy as np
import pandas as pd
import pytest

from src.mlops import promotion as model_promotion


class _StaticProbModel:
    """Testlerde deterministik olasılık döndüren sahte sınıflandırıcı."""

    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, X):
        p1 = self._probs[: len(X)]
        return np.column_stack([1.0 - p1, p1])


def test_compute_composite_score_averages_accuracy_and_auc():
    assert model_promotion.compute_composite_score({"accuracy": 0.54, "roc_auc": 0.56}) == 0.55
    assert model_promotion.compute_composite_score({"accuracy": 0.60, "roc_auc": float("nan")}) == (
        0.60
    )


def test_promotes_directly_when_no_champion_exists():
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 0, 1, 1])
    challenger = _StaticProbModel([0.1, 0.2, 0.8, 0.9])

    decision = model_promotion.evaluate_champion_vs_challenger(
        champion_model=None,
        challenger_model=challenger,
        X_test=X,
        y_test=y,
    )
    assert decision.promoted is True
    assert decision.status == "champion"
    assert decision.champion_composite is None
    assert decision.challenger_composite == pytest.approx(1.0)


def test_promotes_challenger_that_beats_champion():
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 0, 1, 1])
    champion = _StaticProbModel([0.4, 0.6, 0.4, 0.6])  # %50 accuracy, weak AUC
    challenger = _StaticProbModel([0.1, 0.2, 0.8, 0.9])  # %100 accuracy, 1.0 AUC

    decision = model_promotion.evaluate_champion_vs_challenger(
        champion_model=champion,
        challenger_model=challenger,
        X_test=X,
        y_test=y,
        tolerance=0.003,
    )
    assert decision.promoted is True
    assert decision.status == "champion"
    assert decision.delta_composite > 0.0
    assert decision.delta_accuracy > 0.0


def test_rejects_inferior_challenger_and_preserves_champion():
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 0, 1, 1])
    champion = _StaticProbModel([0.1, 0.2, 0.8, 0.9])
    challenger = _StaticProbModel([0.6, 0.7, 0.3, 0.4])

    decision = model_promotion.evaluate_champion_vs_challenger(
        champion_model=champion,
        challenger_model=challenger,
        X_test=X,
        y_test=y,
        tolerance=0.003,
    )
    assert decision.promoted is False
    assert decision.status == "challenger-rejected"
    assert decision.delta_composite < 0.0


def test_force_promote_overrides_rejection():
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series([0, 0, 1, 1])
    champion = _StaticProbModel([0.1, 0.2, 0.8, 0.9])
    challenger = _StaticProbModel([0.6, 0.7, 0.3, 0.4])

    decision = model_promotion.evaluate_champion_vs_challenger(
        champion_model=champion,
        challenger_model=challenger,
        X_test=X,
        y_test=y,
        force_promote=True,
    )
    assert decision.promoted is True
    assert decision.status == "champion"
    assert "force-promote" in decision.reason
