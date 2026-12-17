# tests/test_drift.py
"""Data Drift ve PSI (Population Stability Index) izleme modülü birim testleri (#45)."""

import numpy as np
import pandas as pd
import pytest

from src.mlops import drift


def test_calculate_psi_identical_distributions():
    """Bire bir aynı verilerde PSI 0 olmalıdır."""
    data = np.random.RandomState(42).normal(0, 1, 500)
    psi = drift.calculate_psi(data, data)
    assert psi == pytest.approx(0.0, abs=1e-6)


def test_calculate_psi_close_distributions():
    """Aynı dağılımdan gelen iki örneklemde PSI < 0.10 (Sağlıklı) olmalıdır."""
    rng = np.random.RandomState(42)
    ref = rng.normal(10, 2, 2000)
    curr = rng.normal(10, 2, 2000)

    psi = drift.calculate_psi(ref, curr)
    assert psi < 0.10

    status, badge, action = drift.classify_drift(psi)
    assert status == "Sağlıklı"
    assert "🟢" in badge


def test_calculate_psi_shifted_distributions():
    """Belirgin şekilde kaymış (drift etmiş) dağılımda PSI > 0.25 (Kritik Sapma) olmalıdır."""
    rng = np.random.RandomState(42)
    ref = rng.normal(0, 1, 1000)
    curr = rng.normal(2.5, 1, 1000)

    psi = drift.calculate_psi(ref, curr)
    assert psi > 0.25

    status, badge, action = drift.classify_drift(psi)
    assert status == "Kritik Sapma"
    assert "🔴" in badge
    assert "yeniden eğitilmesi" in action.lower()


def test_calculate_psi_edge_cases():
    """Boş, NaN, sonsuz ve sabit değerli diziler istisna üretmemelidir."""
    # Boş girişler
    assert drift.calculate_psi([], []) == 0.0
    assert drift.calculate_psi([1.0, 2.0], []) == 0.0
    assert drift.calculate_psi([], [1.0, 2.0]) == 0.0

    # NaN ve sonsuz değerler
    ref_nan = [np.nan, np.inf, -np.inf]
    curr_nan = [np.nan, 1.0]
    assert drift.calculate_psi(ref_nan, curr_nan) == 0.0

    # Sabit (sıfır varyans) değerler: İkisi de aynı
    ref_const = np.full(50, 42.0)
    curr_const = np.full(50, 42.0)
    assert drift.calculate_psi(ref_const, curr_const) == 0.0

    # Sabit değerler: Güncel farklı
    curr_diff = np.full(50, 99.0)
    assert drift.calculate_psi(ref_const, curr_diff) == 1.0


def test_classify_drift_thresholds():
    """PSI eşiklerinin (0.10 ve 0.25) sınır durumları doğru sınıflandırılmalıdır."""
    assert drift.classify_drift(0.0)[0] == "Sağlıklı"
    assert drift.classify_drift(0.0999)[0] == "Sağlıklı"
    assert drift.classify_drift(0.10)[0] == "Hafif Sapma"
    assert drift.classify_drift(0.25)[0] == "Hafif Sapma"
    assert drift.classify_drift(0.2501)[0] == "Kritik Sapma"
    assert drift.classify_drift(1.5)[0] == "Kritik Sapma"


def test_compute_feature_drift_and_summary():
    """Çoklu öznitelik tablosu ve genel sağlık özeti doğru üretilmeli ve sıralanmalıdır."""
    rng = np.random.RandomState(42)
    n = 500

    ref_df = pd.DataFrame(
        {
            "rsi": rng.uniform(30, 70, n),
            "macd": rng.normal(0, 1, n),
            "volatility": rng.normal(0.02, 0.005, n),
        }
    )

    # curr_df: rsi aynı, macd hafif kaymış, volatility kritik kaymış
    curr_df = pd.DataFrame(
        {
            "rsi": rng.uniform(30, 70, n),
            "macd": rng.normal(0.5, 1, n),
            "volatility": rng.normal(0.10, 0.005, n),
        }
    )

    drift_df = drift.compute_feature_drift(ref_df, curr_df, features=["rsi", "macd", "volatility"])

    assert len(drift_df) == 3
    assert list(drift_df.columns) == ["Öznitelik", "PSI", "Durum", "Rozet", "Öneri"]

    # En yüksek PSI en üstte olmalı (azalan sıralı)
    assert drift_df.iloc[0]["Öznitelik"] == "volatility"
    assert drift_df.iloc[0]["Durum"] == "Kritik Sapma"

    summary = drift.summarize_drift(drift_df)
    assert summary["overall_status"] == "Kritik Sapma"
    assert "🔴" in summary["badge"]
    assert "volatility" in summary["critical_features"]
    assert summary["total_features"] == 3
    assert summary["max_psi"] == pytest.approx(drift_df["PSI"].max(), abs=1e-4)


def test_compute_series_drift_by_split():
    """Zaman serisi bölme (oran ve güncel satır sayısı) doğru çalışmalıdır."""
    rng = np.random.RandomState(42)
    df = pd.DataFrame(
        {
            "rsi": rng.uniform(30, 70, 100),
            "macd": rng.normal(0, 1, 100),
        }
    )

    # Oran ile bölme
    drift_df, summary = drift.compute_series_drift_by_split(df, split_ratio=0.7)
    assert len(drift_df) == 2
    assert summary["total_features"] == 2

    # recent_rows ile bölme
    drift_df2, summary2 = drift.compute_series_drift_by_split(df, recent_rows=30)
    assert len(drift_df2) == 2
    assert summary2["total_features"] == 2

    # Çok küçük DataFrame (< 10 satır) boş tablo dönmeli
    small_df = pd.DataFrame({"rsi": [50.0, 52.0]})
    drift_small, summary_small = drift.compute_series_drift_by_split(small_df)
    assert drift_small.empty
    assert summary_small["overall_status"] == "Sağlıklı"


def test_cli_main_execution(tmp_path, monkeypatch, capsys):
    """drift.py CLI komut satırı arayüzü hatasız çalışmalıdır."""
    # Test için mini CSV verisi üret
    n = 100
    dates = pd.bdate_range("2024-01-01", periods=n)
    df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "close": np.linspace(10, 20, n),
            "high": np.linspace(10.5, 20.5, n),
            "low": np.linspace(9.5, 19.5, n),
            "open": np.linspace(10, 20, n),
            "volume": np.full(n, 10000),
            "ticker": ["AKBNK"] * n,
        }
    )
    test_csv = tmp_path / "test_data.csv"
    df.to_csv(test_csv, index=False)

    monkeypatch.setattr(
        "sys.argv",
        ["drift.py", "--data-path", str(test_csv), "--recent-days", "20"],
    )
    drift.main()

    captured = capsys.readouterr()
    assert "ÖZNİTELİK SAPMASI RAPORU" in captured.out
    assert "tamamlandı" in captured.out


def test_cyclical_features_classified_as_calendar_cycle():
    """month ve day_of_week gibi takvim öznitelikleri kritik sapma alarmı üretmemelidir."""
    status, badge, action = drift.classify_drift(5.0, feature_name="month")
    assert status == "Takvim Döngüsü"
    assert "📅" in badge
    assert "yeniden eğitilmesini gerektirmez" in action

    status_dow, badge_dow, _ = drift.classify_drift(2.0, feature_name="day_of_week")
    assert status_dow == "Takvim Döngüsü"
    assert "📅" in badge_dow

    # summary içinde critical_features listesine girmemeli
    drift_df = pd.DataFrame(
        [
            {
                "Öznitelik": "month",
                "PSI": 5.0,
                "Durum": "Takvim Döngüsü",
                "Rozet": "📅 Takvim",
                "Öneri": "Takvim döngüsü",
            },
            {
                "Öznitelik": "rsi",
                "PSI": 0.05,
                "Durum": "Sağlıklı",
                "Rozet": "🟢 Sağlıklı",
                "Öneri": "Sağlıklı",
            },
        ]
    )
    summary = drift.summarize_drift(drift_df)
    assert summary["overall_status"] == "Sağlıklı"
    assert "month" not in summary["critical_features"]
    assert "month" in summary["cyclical_features"]
    # Takvim döngüsü gösterge PSI agregasyonlarını şişirmemelidir (#69)
    assert summary["max_psi"] == pytest.approx(0.05, abs=1e-4)
    assert summary["mean_psi"] == pytest.approx(0.05, abs=1e-4)
    assert summary["max_cyclical_psi"] == pytest.approx(5.0, abs=1e-4)


def test_calculate_psi_alpha_and_backward_compatibility():
    """alpha parametresi ve geriye dönük takma adlar (epsilon, pseudocount) hatasız çalışmalıdır."""
    rng = np.random.RandomState(42)
    ref = rng.normal(0, 1, 100)
    curr = rng.normal(0.2, 1, 100)

    psi_alpha = drift.calculate_psi(ref, curr, alpha=0.5)
    psi_pseudocount = drift.calculate_psi(ref, curr, pseudocount=0.5)
    psi_epsilon = drift.calculate_psi(ref, curr, epsilon=0.5)

    assert psi_alpha == pytest.approx(psi_pseudocount, abs=1e-6)
    assert psi_alpha == pytest.approx(psi_epsilon, abs=1e-6)
    assert psi_alpha >= 0.0


def test_compute_series_drift_by_split_date_based_multi_ticker():
    """Çoklu hisse içeren veri setinde recent_rows gün bazlı olarak doğru ayrılmalıdır (#69)."""
    dates = pd.bdate_range("2025-01-01", periods=30)
    rows = []
    # İlk 20 gün 50.0 (referans), son 10 gün 80.0 (güncel)
    for i, d in enumerate(dates):
        val = 50.0 if i < 20 else 80.0
        for ticker in ["AKBNK", "GARAN", "THYAO"]:
            rows.append(
                {
                    "Date": d.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "rsi": val,
                }
            )
    df = pd.DataFrame(rows)

    # Son 10 gün güncel pencere (3 ticker x 10 gün = 30 satır), ilk 20 gün referans olmalı
    drift_df, summary = drift.compute_series_drift_by_split(df, recent_rows=10, features=["rsi"])
    assert len(drift_df) == 1
    assert drift_df.iloc[0]["Öznitelik"] == "rsi"
    assert summary["total_features"] == 1
    assert summary["overall_status"] == "Kritik Sapma"
    assert summary["max_psi"] == pytest.approx(1.0, abs=1e-4)


def test_evaluate_concept_drift_healthy_and_critical():
    """Gerçekleşen tahmin isabetinden Kavram Kayması (Concept Drift) doğru tespit edilmelidir."""
    dates = pd.bdate_range("2026-04-01", periods=15)
    # Sürekli yükselen fiyat serisi (her gün +2 TL)
    closes = [100.0 + i * 2.0 for i in range(15)]
    price_df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "close": closes,
        }
    )

    # 1) Sağlıklı durum: 12 tahminin 10'u doğru (signal=1), 2'si yanlış (signal=0)
    healthy_preds = [
        {
            "date": dates[i].strftime("%Y-%m-%d"),
            "ticker": "THYAO",
            "signal": 1 if i < 10 else 0,
            "entry_price": closes[i],
        }
        for i in range(12)
    ]
    res_healthy = drift.evaluate_concept_drift(
        healthy_preds, price_df, window_days=30, min_samples=10
    )
    assert res_healthy["status"] == "Sağlıklı"
    assert res_healthy["needs_retraining"] is False
    assert res_healthy["sample_count"] == 12
    assert res_healthy["hit_rate_1d_pct"] == pytest.approx(83.33, abs=0.05)

    # 2) Kritik Kavram Kayması: 12 tahminin sadece 3'ü doğru (%25 < %45)
    drifted_preds = [
        {
            "date": dates[i].strftime("%Y-%m-%d"),
            "ticker": "THYAO",
            "signal": 1 if i < 3 else 0,
            "entry_price": closes[i],
        }
        for i in range(12)
    ]
    res_drift = drift.evaluate_concept_drift(
        drifted_preds, price_df, window_days=30, min_samples=10
    )
    assert res_drift["status"] == "Kavram Kayması"
    assert res_drift["needs_retraining"] is True
    assert res_drift["hit_rate_1d_pct"] == pytest.approx(25.0, abs=0.05)

    # 3) Yetersiz örnek durumu
    res_small = drift.evaluate_concept_drift(
        healthy_preds[:3], price_df, window_days=30, min_samples=10
    )
    assert res_small["status"] == "Yetersiz Veri"
    assert res_small["needs_retraining"] is False


def test_cli_check_concept_drift_writes_github_output(tmp_path, monkeypatch, capsys):
    """--check-concept-drift CLI bayrağı GITHUB_OUTPUT dosyasına needs_retraining yazmalıdır."""
    dates = pd.bdate_range("2026-04-01", periods=15)
    closes = [100.0 + i * 2.0 for i in range(15)]
    csv_path = tmp_path / "prices.csv"
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "close": closes}).to_csv(
        csv_path, index=False
    )

    # 12 tahminden yalnızca 2'si doğru (%16.7 < %45) -> needs_retraining=true
    fake_preds = [
        {
            "date": dates[i].strftime("%Y-%m-%d"),
            "ticker": "THYAO",
            "signal": 1 if i < 2 else 0,
            "entry_price": closes[i],
        }
        for i in range(12)
    ]
    from src.mlops import tracker

    monkeypatch.setattr(tracker, "load_predictions", lambda *a, **kw: fake_preds)
    gh_out = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_out))
    monkeypatch.setattr(
        "sys.argv",
        ["drift.py", "--data-path", str(csv_path), "--check-concept-drift"],
    )

    drift.main()
    out = capsys.readouterr().out
    assert "Kavram Kayması" in out
    content = gh_out.read_text(encoding="utf-8")
    assert "needs_retraining=true" in content
