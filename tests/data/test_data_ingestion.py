# tests/test_data_ingestion.py - toplu veri çekme (data_ingestion.py) testleri
import pandas as pd
import pytest
import yfinance

from src.core import config
from src.data import ingestion as data_ingestion


@pytest.fixture
def two_tickers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TICKERS", ["AKBNK.IS", "GARAN.IS"])
    monkeypatch.setattr(config, "MACRO_TICKERS", [])
    monkeypatch.setattr(config, "DATA_PATH", str(tmp_path / "data" / "bist.csv"))


def _frame(*args, **kwargs):
    dates = pd.bdate_range("2025-01-01", periods=3)
    return pd.DataFrame(
        {"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 100.0},
        index=pd.Index(dates, name="Date"),
    )


def test_fetch_data_recovers_from_transient_errors(two_tickers, monkeypatch):
    failures = {"AKBNK.IS": 2}

    def download(ticker, *args, **kwargs):
        if failures.get(ticker, 0) > 0:
            failures[ticker] -= 1
            raise ConnectionError("ağ hatası")
        return _frame()

    monkeypatch.setattr(yfinance, "download", download)

    data_ingestion.fetch_data()

    saved = pd.read_csv(config.DATA_PATH)
    assert sorted(saved["ticker"].unique()) == ["AKBNK", "GARAN"]
    assert len(saved) == 6


def test_fetch_data_skips_ticker_that_stays_unreachable(two_tickers, monkeypatch, capsys):
    def download(ticker, *args, **kwargs):
        if ticker == "AKBNK.IS":
            raise ConnectionError("ağ hatası")
        return _frame()

    monkeypatch.setattr(yfinance, "download", download)

    data_ingestion.fetch_data()

    saved = pd.read_csv(config.DATA_PATH)
    assert list(saved["ticker"].unique()) == ["GARAN"]
    assert "AKBNK.IS hatası" in capsys.readouterr().out


def test_fetch_data_downloads_macro_tickers(two_tickers, monkeypatch):
    monkeypatch.setattr(config, "MACRO_TICKERS", ["XU100.IS", "USDTRY=X"])
    monkeypatch.setattr(yfinance, "download", lambda ticker, *args, **kwargs: _frame())

    data_ingestion.fetch_data(include_macro=True)

    saved = pd.read_csv(config.DATA_PATH)
    assert set(saved["ticker"].unique()) == {"AKBNK", "GARAN", "XU100", "USDTRY"}
    assert len(saved) == 12


def test_fetch_incremental_falls_back_to_full_when_file_missing(two_tickers, monkeypatch):
    monkeypatch.setattr(yfinance, "download", lambda ticker, *args, **kwargs: _frame())

    # DATA_PATH mevcut değilken fetch_incremental çağrılır
    df = data_ingestion.fetch_incremental()
    assert len(df) == 6
    assert set(df["ticker"].unique()) == {"AKBNK", "GARAN"}


def test_fetch_incremental_appends_only_new_dates_without_duplicates(two_tickers, monkeypatch):
    # Mevcut veriyi oluştur (2025-01-01 - 2025-01-03)
    existing_dates = pd.bdate_range("2025-01-01", periods=3)
    existing_rows = []
    for t in ["AKBNK", "GARAN"]:
        for d in existing_dates:
            existing_rows.append(
                {
                    "Date": d.strftime("%Y-%m-%d"),
                    "open": 1.0,
                    "high": 2.0,
                    "low": 0.5,
                    "close": 1.5,
                    "volume": 100.0,
                    "ticker": t,
                }
            )
    existing_df = pd.DataFrame(existing_rows)
    import os

    os.makedirs(os.path.dirname(config.DATA_PATH), exist_ok=True)
    existing_df.to_csv(config.DATA_PATH, index=False)

    # Yeni veri indirme fonksiyonu (2025-01-04 - 2025-01-05 ve kısmi 2025-01-03 çakışması)
    download_calls = []

    def mock_download(ticker, start=None, end=None, **kwargs):
        download_calls.append((ticker, start, end))
        new_dates = pd.bdate_range(start or "2025-01-04", periods=2)
        return pd.DataFrame(
            {"Open": 1.50, "High": 1.60, "Low": 1.48, "Close": 1.55, "Volume": 200.0},
            index=pd.Index(new_dates, name="Date"),
        )

    monkeypatch.setattr(yfinance, "download", mock_download)

    # Incremental çalıştır
    result_df = data_ingestion.fetch_data(incremental=True, end_date="2025-01-10")

    # Start tarihi en son tarihten sonraki gün olmalı (2025-01-04)
    assert len(download_calls) == 2
    for _, start, _ in download_calls:
        assert start == "2025-01-04"

    # Mükerrer satır olmamalı
    assert not result_df.duplicated(subset=["Date", "ticker"]).any()
    # 3 eski + 2 yeni = 5 gün x 2 hisse = 10 satır
    assert len(result_df) == 10


def test_fetch_incremental_does_nothing_when_already_up_to_date(two_tickers, monkeypatch):
    import os

    existing = pd.DataFrame(
        [
            {
                "Date": "2025-05-10",
                "open": 1.0,
                "high": 2.0,
                "low": 0.5,
                "close": 1.5,
                "volume": 100.0,
                "ticker": "AKBNK",
            }
        ]
    )
    os.makedirs(os.path.dirname(config.DATA_PATH), exist_ok=True)
    existing.to_csv(config.DATA_PATH, index=False)

    downloaded = False

    def mock_download(*args, **kwargs):
        nonlocal downloaded
        downloaded = True
        return _frame()

    monkeypatch.setattr(yfinance, "download", mock_download)

    # end_date mevcuttan daha eski veya eşitse indirme yapılmaz
    result_df = data_ingestion.fetch_incremental(end_date="2025-05-10")
    assert not downloaded
    assert len(result_df) == 1


def test_detect_corporate_action_jumps_flags_split_cliff():
    existing = pd.DataFrame(
        [
            {"Date": "2025-01-03", "ticker": "THYAO", "close": 300.0},
            {"Date": "2025-01-03", "ticker": "AKBNK", "close": 60.0},
        ]
    )
    incoming = pd.DataFrame(
        [
            {"Date": "2025-01-06", "ticker": "THYAO", "close": 150.0},  # %50 bedelsiz bölünme
            {"Date": "2025-01-06", "ticker": "AKBNK", "close": 61.2},  # %2 normal hareket
        ]
    )
    flagged = data_ingestion.detect_corporate_action_jumps(existing, incoming, threshold=0.18)
    assert flagged == ["THYAO"]


def test_fetch_incremental_rebuilds_ticker_on_corporate_action_jump(two_tickers, monkeypatch):
    import os

    existing_dates = pd.bdate_range("2025-01-01", periods=3)
    existing_rows = [
        {
            "Date": d.strftime("%Y-%m-%d"),
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
            "ticker": t,
        }
        for t in ["AKBNK", "GARAN"]
        for d in existing_dates
    ]
    os.makedirs(os.path.dirname(config.DATA_PATH), exist_ok=True)
    pd.DataFrame(existing_rows).to_csv(config.DATA_PATH, index=False)

    download_calls = []

    def mock_download(ticker, start=None, end=None, **kwargs):
        download_calls.append((ticker, start, end))
        if ticker == "AKBNK.IS" and start == "2025-01-04":
            # %50 bölünme düşüşü (100 -> 50)
            new_dates = pd.bdate_range("2025-01-06", periods=2)
            return pd.DataFrame(
                {"Open": 50.0, "High": 51.0, "Low": 49.0, "Close": 50.0, "Volume": 2000.0},
                index=pd.Index(new_dates, name="Date"),
            )
        if ticker == "AKBNK.IS":
            # Tam geçmiş yeniden indirme (split-adjusted 50 TL bandında)
            full_dates = pd.bdate_range("2025-01-01", periods=5)
            return pd.DataFrame(
                {"Open": 50.0, "High": 51.0, "Low": 49.0, "Close": 50.0, "Volume": 2000.0},
                index=pd.Index(full_dates, name="Date"),
            )
        # GARAN normal seyir (+%2)
        new_dates = pd.bdate_range("2025-01-06", periods=2)
        return pd.DataFrame(
            {"Open": 101.0, "High": 103.0, "Low": 100.0, "Close": 102.0, "Volume": 1000.0},
            index=pd.Index(new_dates, name="Date"),
        )

    monkeypatch.setattr(yfinance, "download", mock_download)
    result_df = data_ingestion.fetch_data(
        incremental=True, start_date="2025-01-01", end_date="2025-01-10"
    )

    # AKBNK iki kez (incremental + split rebuild), GARAN bir kez indirilmeli
    akbnk_starts = [s for t, s, _ in download_calls if t == "AKBNK.IS"]
    garan_starts = [s for t, s, _ in download_calls if t == "GARAN.IS"]
    assert akbnk_starts == ["2025-01-04", "2025-01-01"]
    assert garan_starts == ["2025-01-04"]
    assert (result_df[result_df["ticker"] == "AKBNK"]["close"] == 50.0).all()


def test_fetch_incremental_ignores_empty_adj_close_column(two_tickers, monkeypatch):
    """Boş yfinance yanıtındaki ekstra 'Adj Close' sütunu CSV'yi NaN ile zehirlememeli."""
    import os

    existing_dates = pd.bdate_range("2025-01-01", periods=3)
    existing_rows = [
        {
            "Date": d.strftime("%Y-%m-%d"),
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
            "ticker": t,
        }
        for t in ["AKBNK", "GARAN"]
        for d in existing_dates
    ]
    os.makedirs(os.path.dirname(config.DATA_PATH), exist_ok=True)
    pd.DataFrame(existing_rows).to_csv(config.DATA_PATH, index=False)

    def mock_empty_download(ticker, start=None, end=None, **kwargs):
        return pd.DataFrame(
            columns=["Adj Close", "Close", "High", "Low", "Open", "Volume"],
            index=pd.DatetimeIndex([], name="Date"),
        )

    monkeypatch.setattr(yfinance, "download", mock_empty_download)
    result_df = data_ingestion.fetch_data(
        incremental=True, start_date="2025-01-01", end_date="2025-01-10"
    )
    assert "adj close" not in [c.lower() for c in result_df.columns]
    assert len(result_df) == len(existing_rows)
