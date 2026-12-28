# tests/test_app_ui.py - app.py'yi streamlit.testing.v1.AppTest ile uçtan uca test eder
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost
import yfinance
from streamlit.testing.v1 import AppTest

from src.core import config
from src.core import config as src_config
from src.data import features
from src.fundamental import kap_news
from src.modeling import explain

APP_PATH = str(Path(__file__).resolve().parents[2] / "app.py")
DEFAULT_TICKER = config.TICKERS[0]
DEFAULT_TICKER_CLEAN = DEFAULT_TICKER.replace(".IS", "")

DISPLAYED_COLUMNS = ["rsi", "macd", "sma_10", "sma_50", "volatility"]


def _disable_macro(monkeypatch):
    for cfg in (config, src_config):
        monkeypatch.setattr(cfg, "MACRO_TICKERS", [])


def _fake_download_panel(n_days=130, ticker=DEFAULT_TICKER):
    """yf.download(period='6mo')'un gerçek şeklini (MultiIndex sütunlar, 'Date'
    index'i) taklit eden deterministik bir OHLCV paneli üretir. Fiyat serisine
    SON günde belirgin bir sıçrama eklenir ki 'bir gün önceki' veri ile
    'bugünkü' veri UI testinde kolayca ayırt edilebilsin."""
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    close = 100.0 + np.arange(n_days) * 0.05
    close[-1] += 15.0

    panel = pd.DataFrame(
        {
            "Close": close,
            "High": close + 1,
            "Low": close - 1,
            "Open": close - 0.5,
            "Volume": np.full(n_days, 1_000_000.0),
        },
        index=pd.Index(dates, name="Date"),
    )
    panel.columns = pd.MultiIndex.from_product([panel.columns, [ticker]], names=["Price", "Ticker"])
    return panel


def _expected_last_row(panel, ticker=DEFAULT_TICKER):
    """app.py'nin get_prediction_data() içindeki yeniden adlandırma adımlarını
    bire bir uygular, ardından CANLI TAHMİN için doğru davranışı (son günün
    düşürülmemesi) kullanarak beklenen son satırı üretir."""
    df = panel.copy()
    df.columns = df.columns.get_level_values(0)
    df["ticker"] = ticker.replace(".IS", "")
    df.reset_index(inplace=True)
    df.rename(
        columns={
            c: ("Date" if c.lower() == "date" else c if c == "ticker" else c.lower())
            for c in df.columns
        },
        inplace=True,
    )
    processed = features.add_features(df, drop_incomplete_target=False)
    return processed.iloc[[-1]]


@pytest.fixture
def patched_download(monkeypatch):
    """Tek sembol istekleri için `panel`, BIST 30 taramasının toplu isteği için
    (sembol, alan) sütunlu bir toplu panel döndürür."""
    _disable_macro(monkeypatch)
    panel = _fake_download_panel()

    def download(tickers, *args, **kwargs):
        if isinstance(tickers, str):
            return panel.copy()
        single = panel.copy()
        single.columns = single.columns.get_level_values(0)
        return pd.concat({sym: single for sym in tickers}, axis=1)

    monkeypatch.setattr(yfinance, "download", download)
    monkeypatch.setattr(
        "src.fundamental.kap_news.fetch_latest_disclosures",
        lambda ticker, limit=5, custom_fetcher=None: [],
    )
    return panel


def test_app_renders_a_single_prediction_without_error(patched_download):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    assert not any("Bir hata oluştu" in e.value for e in at.error)

    # Yön kutusu ve güven skoru, sinyalin rengini taşıyan iki kutu olarak render edilmeli.
    assert len(at.success) + len(at.warning) + len(at.error) == 2
    assert len(at.metric) == 1


def test_app_uses_most_recent_trading_day_for_prediction(patched_download):
    """Canlı tahminde kullanılan son gün göstergeleri, en güncel (bugünkü) güne
    ait olmalı - bir önceki güne değil."""
    expected = _expected_last_row(patched_download)[DISPLAYED_COLUMNS]

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    displayed = at.dataframe[0].value[DISPLAYED_COLUMNS]

    pd.testing.assert_frame_equal(
        displayed.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_exact=False,
    )


def _plotly_charts(at):
    return at.get("plotly_chart")


def _chart_traces(at):
    """Her Plotly grafiğinin iz (trace) listesi."""
    return [json.loads(chart.proto.spec)["data"] for chart in _plotly_charts(at)]


def test_explanation_replaces_static_rsi_rules(patched_download):
    """Fikstürde RSI 100'dür; eski kural tabanlı metin "aşırı alım" basardı."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    texts = [m.value for m in at.markdown]
    assert not any("aşırı alım" in t or "aşırı satım" in t for t in texts)
    assert any("tahminini" in t for t in texts)


def test_explanation_matches_model_contributions(patched_download):
    """UI'daki özet, aynı satır için modelin gerçek TreeSHAP katkılarıyla tutarlı olmalı."""
    model = xgboost.XGBClassifier()
    model.load_model(config.MODEL_PATH)
    row = _expected_last_row(patched_download)[model.get_booster().feature_names]
    explanation, _ = explain.explain_prediction(model, row)
    expected_summary = explain.summarize_drivers(explanation, DEFAULT_TICKER_CLEAN)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert expected_summary in [m.value for m in at.markdown]


def test_explanation_renders_contribution_waterfall(patched_download):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    wf_traces = [
        trace for traces in _chart_traces(at) for trace in traces if trace["type"] == "waterfall"
    ]
    assert len(wf_traces) >= 1
    # Top-8 gösterge + 'Diğer N Gösterge' + 'Ortalama' + 'Tahmin' <= 11 çubuk olmalı
    assert len(wf_traces[0]["x"]) <= 11


@pytest.fixture
def fixed_probability(monkeypatch):
    """Modelin artış olasılığını sabitler; UI'ın sinyal etiketlemesini
    eğitilmiş modelden bağımsız test etmeyi sağlar."""

    def _set(prob):
        monkeypatch.setattr(
            xgboost.XGBClassifier,
            "predict_proba",
            lambda self, X: np.tile([1.0 - prob, prob], (len(X), 1)),
        )

    return _set


def _boxes(at):
    return {
        "success": [e.value for e in at.success],
        "warning": [e.value for e in at.warning],
        "error": [e.value for e in at.error],
    }


@pytest.mark.parametrize(
    "prob, kind, label",
    [
        (0.60, "success", "YÜKSELİŞ"),
        (0.50, "warning", "NÖTR"),
        (0.40, "error", "DÜŞÜŞ"),
    ],
)
def test_direction_and_confidence_share_signal_color(
    patched_download, fixed_probability, prob, kind, label
):
    fixed_probability(prob)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    boxes = _boxes(at)
    # Yön kutusu ve güven skoru aynı renkte (aynı türde) render edilmeli
    assert len(boxes[kind]) == 2
    assert any(label in v for v in boxes[kind])
    assert any(f"%{prob * 100:.1f}" in v for v in boxes[kind])
    assert sum(len(v) for v in boxes.values()) == 2


@pytest.mark.parametrize("prob", [0.49, 0.50, 0.51])
def test_coin_flip_probabilities_render_as_neutral(patched_download, fixed_probability, prob):
    fixed_probability(prob)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert any("NÖTR" in e.value for e in at.warning)
    assert not any("YÜKSELİŞ" in e.value for e in at.success)
    assert not any("DÜŞÜŞ" in e.value for e in at.error)


def test_min_confidence_slider_widens_neutral_band(patched_download, fixed_probability):
    fixed_probability(0.56)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    slider = at.slider(key="min_confidence_slider")
    assert len(at.sidebar.slider) == 0
    assert slider.value == pytest.approx(0.53)
    assert any("YÜKSELİŞ" in e.value for e in at.success)

    slider.set_value(0.60).run()

    assert list(at.exception) == []
    assert any("NÖTR" in e.value for e in at.warning)
    assert not at.success


def _backtest_table(at):
    return next(df.value for df in at.dataframe if "Toplam Getiri (%)" in df.value.columns)


def test_backtest_compares_model_strategy_with_buy_and_hold(patched_download):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    assert any("Backtest" in h.value for h in at.subheader)
    curves = [
        t
        for traces in _chart_traces(at)
        for t in traces
        if t.get("name") in ("Model Stratejisi", "Al ve Tut")
    ]
    assert sorted(t["name"] for t in curves) == ["Al ve Tut", "Model Stratejisi"]

    table = _backtest_table(at)
    assert list(table.index) == ["Model Stratejisi", "Al ve Tut"]
    assert list(table.columns) == [
        "Toplam Getiri (%)",
        "Sharpe Oranı",
        "Maks. Değer Kaybı (%)",
        "Kazanma Oranı (%)",
        "Kâr Faktörü",
    ]


def test_backtest_matches_buy_and_hold_when_always_bullish(patched_download, fixed_probability):
    fixed_probability(0.60)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    table = _backtest_table(at)
    assert table.loc["Al ve Tut", "Toplam Getiri (%)"] > 0
    pd.testing.assert_series_equal(
        table.loc["Model Stratejisi"], table.loc["Al ve Tut"], check_names=False
    )


def test_backtest_stays_in_cash_when_never_bullish(patched_download, fixed_probability):
    fixed_probability(0.50)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    table = _backtest_table(at)
    assert table.loc["Model Stratejisi", "Toplam Getiri (%)"] == 0
    assert table.loc["Model Stratejisi", "Maks. Değer Kaybı (%)"] == 0
    assert table.loc["Al ve Tut", "Toplam Getiri (%)"] > 0


def test_backtest_uses_selected_confidence_threshold(patched_download, fixed_probability):
    fixed_probability(0.56)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert _backtest_table(at).loc["Model Stratejisi", "Toplam Getiri (%)"] > 0

    at.slider(key="min_confidence_slider").set_value(0.60).run()
    assert _backtest_table(at).loc["Model Stratejisi", "Toplam Getiri (%)"] == 0


def test_backtest_caption_reports_exposure_and_trades(patched_download, fixed_probability):
    fixed_probability(0.60)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Hep yükseliş sinyali: tüm günlerde hissede, yalnızca ilk giriş işlemi
    assert any(
        "Hissede kalınan gün oranı: %100" in c.value and "Pozisyon değişikliği: 1" in c.value
        for c in at.caption
    )


def test_backtest_commission_slider_reduces_net_return(patched_download, fixed_probability):
    fixed_probability(0.60)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    table_gross = _backtest_table(at)
    gross_return = table_gross.loc["Model Stratejisi", "Toplam Getiri (%)"]

    # Komisyon slider'ı Backtest bölümünden ayarlanır (0.20%)
    at.slider(key="commission_rate_slider").set_value(0.20).run()

    table_net = _backtest_table(at)
    net_return = table_net.loc["Model Stratejisi", "Toplam Getiri (%)"]

    assert net_return < gross_return
    assert any("komisyon ve kayma maliyeti yansıtılmıştır" in c.value for c in at.caption)


def test_app_market_scanner_tab_triggers_and_renders(patched_download):
    """BIST 30 Fırsat Radarı kartından 'BIST 30 Taramasını Başlat' butonuna basıldığında
    Top 5 Yükseliş, Top 5 Düşüş ve tüm BIST 30 tablolarının hatasız render edildiğini doğrular."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_scanner").click().run()

    # Tarama butonuna tıkla ve yeniden çalıştır
    at.button(key="btn_start_scan").click().run()

    assert list(at.exception) == []
    assert not any("Bir hata oluştu" in e.value for e in at.error)

    # En az 3 sıralama tablosu olmalı: Top 5 Yükseliş, Top 5 Düşüş ve Liderlik Tablosu
    assert len(at.dataframe) >= 3
    leaderboard = at.dataframe[-1].value
    assert "Hisse" in leaderboard.columns
    assert "Sektör" in leaderboard.columns
    assert "Yükseliş Olasılığı (%)" in leaderboard.columns
    assert len(leaderboard) == len(config.TICKERS)


def test_app_market_scanner_sector_filter(patched_download):
    """Fırsat Radarı bölümünde sektörel ve sinyal yönü filtrelemelerinin çalıştığını doğrular."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_scanner").click().run()
    at.button(key="btn_start_scan").click().run()

    assert len(at.multiselect) >= 1
    sector_filter = at.multiselect[0]
    sector_filter.select("Bankacılık").run()

    filtered_leaderboard = at.dataframe[-1].value
    assert (filtered_leaderboard["Sektör"] == "Bankacılık").all()
    assert len(filtered_leaderboard) < len(config.TICKERS)

    # Sinyal Yönü Filtresi: "Yükseliş" seçildiğinde olasılık >= %52 hisseler kalmalı
    sig_select = at.selectbox(key="scanner_signal_filter")
    sig_select.select("Yükseliş").run()
    assert list(at.exception) == []
    if len(at.dataframe) >= 1 and "Yükseliş Olasılığı (%)" in at.dataframe[-1].value.columns:
        assert (at.dataframe[-1].value["Yükseliş Olasılığı (%)"] >= 52.0).all()


def test_cached_data_does_not_leak_between_tests_first(monkeypatch):
    """Aynı hisse için bir önceki testin önbelleğe aldığı veri, sonraki testte
    farklı bir veri ile yamalanan yf.download'ı gölgelememeli (bkz. _second)."""
    panel = _fake_download_panel()
    monkeypatch.setattr(yfinance, "download", lambda *args, **kwargs: panel.copy())

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert at.metric[0].value == f"{panel[('Close', DEFAULT_TICKER)].iloc[-1]:.2f} TL"


def test_cached_data_does_not_leak_between_tests_second(monkeypatch):
    panel = _fake_download_panel()
    panel.iloc[:, :4] *= 3  # Fiyatlar 3 katı
    monkeypatch.setattr(yfinance, "download", lambda *args, **kwargs: panel.copy())

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert at.metric[0].value == f"{panel[('Close', DEFAULT_TICKER)].iloc[-1]:.2f} TL"


def test_scanner_tab_stays_usable_when_selected_ticker_has_no_data(monkeypatch):
    """Yan menüde seçili hissenin verisi alınamadığında teknik görünüm uyarı
    göstermeli; Fırsat Radarı bölümü kullanılabilir kalmalı."""
    panel = _fake_download_panel()
    monkeypatch.setattr(
        yfinance,
        "download",
        lambda ticker, *args, **kwargs: (
            pd.DataFrame() if ticker == DEFAULT_TICKER else panel.copy()
        ),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert any("piyasa verisi alınamadı" in w.value for w in at.warning)
    at.sidebar.button(key="nav_card_scanner").click().run()
    assert any(b.key == "btn_start_scan" for b in at.button)


def test_scanner_lists_tickers_without_data(monkeypatch):
    panel = _fake_download_panel()
    single = panel.copy()
    single.columns = single.columns.get_level_values(0)

    def download(tickers, *args, **kwargs):
        if isinstance(tickers, str):
            return panel.copy()
        empty = pd.DataFrame(np.nan, index=single.index, columns=single.columns)
        return pd.concat({sym: (empty if sym == "SASA.IS" else single) for sym in tickers}, axis=1)

    monkeypatch.setattr(yfinance, "download", download)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_scanner").click().run()
    at.button(key="btn_start_scan").click().run()

    assert list(at.exception) == []
    assert any("1 hisse için veri alınamadı" in w.value and "SASA" in w.value for w in at.warning)
    assert len(at.dataframe[-1].value) == len(config.TICKERS) - 1


def test_refresh_button_appears_right_after_first_scan(patched_download):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_scanner").click().run()
    assert not any(b.key == "btn_refresh_scan" for b in at.button)

    at.button(key="btn_start_scan").click().run()

    assert any(b.key == "btn_refresh_scan" for b in at.button)


def test_scanner_tables_use_consistent_number_formats(patched_download):
    import json

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_scanner").click().run()
    at.button(key="btn_start_scan").click().run()

    scan_tables = at.dataframe[-3:]
    assert len(scan_tables) == 3
    for table in scan_tables:
        formats = {
            col: cfg["type_config"]["format"]
            for col, cfg in json.loads(table.proto.columns).items()
            if "format" in cfg.get("type_config", {})
        }
        assert formats["Son Fiyat (TL)"] == "%.2f"
        assert formats["Günlük Değişim (%)"] == "%.2f"
        assert formats["Yükseliş Olasılığı (%)"] == "%.1f"


def test_unreachable_yahoo_shows_friendly_warning_instead_of_error(monkeypatch):
    def download(*args, **kwargs):
        raise ConnectionError("Max retries exceeded")

    monkeypatch.setattr(yfinance, "download", download)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    assert list(at.error) == []
    assert any("bağlantı sorunu" in w.value for w in at.warning)


def test_app_renders_session_calendar_caption(patched_download):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    assert any(
        "Analiz Edilen Son Kapanış" in c.value and "Hedef Seans" in c.value for c in at.caption
    )


def test_app_renders_weekend_notice_on_weekends(patched_download, monkeypatch):
    from src.core import session_calendar as sc

    orig_get_info = sc.get_session_info

    def fake_get_info(last_date, now=None):
        return orig_get_info(last_date, now=pd.Timestamp("2026-10-03 12:00:00"))  # Cumartesi

    monkeypatch.setattr(sc, "get_session_info", fake_get_info)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    assert any("Hafta Sonu Bildirimi" in i.value for i in at.info)


def test_app_renders_model_metadata_in_sidebar(patched_download):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_drift").click().run()

    assert list(at.exception) == []
    markdown_texts = [w.value for w in at.markdown]
    assert any("Sürüm:" in t for t in markdown_texts)
    assert any("Test Doğruluğu:" in t for t in markdown_texts)
    assert list(at.title) == []
    assert not any("Kompozit Skor:" in t for t in markdown_texts)


@pytest.fixture
def counted_download(monkeypatch):
    """Tek sembol isteklerini sayan sahte yf.download; önbellek isabetini ölçmek için."""
    _disable_macro(monkeypatch)
    panel = _fake_download_panel()
    calls = []

    def download(tickers, *args, **kwargs):
        calls.append(tickers)
        return panel.copy()

    monkeypatch.setattr(yfinance, "download", download)
    return calls


def test_rerun_with_same_ticker_is_served_from_cache(counted_download):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert counted_download == [DEFAULT_TICKER]

    at.slider(key="min_confidence_slider").set_value(0.60).run()

    assert list(at.exception) == []
    assert counted_download == [DEFAULT_TICKER]


def test_sidebar_has_no_manual_refresh_button(counted_download):
    """Manuel 'Verileri Yenile' butonu ve durum rozeti yan menüde yer almamalıdır."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    assert not any(b.key == "btn_refresh_data" for b in at.sidebar.button)
    assert not any("Canlı Veri Akışı Aktif" in m.value for m in at.sidebar.markdown)


def test_switching_tickers_fetches_live_and_reuses_short_window(counted_download):
    """Hisse değiştirildiğinde yeni hisse canlı çekilir, kısa pencere içinde tekrar indirilmez."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.selectbox[0].select("GARAN").run()
    at.sidebar.selectbox[0].select(DEFAULT_TICKER_CLEAN).run()

    assert list(at.exception) == []
    assert counted_download == [DEFAULT_TICKER, "GARAN.IS"]


def test_app_renders_macro_indicators_expander(monkeypatch):
    panel = _fake_download_panel()
    macro_tuples = [("XU100.IS", "Close"), ("USDTRY=X", "Close")]
    cols = pd.MultiIndex.from_tuples(macro_tuples, names=["Ticker", "Price"])
    macro_df = pd.DataFrame(
        [[1000.0, 30.0], [1020.0, 30.3]],
        index=panel.index[-2:],
        columns=cols,
    )
    monkeypatch.setattr(config, "MACRO_TICKERS", ["XU100.IS", "USDTRY=X"])

    def download(tickers, *args, **kwargs):
        if isinstance(tickers, list) and set(tickers) == {"XU100.IS", "USDTRY=X"}:
            return macro_df
        return panel.copy()

    monkeypatch.setattr(yfinance, "download", download)
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_risk_desk").click().run()
    assert list(at.exception) == []
    assert len(at.expander) == 0
    md_texts = [m.value for m in at.markdown]
    assert any("Makro Piyasa Göstergeleri" in t for t in md_texts)


def test_app_renders_data_drift_expander(patched_download):
    """Yan menüden seçildiğinde veri sapması (Drift/PSI) sayfası ve tablosu render edilmeli."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_drift").click().run()
    assert list(at.exception) == []
    subheaders = [s.value for s in at.subheader]
    assert any("Veri & Öznitelik Sapması" in s for s in subheaders)
    drift_tables = [
        df.value
        for df in at.dataframe
        if "Öznitelik" in df.value.columns and "PSI" in df.value.columns
    ]
    assert len(drift_tables) == 1
    assert "PSI" in drift_tables[0].columns
    assert "Rozet" in drift_tables[0].columns


def test_app_renders_kap_llm_expander(monkeypatch, patched_download):
    """Yan menüden seçildiğinde KAP & LLM temel analiz sayfası render edilmeli (#70)."""
    sample_news = [
        kap_news.parse_raw_news_item(DEFAULT_TICKER_CLEAN, {"title": "Yeni İş İlişkisi ve Sipariş"})
    ]
    monkeypatch.setattr(
        "src.fundamental.kap_news.fetch_latest_disclosures",
        lambda ticker, limit=5, custom_fetcher=None: sample_news,
    )
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_kap").click().run()
    assert list(at.exception) == []
    subheaders = [s.value for s in at.subheader]
    assert any("Yapay Zeka Temel Analiz & KAP Yorumu" in s for s in subheaders)
    kap_tables = [
        df.value
        for df in at.dataframe
        if "Kategori" in df.value.columns and "Başlık" in df.value.columns
    ]
    assert len(kap_tables) == 1
    assert "Yeni İş İlişkisi" in kap_tables[0]["Başlık"].iloc[0]


def test_app_title_renders_correctly(patched_download):
    """Ana başlığın beklenen metinle render edildiğini doğrular."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert list(at.exception) == []
    assert len(at.title) >= 1
    assert "Borsa İstanbul Yapay Zeka Yön Tahmini" in at.title[0].value


def test_app_renders_kelly_risk_sizing_expander(patched_download):
    """Risk Masası & Teknik Detaylar sekmesinde Kelly ve gruplanmış kartlar açık render edilmeli."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_risk_desk").click().run()
    assert list(at.exception) == []
    assert len(at.expander) == 0
    md_texts = [m.value for m in at.markdown]
    assert any("Sermaye Tahsisi & Pozisyon Boyutlandırma" in t for t in md_texts)
    assert any("Trend Gücü & İvme" in t for t in md_texts)
    assert any("Destek & Direnç Seviyeleri (TL)" in t for t in md_texts)
    assert any("Risk / Ödül Oranı (R:R)" in t for t in md_texts)
    assert any("Dinamik ATR Tabanlı Çıkış ve Hedef Seviyeleri (14G ATR)" in t for t in md_texts)


def test_app_backtest_with_kelly_checkbox(patched_download):
    """Backtest sekmesinde Kelly onay kutusu seçildiğinde dinamik strateji render edilmeli (#71)."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert list(at.exception) == []
    kelly_cb = [cb for cb in at.checkbox if "Kelly" in cb.label]
    assert len(kelly_cb) == 1
    kelly_cb[0].check().run()
    assert list(at.exception) == []
    table = _backtest_table(at)
    assert "Model (Kelly Dinamik)" in table.index


def test_scanner_renders_portfolio_allocation_expander(patched_download):
    """Fırsat radarında portföy dağılımı ve ısı haritası açık sekmelerde görünmeli."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_scanner").click().run()
    at.button(key="btn_start_scan").click().run()
    assert list(at.exception) == []
    md_texts = [m.value for m in at.markdown]
    assert any("Önerilen Portföy Sermaye Dağılımı" in t for t in md_texts)
    assert any("Sektörel Görünüm & Isı Haritası (Treemap)" in t for t in md_texts)


def test_app_renders_fundamental_summary_in_quant_and_sidebar_chatbot_link(patched_download):
    """Bilanço özeti Kantitatif Karne sekmesinde, Chatbot bağlantısı ise sol menü altında olmalı."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Sol menünün en altında özel HTML Chatbot CTA butonu olmalı (aktif hisse URL'sini taşımalı)
    sidebar_html = "\n".join(m.value for m in at.sidebar.markdown)
    assert "sidebar-chatbot-cta" in sidebar_html
    assert "Finans Chatbot'umuza Git" in sidebar_html
    assert f"ticker={DEFAULT_TICKER_CLEAN}" in sidebar_html

    # Kaldırılan tekrarlı kartlar artık yan menüde yer almamalı
    for removed in (
        "nav_card_fundamental",
        "nav_card_peer",
        "nav_card_simulator",
        "nav_card_macro_shock",
        "nav_card_audit",
    ):
        assert not any(b.key == removed for b in at.sidebar.button)

    # Kantitatif Karne & Rakip Analizi: Karne + Bilanço Özeti + Rakip Kıyaslama bir arada olmalı
    at.sidebar.button(key="nav_card_quant").click().run()
    assert list(at.exception) == []
    subheaders = [s.value for s in at.subheader]
    assert any("Derin Kantitatif Karne" in s for s in subheaders)
    assert any("Bilanço & Temel Görünüm Özeti" in s for s in subheaders)
    assert any("Rakip Kıyaslama Matrisi" in s for s in subheaders)
    assert not any("Makroekonomik Şok" in s for s in subheaders)

    # Simülasyon & Strateji Merkezi: Sanal Portföy + Makro Şok + Walk-Forward bir arada olmalı
    at.sidebar.button(key="nav_card_backtest_lab").click().run()
    assert list(at.exception) == []
    sim_subheaders = [s.value for s in at.subheader]
    assert any("Simülasyon & Strateji Merkezi" in s for s in sim_subheaders)
    assert any("Sanal Portföy" in s for s in sim_subheaders)
    assert any("Makroekonomik Şok & Tornado Duyarlılık Simülatörü" in s for s in sim_subheaders)


def test_app_respects_url_query_parameter_for_ticker(patched_download):
    """URL ?ticker=THYAO query parametresi ile başlatıldığında THYAO otomatik seçilmeli."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.query_params["ticker"] = "THYAO"
    at.run()
    assert list(at.exception) == []
    assert at.sidebar.selectbox[0].value == "THYAO"


def test_backtest_renders_explanation_expander(patched_download):
    """Backtest okuma rehberi açık görünmeli; ana sayfada yalnızca Çoklu Vade expander olmalı."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert list(at.exception) == []
    md_texts = [m.value for m in at.markdown]
    assert any("Bu Kıyaslama Grafiği Nasıl Okunmalı" in t for t in md_texts)
    assert len(at.expander) == 1
    assert "Çoklu Vade İhtimalleri ve Fiyat Koridoru" in at.expander[0].label


def test_app_renders_hybrid_decision_card(patched_download):
    """Tekli hisse sekmesinde kompozit skor ve hibrit karar rozeti render edilmeli."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert list(at.exception) == []
    markdown_texts = [m.value for m in at.markdown]
    assert any("Kompozit Skor:" in t for t in markdown_texts)
    assert any("Uyum Düzeyi:" in t for t in markdown_texts)


def test_sidebar_hides_analytics_badge_text(patched_download):
    """Yan menüde ziyaretçi analitiği metni gösterilmemeli; takip arka planda sürmelidir."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert list(at.exception) == []
    sidebar_captions = [c.value for c in at.sidebar.caption]
    assert not any("Ziyaretçi Analitiği" in c for c in sidebar_captions)


def test_app_renders_forward_tracking_expander(patched_download):
    """Model Doğrulama & MLOps merkezinde ileriye dönük takip (Forward Tracking) render edilmeli."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.button(key="nav_card_drift").click().run()
    assert list(at.exception) == []
    subheaders = [s.value for s in at.subheader]
    assert any("Gerçekleşen Model Başarısı" in s for s in subheaders)


def test_sidebar_uses_clickable_navigation_cards_without_radio(patched_download):
    """Analiz Menüsü radyo butonları yerine 7 tıklanabilir kurumsal karttan oluşmalıdır."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert list(at.exception) == []
    assert len(at.sidebar.radio) == 0
    for key in (
        "nav_card_technical",
        "nav_card_scanner",
        "nav_card_risk_desk",
        "nav_card_quant",
        "nav_card_kap",
        "nav_card_backtest_lab",
        "nav_card_drift",
    ):
        assert at.sidebar.button(key=key) is not None

    at.sidebar.button(key="nav_card_scanner").click().run()
    assert list(at.exception) == []
    assert any("BIST 100 Piyasa Fırsat Radarı" in s.value for s in at.subheader)

    at.sidebar.button(key="nav_card_risk_desk").click().run()
    assert list(at.exception) == []
    assert any("Risk Masası & Teknik Detaylar" in s.value for s in at.subheader)

    at.sidebar.button(key="nav_card_backtest_lab").click().run()
    assert list(at.exception) == []
    assert len(at.expander) == 0
    assert any("Simülasyon & Strateji Merkezi" in s.value for s in at.subheader)
    assert any("Makroekonomik Şok" in s.value for s in at.subheader)

    at.sidebar.button(key="nav_card_quant").click().run()
    assert list(at.exception) == []
    assert any("Derin Kantitatif Karne" in s.value for s in at.subheader)
    assert any("Rakip Kıyaslama Matrisi" in s.value for s in at.subheader)

    at.sidebar.button(key="nav_card_drift").click().run()
    assert list(at.exception) == []
    assert any("Model Doğrulama & MLOps Merkezi" in s.value for s in at.subheader)
