"""Ortak UI bileşenleri, veri önbellekleme ve yardımcı fonksiyonlar."""

import os

import pandas as pd
import streamlit as st
import xgboost as xgb

from src.core import config
from src.data import live_data, live_market
from src.modeling import ensemble
from src.quant import scanner
from src.ui import palette

# Tüm sayfalarda kaydırma/zoom kilitli, temiz Plotly yapılandırması
LOCKED_PLOTLY_CONFIG: dict[str, object] = {
    "scrollZoom": False,
    "displayModeBar": False,
    "doubleClick": False,
    "responsive": True,
    "displaylogo": False,
}

# Tarama tablolarında sayıların tutarlı ondalıkla gösterimi
SCAN_COLUMN_CONFIG = {
    "Son Fiyat (TL)": st.column_config.NumberColumn(format="%.2f"),
    "Günlük Değişim (%)": st.column_config.NumberColumn(format="%.2f"),
    "Yükseliş Olasılığı (%)": st.column_config.NumberColumn(format="%.1f"),
    "Sektör": st.column_config.TextColumn("Sektör"),
}


@st.cache_resource
def load_model():
    """Eğitilmiş XGBoost modelini önbellekten yükler."""
    model = xgb.XGBClassifier()
    model.load_model(config.MODEL_PATH)
    return model


@st.cache_resource
def load_ensemble_model():
    """Diskteki XGBoost + LightGBM + CatBoost topluluk modelini önbellekten yükler."""
    return ensemble.load_ensemble_predictor(xgb_model=load_model())


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_macro_data():
    """Makro ekonomik göstergeleri (BIST 100, USD/TRY vb.) canlı (60 sn TTL) çeker."""
    return live_data.fetch_macro_frame()


@st.cache_data(ttl=60, show_spinner=False)
def get_prediction_data(ticker):
    """Seçili hisse için canlı fiyat ve hesaplanmış öznitelikleri (60 sn TTL) döner."""
    macro_data = get_cached_macro_data()
    return live_data.fetch_live_frame(ticker, macro_data=macro_data)


@st.cache_data(ttl=120, show_spinner=False)
def get_cached_market_scan(tickers):
    """Tüm BIST 100 hisselerini 3-model ensemble (yoksa XGBoost) ile canlı (120 sn TTL) tarar."""
    model = load_ensemble_model() or load_model()
    return scanner.scan_market(tickers, model, include_macro=True)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_historical_dataset() -> pd.DataFrame:
    """Tarihsel BIST 100 veri setini (data/bist100/) önbellekli okur."""
    if not os.path.exists(config.DATA_PATH):
        return pd.DataFrame()
    from src.data import ingestion

    return ingestion.load_dataset(config.DATA_PATH)


@st.cache_data(ttl=15, show_spinner=False)
def get_cached_live_market_quotes() -> dict[str, live_market.LiveQuote]:
    """BIST 100 hisselerinin canlı seans kotasyonlarını tek merkezden (15 sn TTL) tazeler."""
    return live_market.fetch_live_quotes()


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent: str = palette.ACCENT_OCHRE,
    value_color: str = palette.TEXT_PRIMARY,
) -> str:
    """Sanzo Wada stilinde tek bir kurumsal KPI özet kartı HTML'i döndürür."""
    sub_html = (
        f'<div style="font-size: 0.76rem; color: {palette.TEXT_SECONDARY};">{subtext}</div>'
        if subtext
        else ""
    )
    return (
        f'<div style="background: {palette.BG_SURFACE}; '
        f"border: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-top: 3px solid {accent}; border-radius: 10px; "
        f"padding: 13px 15px; min-height: 92px; "
        f'box-shadow: 0 3px 10px rgba(0,0,0,0.20);">'
        f'<div style="font-size: 0.72rem; font-weight: 700; color: {palette.TEXT_MUTED}; '
        f'text-transform: uppercase; letter-spacing: 0.45px; margin-bottom: 5px;">{label}</div>'
        f'<div style="font-size: 1.24rem; font-weight: 800; color: {value_color}; '
        f'line-height: 1.18; margin-bottom: 4px;">{value}</div>'
        f"{sub_html}"
        f"</div>"
    )


def render_section_banner(
    title: str,
    subtitle: str,
    accent: str = palette.ACCENT_OCHRE,
) -> None:
    """Tablo veya alt modül üstünde ince sol şeritli editoryal başlık çubuğu."""
    st.markdown(
        f'<div style="border-left: 3px solid {accent}; padding: 2px 0 2px 11px; '
        f'margin: 6px 0 10px 0;">'
        f'<div style="font-size: 0.98rem; font-weight: 700; color: {palette.TEXT_PRIMARY};">'
        f"{title}</div>"
        f'<div style="font-size: 0.78rem; color: {palette.TEXT_MUTED};">{subtitle}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_lazy_ticker_header(selected_ticker: str) -> None:
    """OHLCV yüklemeyen hızlı görünümlerde aktif hisse ve sektör bağlam şeridi gösterir."""
    sector = config.get_ticker_sector(selected_ticker)
    st.markdown(
        f'<div style="background: {palette.BG_SURFACE}; '
        f"border: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-left: 3px solid {palette.ACCENT_OCHRE}; border-radius: 8px; "
        f"padding: 8px 14px; margin-bottom: 14px; display: flex; "
        f'justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">'
        f'<span style="font-size: 0.88rem; color: {palette.TEXT_PRIMARY};">'
        f"<strong>{selected_ticker}</strong> &nbsp;·&nbsp; "
        f'<span style="color: {palette.TEXT_SECONDARY};">Sektör: '
        f'<strong style="color: {palette.ACCENT_OCHRE_LIGHT};">{sector}</strong></span></span>'
        f'<span style="font-size: 0.78rem; color: {palette.TEXT_MUTED};">'
        f"BIST 100 Kurumsal Analiz</span></div>",
        unsafe_allow_html=True,
    )


def render_safely(render):
    """Bir sekmedeki hata yalnızca o sekmede gösterilir; diğer sekmeler çalışmaya devam eder."""
    try:
        render()
    except ValueError as e:
        st.warning(f"⚠️ {e}")
    except Exception as e:
        st.error(f"Bir hata oluştu: {e}")
