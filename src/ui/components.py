"""Ortak UI bileşenleri, veri önbellekleme ve yardımcı fonksiyonlar."""

import os

import pandas as pd
import streamlit as st
import xgboost as xgb

from src.core import config
from src.data import live_data, live_market
from src.modeling import ensemble
from src.quant import scanner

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
    """Tüm BIST 30 hisselerini 3-model ensemble (yoksa XGBoost) ile canlı (120 sn TTL) tarar."""
    model = load_ensemble_model() or load_model()
    return scanner.scan_market(tickers, model, include_macro=True)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_historical_dataset() -> pd.DataFrame:
    """Tarihsel BIST 30 veri setini (bist30_combined.csv) önbellekli okur."""
    if not os.path.exists(config.DATA_PATH):
        return pd.DataFrame()
    return pd.read_csv(config.DATA_PATH)


@st.cache_data(ttl=15, show_spinner=False)
def get_cached_live_market_quotes() -> dict[str, live_market.LiveQuote]:
    """BIST 30 hisselerinin canlı seans kotasyonlarını tek merkezden (15 sn TTL) tazeler."""
    return live_market.fetch_live_quotes()


def render_safely(render):
    """Bir sekmedeki hata yalnızca o sekmede gösterilir; diğer sekmeler çalışmaya devam eder."""
    try:
        render()
    except ValueError as e:
        st.warning(f"⚠️ {e}")
    except Exception as e:
        st.error(f"Bir hata oluştu: {e}")
