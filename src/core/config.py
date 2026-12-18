# src/core/config.py
import os

# Proje ana dizini (src/core/config.py -> 3 seviye yukarı = repo kökü)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "bist30_combined.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgb_bist_model.json")
MODEL_META_PATH = os.path.join(BASE_DIR, "models", "xgb_bist_model_meta.json")
EXPERIMENT_HISTORY_PATH = os.path.join(BASE_DIR, "models", "experiment_history.json")
MODEL_PLOTS_DIR = os.path.join(BASE_DIR, "models", "plots")

# MLOps: MLflow Tracking & Champion/Challenger Terfi Ayarları
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "BIST-Trend-Forecaster")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "bist30-trend-xgb")
PROMOTION_TOLERANCE = 0.003

# BIST 30 Hisseleri (Likiditesi yüksek, manipülasyonu zor)
TICKERS = [
    "AKBNK.IS",
    "ARCLK.IS",
    "ASELS.IS",
    "BIMAS.IS",
    "EKGYO.IS",
    "ENKAI.IS",
    "EREGL.IS",
    "FROTO.IS",
    "GARAN.IS",
    "GUBRF.IS",
    "HALKB.IS",
    "HEKTS.IS",
    "ISCTR.IS",
    "KCHOL.IS",
    "KOZAA.IS",
    "KOZAL.IS",
    "KRDMD.IS",
    "PETKM.IS",
    "PGSUS.IS",
    "SAHOL.IS",
    "SASA.IS",
    "SISE.IS",
    "TCELL.IS",
    "THYAO.IS",
    "TKFEN.IS",
    "TOASO.IS",
    "TSKB.IS",
    "TTKOM.IS",
    "TUPRS.IS",
    "YKBNK.IS",
]

# Yahoo Finance'te sembolü/adı değişen hisseler için eşleme tablosu
# (24 Kasım 2025: KOZAL -> TRALT (Türk Altın), KOZAA -> TRMET (TR Anadolu Metal))
TICKER_YAHOO_MAP = {
    "KOZAL.IS": "TRALT.IS",
    "KOZAA.IS": "TRMET.IS",
    "TRALT.IS": "TRALT.IS",
    "TRMET.IS": "TRMET.IS",
}

# BIST 30 hisseleri sektör eşlemesi
TICKER_SECTORS = {
    "AKBNK.IS": "Bankacılık",
    "ARCLK.IS": "Dayanıklı Tüketim",
    "ASELS.IS": "Savunma & Teknoloji",
    "BIMAS.IS": "Perakende",
    "EKGYO.IS": "Gayrimenkul",
    "ENKAI.IS": "İnşaat & Taahhüt",
    "EREGL.IS": "Demir-Çelik",
    "FROTO.IS": "Otomotiv",
    "GARAN.IS": "Bankacılık",
    "GUBRF.IS": "Kimya & Gübre",
    "HALKB.IS": "Bankacılık",
    "HEKTS.IS": "Tarım & Kimya",
    "ISCTR.IS": "Bankacılık",
    "KCHOL.IS": "Holding",
    "KOZAA.IS": "Madencilik",
    "KOZAL.IS": "Madencilik",
    "KRDMD.IS": "Demir-Çelik",
    "PETKM.IS": "Petrokimya",
    "PGSUS.IS": "Ulaştırma & Havacılık",
    "SAHOL.IS": "Holding",
    "SASA.IS": "Tekstil & Kimya",
    "SISE.IS": "Cam & Sanayi",
    "TCELL.IS": "Telekomünikasyon",
    "THYAO.IS": "Ulaştırma & Havacılık",
    "TKFEN.IS": "İnşaat & Taahhüt",
    "TOASO.IS": "Otomotiv",
    "TSKB.IS": "Bankacılık",
    "TTKOM.IS": "Telekomünikasyon",
    "TUPRS.IS": "Enerji & Petrol",
    "YKBNK.IS": "Bankacılık",
}


def get_ticker_sector(ticker: str) -> str:
    """Hissenin sektörünü döndürür (.IS eki olsa da olmasa da)."""
    if ticker in TICKER_SECTORS:
        return TICKER_SECTORS[ticker]
    norm = ticker.replace(".IS", "").replace("=X", "") + ".IS"
    return TICKER_SECTORS.get(norm, "Diğer")


# Eğitim için kaç yıllık veri çekilsin?
START_DATE = "2018-01-01"
END_DATE = "2025-12-08"  # Bugüne kadar

# Yön sinyali için nötr bant: bu aralıktaki olasılıklar yazı-turadan ayırt edilemez
# prob >= HIGH -> yükseliş, prob <= LOW -> düşüş, arası -> nötr / belirsiz
PROB_THRESHOLD_HIGH = 0.53
PROB_THRESHOLD_LOW = 0.47

# LLM ve KAP Bildirim Analizi Yapılandırması (#70)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODELS = (
    "gemini-3.1-flash-lite-preview",
    "gemini-3.1-flash-lite",
)
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "20"))

# Financial Analyst Chatbot & RAG Entegrasyonu
COLAB_LLM_URL = os.getenv(
    "COLAB_LLM_URL",
    "https://attentive-uncanny-usual.ngrok-free.dev",
)
FINANCIAL_CHATBOT_URL = os.getenv(
    "FINANCIAL_CHATBOT_URL",
    "https://financial-analyst-chatbot-project.streamlit.app",
)
FINANCIAL_CHATBOT_API_URL = os.getenv("FINANCIAL_CHATBOT_API_URL", "")
FINANCIAL_CHATBOT_RAW_REPO = os.getenv(
    "FINANCIAL_CHATBOT_RAW_REPO",
    "themuhammedguler/Financial-Analyst-ChatBot-Project",
)
FINANCIAL_CHATBOT_TIMEOUT_SECONDS = float(os.getenv("FINANCIAL_CHATBOT_TIMEOUT_SECONDS", "3.0"))

# Ziyaretçi & Trafik Analitiği (Gizlilik dostu GoatCounter & Google Analytics)
GOATCOUNTER_CODE = os.getenv("GOATCOUNTER_CODE", "bist-trend-forecaster")
GA_TRACKING_ID = os.getenv("GA_TRACKING_ID", "")

# Makro ve piyasa göstergeleri (BIST 100 endeksi ve USD/TRY kuru) (#10)
INDEX_TICKER = "XU100.IS"
FX_TICKER = "USDTRY=X"
MACRO_TICKERS = [INDEX_TICKER, FX_TICKER]

# Modelin girdi olarak kullandığı teknik göstergeler, rejim ve takvim öznitelikleri
# (Single Source of Truth - 24 Feature, v4.0/v4.1 enflasyon-bağımsız rejim katmanı dahil)
FEATURES = [
    "rsi",
    "macd",
    "sma_10_ratio",
    "sma_50_ratio",
    "bb_width",
    "volatility",
    "lag_1_ret",
    "lag_2_ret",
    "vol_change",
    "day_of_week",
    "month",
    "xu100_ret",
    "rel_strength_bist",
    "usdtry_change",
    "mfi",
    "vol_ratio",
    "stoch_k",
    "williams_r",
    "roc_5",
    "atr_ratio",
    "ret_vol_10",
    "macd_ratio",
    "dist_high_20",
    "xu100_trend_20",
]
