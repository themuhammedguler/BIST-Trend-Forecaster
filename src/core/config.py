# src/core/config.py
import os

# Proje ana dizini (src/core/config.py -> 3 seviye yukarı = repo kökü)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "bist100")
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgb_bist_model.json")
MODEL_META_PATH = os.path.join(BASE_DIR, "models", "xgb_bist_model_meta.json")
EXPERIMENT_HISTORY_PATH = os.path.join(BASE_DIR, "models", "experiment_history.json")
MODEL_PLOTS_DIR = os.path.join(BASE_DIR, "models", "plots")

# MLOps: MLflow Tracking & Champion/Challenger Terfi Ayarları
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "BIST-Trend-Forecaster")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "bist100-trend-xgb")
PROMOTION_TOLERANCE = 0.003

# BIST 100 (XU100) Hisseleri
TICKERS = [
    "AEFES.IS",
    "AGHOL.IS",
    "AHGAZ.IS",
    "AKBNK.IS",
    "AKCNS.IS",
    "AKFYE.IS",
    "AKSA.IS",
    "AKSEN.IS",
    "ALARK.IS",
    "ALBRK.IS",
    "ALTNY.IS",
    "ANHYT.IS",
    "ANSGR.IS",
    "ARCLK.IS",
    "ASELS.IS",
    "ASTOR.IS",
    "AYGAZ.IS",
    "BERA.IS",
    "BIMAS.IS",
    "BINHO.IS",
    "BRSAN.IS",
    "BRYAT.IS",
    "BTCIM.IS",
    "CANTE.IS",
    "CCOLA.IS",
    "CIMSA.IS",
    "CVKMD.IS",
    "CWENE.IS",
    "DOAS.IS",
    "DOHOL.IS",
    "ECILC.IS",
    "ECZYT.IS",
    "EGEEN.IS",
    "EGGUB.IS",
    "EKGYO.IS",
    "ENERY.IS",
    "ENJSA.IS",
    "ENKAI.IS",
    "ENTRA.IS",
    "EREGL.IS",
    "EUREN.IS",
    "FENER.IS",
    "FROTO.IS",
    "GARAN.IS",
    "GLRMK.IS",
    "GLYHO.IS",
    "GRSEL.IS",
    "GUBRF.IS",
    "GWIND.IS",
    "HALKB.IS",
    "HEKTS.IS",
    "ISCTR.IS",
    "ISDMR.IS",
    "ISMEN.IS",
    "KARSN.IS",
    "KATMR.IS",
    "KCAER.IS",
    "KCHOL.IS",
    "KORDS.IS",
    "KRDMD.IS",
    "LMKDC.IS",
    "MAVI.IS",
    "MGROS.IS",
    "MPARK.IS",
    "OBAMS.IS",
    "ODAS.IS",
    "OTKAR.IS",
    "OYAKC.IS",
    "PAHOL.IS",
    "PETKM.IS",
    "PGSUS.IS",
    "RGYAS.IS",
    "RYSAS.IS",
    "SAHOL.IS",
    "SASA.IS",
    "SISE.IS",
    "SNGYO.IS",
    "SOKM.IS",
    "TABGD.IS",
    "TAVHL.IS",
    "TCELL.IS",
    "TCKRC.IS",
    "THYAO.IS",
    "TKFEN.IS",
    "TOASO.IS",
    "TRALT.IS",
    "TRENJ.IS",
    "TRGYO.IS",
    "TRMET.IS",
    "TSKB.IS",
    "TTKOM.IS",
    "TTRAK.IS",
    "TUKAS.IS",
    "TUPRS.IS",
    "TURSG.IS",
    "ULKER.IS",
    "VAKBN.IS",
    "VESTL.IS",
    "YKBNK.IS",
    "ZOREN.IS",
]

# Yahoo Finance'te sembolü/adı değişen hisseler için eşleme tablosu
# (24 Kasım 2025: KOZAL -> TRALT (Türk Altın), KOZAA -> TRMET (TR Anadolu Metal), IPEKE -> TRENJ)
TICKER_YAHOO_MAP = {
    "KOZAL.IS": "TRALT.IS",
    "KOZAA.IS": "TRMET.IS",
    "IPEKE.IS": "TRENJ.IS",
    "TRALT.IS": "TRALT.IS",
    "TRMET.IS": "TRMET.IS",
    "TRENJ.IS": "TRENJ.IS",
}

# BIST 100 hisseleri sektör eşlemesi
TICKER_SECTORS = {
    "AEFES.IS": "Gıda & İçecek",
    "AGHOL.IS": "Holding",
    "AHGAZ.IS": "Enerji & Elektrik",
    "AKBNK.IS": "Bankacılık",
    "AKCNS.IS": "Çimento & İnşaat Malzemeleri",
    "AKFYE.IS": "Enerji & Elektrik",
    "AKSA.IS": "Kimya & Petrokimya",
    "AKSEN.IS": "Enerji & Elektrik",
    "ALARK.IS": "Holding",
    "ALBRK.IS": "Bankacılık",
    "ALTNY.IS": "Savunma & Teknoloji",
    "ANHYT.IS": "Sigorta & Finans",
    "ANSGR.IS": "Sigorta & Finans",
    "ARCLK.IS": "Dayanıklı Tüketim",
    "ASELS.IS": "Savunma & Teknoloji",
    "ASTOR.IS": "Enerji & Elektrik",
    "AYGAZ.IS": "Enerji & Elektrik",
    "BERA.IS": "Holding",
    "BIMAS.IS": "Perakende",
    "BINHO.IS": "Holding",
    "BRSAN.IS": "Demir-Çelik",
    "BRYAT.IS": "Holding",
    "BTCIM.IS": "Çimento & İnşaat Malzemeleri",
    "CANTE.IS": "Enerji & Elektrik",
    "CCOLA.IS": "Gıda & İçecek",
    "CIMSA.IS": "Çimento & İnşaat Malzemeleri",
    "CVKMD.IS": "Madencilik",
    "CWENE.IS": "Enerji & Elektrik",
    "DOAS.IS": "Otomotiv",
    "DOHOL.IS": "Holding",
    "ECILC.IS": "Sağlık & İlaç",
    "ECZYT.IS": "Sigorta & Finans",
    "EGEEN.IS": "Otomotiv",
    "EGGUB.IS": "Kimya & Petrokimya",
    "EKGYO.IS": "Gayrimenkul",
    "ENERY.IS": "Enerji & Elektrik",
    "ENJSA.IS": "Enerji & Elektrik",
    "ENKAI.IS": "İnşaat & Taahhüt",
    "ENTRA.IS": "Enerji & Elektrik",
    "EREGL.IS": "Demir-Çelik",
    "EUREN.IS": "Çimento & İnşaat Malzemeleri",
    "FENER.IS": "Spor & Eğlence",
    "FROTO.IS": "Otomotiv",
    "GARAN.IS": "Bankacılık",
    "GLRMK.IS": "İnşaat & Taahhüt",
    "GLYHO.IS": "Sigorta & Finans",
    "GRSEL.IS": "Ulaştırma & Havacılık",
    "GUBRF.IS": "Kimya & Petrokimya",
    "GWIND.IS": "Enerji & Elektrik",
    "HALKB.IS": "Bankacılık",
    "HEKTS.IS": "Kimya & Petrokimya",
    "ISCTR.IS": "Bankacılık",
    "ISDMR.IS": "Demir-Çelik",
    "ISMEN.IS": "Sigorta & Finans",
    "KARSN.IS": "Otomotiv",
    "KATMR.IS": "Otomotiv",
    "KCAER.IS": "Demir-Çelik",
    "KCHOL.IS": "Holding",
    "KOZAA.IS": "Madencilik",
    "KOZAL.IS": "Madencilik",
    "KORDS.IS": "Kimya & Petrokimya",
    "KRDMD.IS": "Demir-Çelik",
    "LMKDC.IS": "Çimento & İnşaat Malzemeleri",
    "MAVI.IS": "Tekstil & Giyim",
    "MGROS.IS": "Perakende",
    "MPARK.IS": "Sağlık & İlaç",
    "OBAMS.IS": "Gıda & İçecek",
    "ODAS.IS": "Enerji & Elektrik",
    "OTKAR.IS": "Otomotiv",
    "OYAKC.IS": "Çimento & İnşaat Malzemeleri",
    "PAHOL.IS": "Holding",
    "PETKM.IS": "Kimya & Petrokimya",
    "PGSUS.IS": "Ulaştırma & Havacılık",
    "RGYAS.IS": "Gayrimenkul",
    "RYSAS.IS": "Ulaştırma & Havacılık",
    "SAHOL.IS": "Holding",
    "SASA.IS": "Kimya & Petrokimya",
    "SISE.IS": "Cam & Sanayi",
    "SNGYO.IS": "Gayrimenkul",
    "SOKM.IS": "Perakende",
    "TABGD.IS": "Gıda & İçecek",
    "TAVHL.IS": "Ulaştırma & Havacılık",
    "TCELL.IS": "Telekomünikasyon",
    "TCKRC.IS": "Cam & Sanayi",
    "THYAO.IS": "Ulaştırma & Havacılık",
    "TKFEN.IS": "İnşaat & Taahhüt",
    "TOASO.IS": "Otomotiv",
    "TRALT.IS": "Madencilik",
    "TRENJ.IS": "Enerji & Elektrik",
    "TRGYO.IS": "Gayrimenkul",
    "TRMET.IS": "Madencilik",
    "TSKB.IS": "Bankacılık",
    "TTKOM.IS": "Telekomünikasyon",
    "TTRAK.IS": "Otomotiv",
    "TUKAS.IS": "Gıda & İçecek",
    "TUPRS.IS": "Enerji & Elektrik",
    "TURSG.IS": "Sigorta & Finans",
    "ULKER.IS": "Gıda & İçecek",
    "VAKBN.IS": "Bankacılık",
    "VESTL.IS": "Dayanıklı Tüketim",
    "YKBNK.IS": "Bankacılık",
    "ZOREN.IS": "Enerji & Elektrik",
}


def get_ticker_sector(ticker: str) -> str:
    """Hissenin sektörünü döndürür (.IS eki olsa da olmasa da)."""
    if ticker in TICKER_SECTORS:
        return TICKER_SECTORS[ticker]
    norm = ticker.replace(".IS", "").replace("=X", "") + ".IS"
    return TICKER_SECTORS.get(norm, "Diğer")


# Eğitim için kaç yıllık veri çekilsin?
START_DATE = "2018-01-01"
END_DATE = "today"  # Her çalışmada bugüne (yfinance exclusive olduğu için +1 gün) kadar çekilir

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
