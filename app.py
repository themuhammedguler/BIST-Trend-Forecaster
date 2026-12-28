# app.py
import base64
import os

import streamlit as st

from src.core import config
from src.fundamental import fundamental_rag
from src.quant import signals
from src.services import analytics
from src.ui import (
    get_cached_macro_data,
    get_cached_market_scan,
    get_prediction_data,
    load_model,
    palette,
    render_market_scanner_tab,
    render_safely,
    render_single_ticker_tab,
)

# Geriye dönük uyumluluk için dışa aktarımlar
__all__ = [
    "get_cached_macro_data",
    "get_cached_market_scan",
    "get_prediction_data",
    "load_model",
]

# Sayfa Ayarları & Özel Favicon / Logo
LOGO_PATH = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
FAVICON_PATH = os.path.join(os.path.dirname(__file__), "assets", "favicon.png")
PAGE_ICON = (
    FAVICON_PATH
    if os.path.exists(FAVICON_PATH)
    else (LOGO_PATH if os.path.exists(LOGO_PATH) else "📈")
)

st.set_page_config(
    page_title="BIST Trend Forecaster | Yapay Zeka Yön Tahmini",
    page_icon=PAGE_ICON,
    layout="wide",
)

# Ziyaretçi ve Oturum Takibi (GoatCounter / Dahili Sayaç)
analytics.record_session()
analytics.inject_tracking_script()


# Logo Base64 Çevrimi (HTML olarak render edilip Streamlit fullscreen butonu engellenir)
def get_logo_base64() -> str | None:
    if os.path.exists(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return None


LOGO_B64 = get_logo_base64()

# Sanzo Wada — "A Dictionary of Color Combinations" (Haishoku Sōkan) Özel Stil Sistemi
st.markdown(
    f"""
    <style>
    /* ==================================================================== */
    /* HUGGING FACE SPACES & IFRAME SCROLLBAR STABILIZATION (Titreşimi Önle) */
    /* ==================================================================== */
    html, body {{
        overflow-x: hidden !important;
        scrollbar-gutter: stable !important;
        height: 100% !important;
        background-color: {palette.BG_CANVAS} !important;
        color: {palette.TEXT_PRIMARY} !important;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stApp"],
    .stApp {{
        overflow-x: hidden !important;
        overflow-y: auto !important;
        max-height: 100vh !important;
        height: 100vh !important;
        scrollbar-gutter: stable !important;
        background-color: {palette.BG_CANVAS} !important;
        color: {palette.TEXT_PRIMARY} !important;
    }}

    [data-testid="stSidebar"] {{
        background-color: {palette.BG_SURFACE} !important;
        border-right: 1px solid {palette.BORDER_SUBTLE} !important;
    }}

    .main .block-container {{
        max-width: 100% !important;
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
    }}

    div.js-plotly-plot,
    .plotly.graph-view {{
        contain: paint;
        width: 100% !important;
    }}

    /* Streamlit varsayılan prototip araçlarını (Deploy / Menü / Footer) gizle */
    #MainMenu,
    footer,
    [data-testid="stDeployButton"],
    [data-testid="stToolbarActions"] {{
        display: none !important;
        visibility: hidden !important;
    }}

    /* Streamlit element toolbar ve fullscreen / enlarge butonlarını kesin olarak gizle */
    [data-testid="stElementToolbar"],
    [data-testid="stElementToolbarButton"],
    [data-testid="StyledFullScreenButton"],
    button[title*="fullscreen" i],
    button[aria-label*="fullscreen" i],
    button[title*="enlarge" i],
    button[aria-label*="enlarge" i],
    [data-testid="stImage"] button,
    .stImage button {{
        display: none !important;
        visibility: hidden !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}

    .brand-logo-img {{
        border-radius: 50% !important;
        border: 1px solid {palette.ACCENT_OCHRE} !important;
        box-shadow: 0 0 14px rgba(212, 155, 84, 0.25);
        pointer-events: none !important;
        cursor: default !important;
        user-select: none !important;
        -webkit-user-drag: none !important;
        display: block;
    }}

    /* Sekme (Tab) Çubuğu — Sanzo Wada Okr Altın Vurgusu */
    div[data-testid="stTabs"] button[role="tab"] {{
        color: {palette.TEXT_MUTED} !important;
        font-weight: 500 !important;
    }}
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
        color: {palette.TEXT_PRIMARY} !important;
        font-weight: 700 !important;
    }}
    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {{
        background-color: {palette.ACCENT_OCHRE} !important;
    }}

    /* Expander & Kart Çerçeveleri — Editoryal Çivit Yüzey */
    div[data-testid="stExpander"] {{
        background-color: {palette.BG_SURFACE} !important;
        border: 1px solid {palette.BORDER_SUBTLE} !important;
        border-radius: 10px !important;
    }}

    /* Caption & Satır İçi Kod Etiketleri: Streamlit'in %60 sönük opaklığını kaldır */
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    .stCaption {{
        opacity: 1 !important;
        color: {palette.TEXT_SECONDARY} !important;
        font-size: 0.85rem !important;
        line-height: 1.45 !important;
    }}

    [data-testid="stCaptionContainer"] strong,
    [data-testid="stCaptionContainer"] b {{
        color: {palette.TEXT_PRIMARY} !important;
    }}

    [data-testid="stCaptionContainer"] code,
    [data-testid="stMarkdownContainer"] code {{
        opacity: 1 !important;
        color: {palette.ACCENT_OCHRE_LIGHT} !important;
        background-color: rgba(31, 43, 55, 0.94) !important;
        border: 1px solid {palette.BORDER_SUBTLE} !important;
        padding: 1px 6px !important;
        border-radius: 5px !important;
        font-weight: 700 !important;
    }}

    /* Sinyal & Strateji Ayarları Slider Renk Özelleştirmesi (Celadon Jade) */
    div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"],
    div[data-baseweb="slider"] [data-testid="stSliderThumbValue"],
    div[data-baseweb="slider"] div[role="slider"] div {{
        color: {palette.BULL_LIGHT} !important;
        font-weight: 700 !important;
    }}

    div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
        background-color: {palette.BULL_MAIN} !important;
        border-color: {palette.BULL_LIGHT} !important;
        box-shadow: 0 0 10px rgba(95, 168, 129, 0.42) !important;
    }}

    div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]:focus,
    div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]:hover {{
        background-color: {palette.BULL_LIGHT} !important;
        box-shadow: 0 0 14px rgba(136, 199, 165, 0.58) !important;
    }}

    div[data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child {{
        background-color: {palette.BULL_MAIN} !important;
    }}

    div[data-baseweb="tooltip"] {{
        background-color: {palette.BG_SURFACE} !important;
        color: {palette.ACCENT_OCHRE_LIGHT} !important;
        border: 1px solid {palette.ACCENT_OCHRE} !important;
    }}

    /* ==================================================================== */
    /* ANALİZ MENÜSÜ: Tıklanabilir Editoryal Kart Navigasyonu (Radyo Yok!)  */
    /* ==================================================================== */
    div[data-testid="stSidebar"] div[class*="st-key-nav_card_"] {{
        margin-bottom: 4px !important;
    }}

    div[data-testid="stSidebar"] div[class*="st-key-nav_card_"] button {{
        background: linear-gradient(
            180deg,
            rgba(31, 43, 55, 0.88) 0%,
            rgba(22, 31, 40, 0.96) 100%
        ) !important;
        border: 1px solid {palette.BORDER_SUBTLE} !important;
        border-left: 3px solid transparent !important;
        border-radius: 10px !important;
        padding: 10px 13px !important;
        min-height: 44px !important;
        width: 100% !important;
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        text-align: left !important;
        color: {palette.TEXT_PRIMARY} !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.22) !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }}

    div[data-testid="stSidebar"] div[class*="st-key-nav_card_"] button:hover {{
        background: linear-gradient(
            135deg,
            rgba(212, 155, 84, 0.14) 0%,
            rgba(31, 43, 55, 0.98) 100%
        ) !important;
        border-color: {palette.ACCENT_OCHRE} !important;
        border-left: 3px solid {palette.ACCENT_OCHRE_LIGHT} !important;
        transform: translateX(3px) !important;
        box-shadow: 0 4px 12px rgba(212, 155, 84, 0.18) !important;
    }}

    div[data-testid="stSidebar"] div[class*="st-key-nav_card_"] button[kind="primary"] {{
        background: linear-gradient(
            135deg,
            rgba(212, 155, 84, 0.24) 0%,
            rgba(31, 43, 55, 0.98) 100%
        ) !important;
        border: 1px solid {palette.ACCENT_OCHRE} !important;
        border-left: 4px solid {palette.ACCENT_OCHRE} !important;
        color: {palette.TEXT_PRIMARY} !important;
        box-shadow: 0 4px 14px rgba(212, 155, 84, 0.24) !important;
    }}

    div[data-testid="stSidebar"] div[class*="st-key-nav_card_"] button p {{
        font-size: 0.87rem !important;
        line-height: 1.3 !important;
        margin: 0 !important;
        text-align: left !important;
        color: {palette.TEXT_PRIMARY} !important;
    }}

    /* Sol Menü Altı: Özel HTML Kompakt & Canlı Peacock Teal Chatbot Butonu */
    a.sidebar-chatbot-cta,
    a.sidebar-chatbot-cta:link,
    a.sidebar-chatbot-cta:visited {{
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 6px !important;
        width: 100% !important;
        padding: 8px 12px !important;
        border-radius: 8px !important;
        background: linear-gradient(
            135deg,
            #1F5B63 0%,
            #2D7D85 100%
        ) !important;
        border: 1px solid {palette.ACCENT_PEACOCK_LIGHT} !important;
        color: #F7F3EC !important;
        font-size: 0.81rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.25px !important;
        text-decoration: none !important;
        box-shadow: 0 3px 12px rgba(91, 154, 160, 0.30) !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-sizing: border-box !important;
    }}

    a.sidebar-chatbot-cta:hover,
    a.sidebar-chatbot-cta:active {{
        background: linear-gradient(
            135deg,
            #2B7680 0%,
            #4298A0 100%
        ) !important;
        border-color: #B4E2E6 !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 18px rgba(91, 154, 160, 0.48) !important;
        transform: translateY(-1px) !important;
        text-decoration: none !important;
    }}

    a.sidebar-chatbot-cta .cta-arrow {{
        color: {palette.ACCENT_OCHRE_LIGHT} !important;
        font-weight: 800 !important;
        font-size: 0.88rem !important;
        line-height: 1 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Yan Menü: Kurumsal Marka Başlığı ve Hisse Seçimi
if LOGO_B64:
    c_logo, c_brand = st.sidebar.columns([1, 3], vertical_alignment="center")
    with c_logo:
        st.markdown(
            f'<img src="data:image/png;base64,{LOGO_B64}" width="54" height="54" '
            f'class="brand-logo-img" alt="BIST Forecaster Logo" />',
            unsafe_allow_html=True,
        )
    with c_brand:
        st.markdown(
            f"<div style='line-height: 1.25; padding-top: 2px;'>"
            f"<strong style='color: {palette.TEXT_PRIMARY}; font-size: 1.05rem;'>"
            f"BIST Forecaster</strong><br/>"
            f"<span style='color: {palette.TEXT_MUTED}; font-size: 0.74rem;'>"
            f"AI Karar Destek Platformu</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    st.sidebar.markdown(
        f"<hr style='margin: 10px 0 16px 0; border: none; "
        f"border-top: 1px solid {palette.BORDER_SUBTLE};'/>",
        unsafe_allow_html=True,
    )
st.sidebar.header("Hisse Seçimi")
ticker_list = [t.replace(".IS", "") for t in config.TICKERS]

# Fırsat Radarı'ndan tek tıkla hisse geçişi desteği
pending_jump = st.session_state.pop("_jump_to_ticker", None)
if pending_jump:
    clean_jump = str(pending_jump).upper().split()[0].replace(".IS", "")
    if clean_jump in ticker_list:
        st.session_state["sidebar_ticker_select"] = clean_jump
        st.session_state["sidebar_analysis_view"] = "Teknik Tahmin & Grafikler"

query_params = st.query_params
raw_param = query_params.get("ticker") or query_params.get("symbol")
default_idx = 0
if raw_param:
    clean_param = str(raw_param).upper().strip().replace(".IS", "")
    if clean_param in ticker_list:
        default_idx = ticker_list.index(clean_param)

selected_ticker = st.sidebar.selectbox(
    "Hisse Senedi Seçiniz",
    ticker_list,
    index=default_idx,
    key="sidebar_ticker_select",
    label_visibility="collapsed",
    format_func=lambda x: (
        f"{x} (TRALT)" if x == "KOZAL" else (f"{x} (TRMET)" if x == "KOZAA" else x)
    ),
)
# Tarayıcı URL'sini seçili hisseyle senkronize et (paylaşılabilir derin bağlantı)
st.query_params["ticker"] = selected_ticker
selected_ticker_full = selected_ticker + ".IS"

# Yan Menü: 3 Editoryal Grupta Tıklanabilir Kart Navigasyonu
st.sidebar.header("Analiz Menüsü")
NAV_GROUPS = [
    (
        "PİYASA & SİNYAL",
        [
            ("nav_card_technical", "Teknik Tahmin & Grafikler"),
            ("nav_card_scanner", "BIST 100 Fırsat Radarı"),
            ("nav_card_risk_desk", "Risk Masası & Teknik Detaylar"),
        ],
    ),
    (
        "TEMEL & KANTİTATİF",
        [
            ("nav_card_quant", "Kantitatif Karne & Rakip Analizi"),
            ("nav_card_kap", "KAP Haberleri & Duygu Analizi"),
        ],
    ),
    (
        "SİMÜLASYON & MLOPS",
        [
            ("nav_card_backtest_lab", "Simülasyon & Strateji Merkezi"),
            ("nav_card_drift", "Model Doğrulama & MLOps"),
        ],
    ),
]
NAV_ITEMS = [item for _, items in NAV_GROUPS for item in items]
VIEW_OPTIONS = [item[1] for item in NAV_ITEMS]
if st.session_state.get("sidebar_analysis_view") not in VIEW_OPTIONS:
    st.session_state["sidebar_analysis_view"] = VIEW_OPTIONS[0]


def _select_analysis_view(view_name: str) -> None:
    st.session_state["sidebar_analysis_view"] = view_name


for group_label, group_items in NAV_GROUPS:
    st.sidebar.markdown(
        f"<div style='font-size: 0.68rem; font-weight: 700; letter-spacing: 0.9px; "
        f"color: {palette.TEXT_MUTED}; margin: 10px 0 4px 2px;'>{group_label}</div>",
        unsafe_allow_html=True,
    )
    for nav_key, nav_title in group_items:
        is_active = st.session_state["sidebar_analysis_view"] == nav_title
        st.sidebar.button(
            f"**{nav_title}**",
            key=nav_key,
            width="stretch",
            type="primary" if is_active else "secondary",
            on_click=_select_analysis_view,
            args=(nav_title,),
        )

st.sidebar.markdown(
    f"<hr style='margin: 14px 0 10px 0; border: none; "
    f"border-top: 1px solid {palette.BORDER_SUBTLE};'/>",
    unsafe_allow_html=True,
)
chatbot_url = fundamental_rag.build_chatbot_deeplink(selected_ticker)
st.sidebar.markdown(
    f'<a href="{chatbot_url}" target="_blank" rel="noopener noreferrer" '
    f'class="sidebar-chatbot-cta" '
    f'title="Seçili hissenin KAP raporları ve bilançosu için Financial Analyst ChatBot">'
    f'Finans Chatbot\'umuza Git <span class="cta-arrow">↗</span></a>',
    unsafe_allow_html=True,
)

selected_view = st.session_state["sidebar_analysis_view"]
# Güven eşiği Teknik Tahmin'de değiştirildiğinde tüm alt sayfalara da taşınır
active_confidence = float(st.session_state.get("min_confidence_slider", config.PROB_THRESHOLD_HIGH))
prob_low, prob_high = signals.symmetric_band(active_confidence)
cost = 0.0


def _render_single_ticker_tab_safe():
    try:
        render_single_ticker_tab(
            selected_ticker,
            selected_ticker_full,
            prob_low,
            prob_high,
            cost,
            active_view=selected_view,
        )
    except TypeError as te:
        if "active_view" in str(te):
            # Sıcak yeniden yükleme (hot reload) esnasında modül önbelleği uyumluluğu
            render_single_ticker_tab(
                selected_ticker,
                selected_ticker_full,
                prob_low,
                prob_high,
                cost,
            )
        else:
            raise te


is_main_technical_view = selected_view == VIEW_OPTIONS[0]
is_scanner_view = selected_view == "BIST 100 Fırsat Radarı"

# Ana Sayfa Başlığı yalnızca ana teknik görünümde gösterilir
if is_main_technical_view:
    if LOGO_B64:
        c_icon, c_title = st.columns([1, 16], vertical_alignment="center")
        with c_icon:
            st.markdown(
                f'<img src="data:image/png;base64,{LOGO_B64}" width="52" height="52" '
                f'class="brand-logo-img" alt="BIST Forecaster Logo" />',
                unsafe_allow_html=True,
            )
        with c_title:
            st.title("Borsa İstanbul Yapay Zeka Yön Tahmini", anchor=False)
    else:
        st.title("Borsa İstanbul Yapay Zeka Yön Tahmini", anchor=False)

# Ana Akış
if not os.path.exists(config.MODEL_PATH):
    st.error("Model dosyası bulunamadı! Lütfen önce `python -m src.modeling.train` çalıştırın.")
elif is_scanner_view:
    render_safely(render_market_scanner_tab)
else:
    render_safely(_render_single_ticker_tab_safe)

st.markdown(
    f"<div style='margin-top: 28px; padding-top: 10px; "
    f"border-top: 1px solid {palette.BORDER_SUBTLE}; "
    f"font-size: 0.74rem; color: {palette.TEXT_MUTED}; text-align: center;'>"
    "Burada yer alan yapay zeka tahminleri, teknik göstergeler ve finansal modeller "
    "yalnızca bilgilendirme amaçlıdır; SPK kapsamında yatırım danışmanlığı veya "
    "alım-satım tavsiyesi niteliği taşımaz."
    "</div>",
    unsafe_allow_html=True,
)
