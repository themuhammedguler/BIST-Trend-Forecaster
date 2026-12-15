# src/ui/palette.py
"""Sanzo Wada — 'A Dictionary of Color Combinations' (Haishoku Sōkan, 1933) Renk Sistemi.

Tüm arayüz (Streamlit tema, kartlar, Plotly grafikleri, SHAP/MLOps görselleri) için
tek doğruluk kaynağı (Single Source of Truth) renk paleti.
İlham alınan klasik Japon pigment kombinasyonları: #166, #247 ve #326
(Deep Indigo / Slate Indigo / Warm Ivory / Yellow Ochre / Peacock Teal / Celadon Jade / Cinnabar).
"""

# Temel Yüzeyler (Deep Indigo & Slate Indigo)
BG_CANVAS = "#0E141B"  # Derin Çivit / Sumi mürekkebi ana zemin
BG_SURFACE = "#161F28"  # Kart, yan menü ve panel yüzeyi (Kachiiro)
BG_ELEVATED = "#1F2B37"  # Üzerine gelinen (hover) ve yükseltilmiş yüzey (Ainezumi)
BORDER_SUBTLE = "#2C3B49"  # İnce editoryal kart ve ayırıcı çizgisi

# Tipografi (Warm Washi Ivory & Rikyū-nezumi)
TEXT_PRIMARY = "#F2EDE4"  # Sıcak fildişi / Washi kâğıdı ana metin
TEXT_SECONDARY = "#D6CFC2"  # İkincil okuma metni
TEXT_MUTED = "#9CA39B"  # Açıklamalar, alt başlıklar ve eksen etiketleri

# Vurgu Pigmentleri (Sanzo Wada #166 / #247 / #326)
ACCENT_OCHRE = "#D49B54"  # Yellow Ochre / Warm Gold — Birincil marka & aktif kart vurgusu
ACCENT_OCHRE_LIGHT = "#E6BA7E"  # Açık Okr vurgusu
ACCENT_PEACOCK = "#5B9AA0"  # Peacock Blue / Asagi-iro — Analitik / strateji / bilgi vurgusu
ACCENT_PEACOCK_LIGHT = "#82BCC2"  # Açık Asagi-iro

# Semantik Finans Pigmentleri (Göz yormayan mineral tonlar)
BULL_MAIN = "#5FA881"  # Celadon / Mineral Jade — Yükseliş / kâr / sağlıklı
BULL_DEEP = "#3F7D5E"  # Koyu Jade sınır rengi
BULL_LIGHT = "#88C7A5"  # Açık Jade metin/rozet vurgusu

BEAR_MAIN = "#D16052"  # Cinnabar / Shu-iro — Düşüş / zarar / kritik uyarı
BEAR_DEEP = "#A84237"  # Koyu Cinnabar sınır rengi
BEAR_LIGHT = "#E38B80"  # Açık Cinnabar metin/rozet vurgusu

WARN_MAIN = "#D9A043"  # Karashi-iro / Mustard Amber — Nötr bant / dikkat
WARN_DEEP = "#B27E2A"  # Koyu Amber sınır rengi
WARN_LIGHT = "#E9BE73"  # Açık Amber metin/rozet vurgusu

NEUTRAL_LINE = "#86929C"  # Al-Tut / kıyaslama (benchmark) gri-çivit çizgisi

# Yarı Saydam Rozet & Vurgu Zeminleri
BG_BULL_TINT = "rgba(95, 168, 129, 0.16)"
BG_BEAR_TINT = "rgba(209, 96, 82, 0.16)"
BG_WARN_TINT = "rgba(217, 160, 67, 0.16)"
BG_PEACOCK_TINT = "rgba(91, 154, 160, 0.16)"
BG_OCHRE_TINT = "rgba(212, 155, 84, 0.18)"
BG_NEUTRAL_TINT = "rgba(44, 59, 73, 0.35)"

# Plotly Grafikleri İçin Birleşik Sanzo Wada Düzen Şablonu
PLOTLY_LAYOUT_DEFAULTS = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": BG_SURFACE,
    "font": {"color": TEXT_PRIMARY},
}
