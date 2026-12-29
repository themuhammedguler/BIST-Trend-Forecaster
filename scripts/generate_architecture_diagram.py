"""Koyu Sanzo Wada temalı, yüksek çözünürlüklü Türkçe PNG sistem mimarisi diyagramı üreticisi."""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = BASE_DIR / "assets" / "system_architecture.png"

WIDTH, HEIGHT = 2400, 1350

BG_CANVAS = "#0E1521"
BG_SURFACE = "#162030"
BG_ELEVATED = "#1F2D42"
BORDER_SUBTLE = "#2B3C52"
TEXT_PRIMARY = "#F2EFE9"
TEXT_SECONDARY = "#D6CFC2"
TEXT_MUTED = "#98A6B5"
ACCENT_OCHRE = "#E5A95E"
ACCENT_PEACOCK = "#64B5BC"
BULL_JADE = "#62BC8E"
BEAR_CORAL = "#EA7E6E"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    title: str,
    lines: list[str],
    accent: str,
    tag: str,
    f_tag: ImageFont.FreeTypeFont,
    f_title: ImageFont.FreeTypeFont,
    f_body: ImageFont.FreeTypeFont,
) -> None:
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=20, fill=BG_SURFACE, outline=BORDER_SUBTLE, width=3)
    draw.rounded_rectangle((x1, y1, x2, y1 + 10), radius=6, fill=accent)

    draw.text((x1 + 26, y1 + 26), tag.upper(), fill=accent, font=f_tag)
    draw.text((x1 + 26, y1 + 58), title, fill=TEXT_PRIMARY, font=f_title)

    cur_y = y1 + 114
    for line in lines:
        draw.text((x1 + 26, cur_y), f"•  {line}", fill=TEXT_SECONDARY, font=f_body)
        cur_y += 38


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    color: str,
) -> None:
    draw.line([start, end], fill=color, width=5)
    ex, ey = end
    sx, sy = start
    if abs(ex - sx) >= abs(ey - sy):
        direction = 1 if ex > sx else -1
        pts = [(ex, ey), (ex - 18 * direction, ey - 11), (ex - 18 * direction, ey + 11)]
    else:
        direction = 1 if ey > sy else -1
        pts = [(ex, ey), (ex - 11, ey - 18 * direction), (ex + 11, ey - 18 * direction)]
    draw.polygon(pts, fill=color)


def _draw_pill_label(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    text: str,
    color: str,
    font: ImageFont.FreeTypeFont,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 14, 6
    x1 = cx - tw // 2 - pad_x
    y1 = cy - th // 2 - pad_y
    x2 = cx + tw // 2 + pad_x
    y2 = cy + th // 2 + pad_y
    draw.rounded_rectangle((x1, y1, x2, y2), radius=12, fill=BG_ELEVATED, outline=color, width=2)
    draw.text((cx - tw // 2, cy - th // 2 - 2), text, fill=TEXT_PRIMARY, font=font)


def generate_diagram() -> None:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # İnce arka plan ızgarası
    for gx in range(0, WIDTH, 80):
        draw.line([(gx, 0), (gx, HEIGHT)], fill="#131D2D", width=1)
    for gy in range(0, HEIGHT, 80):
        draw.line([(0, gy), (WIDTH, gy)], fill="#131D2D", width=1)

    f_h1 = _load_font(46, bold=True)
    f_sub = _load_font(24, bold=False)
    f_tag = _load_font(18, bold=True)
    f_title = _load_font(28, bold=True)
    f_body = _load_font(21, bold=False)
    f_pill = _load_font(17, bold=True)
    f_foot = _load_font(20, bold=False)

    # Başlık şeridi
    draw.text((80, 48), "BIST Trend Forecaster — Sistem Mimarisi", fill=TEXT_PRIMARY, font=f_h1)
    draw.text(
        (80, 110),
        "BIST 100 Veri Hattı · Kalibre 3-Model Topluluk · "
        "FastAPI + React 19 SPA · Kapalı Döngü MLOps",
        fill=TEXT_MUTED,
        font=f_sub,
    )
    draw.line([(80, 158), (WIDTH - 80, 158)], fill=BORDER_SUBTLE, width=2)

    # Üst Akış (1 -> 2 -> 3 -> 4)
    y_top, y_bot = 198, 548
    _draw_box(
        draw,
        (80, y_top, 590, y_bot),
        "Veri Toplama Katmanı",
        [
            "BIST 100 yıllık CSV (2018-2026)",
            "yfinance tarihsel OHLCV akışı",
            "TradingView canlı kotasyonlar",
            "Makro: XU100 & USD/TRY",
            "KAP bildirimleri & temel veri",
        ],
        ACCENT_PEACOCK,
        "1. VERİ KAYNAKLARI",
        f_tag,
        f_title,
        f_body,
    )
    _draw_box(
        draw,
        (660, y_top, 1170, y_bot),
        "Doğrulama & Öznitelik",
        [
            "Pandera OHLCV şema kapısı",
            "24 ölçek-duyarsız gösterge",
            "Bölünme / temettü uçurum kontrolü",
            "Sıfır eğitim-servis sapması",
            "Tam boy SMA 50 & SMA 200",
        ],
        BULL_JADE,
        "2. VERİ KALİTESİ",
        f_tag,
        f_title,
        f_body,
    )
    _draw_box(
        draw,
        (1240, y_top, 1750, y_bot),
        "Kalibre 3-Model Topluluk",
        [
            "XGBoost · LightGBM · CatBoost",
            "OOF ağırlık + Temperature (T=1.35)",
            "Çoklu vade: 1G · 5G · 20G",
            "Üstel zaman ağırlığı (730G)",
            "Champion vs. Challenger kapısı",
        ],
        ACCENT_OCHRE,
        "3. TAHMİN MOTORU",
        f_tag,
        f_title,
        f_body,
    )
    _draw_box(
        draw,
        (1820, y_top, 2320, y_bot),
        "Karar, Risk & Portföy",
        [
            "TreeSHAP açıklanabilirlik",
            "Piyasa Şoku Kalkanı (Risk Guard)",
            "Markowitz MPT & Kelly dağılımı",
            "PPF Alpha & Makro Şok Tornado",
            "DuPont · Altman Z · DCF · KAP LLM",
        ],
        BEAR_CORAL,
        "4. KANTİTATİF MOTOR",
        f_tag,
        f_title,
        f_body,
    )

    _draw_arrow(draw, (592, 373), (656, 373), ACCENT_PEACOCK)
    _draw_arrow(draw, (1172, 373), (1236, 373), BULL_JADE)
    _draw_arrow(draw, (1752, 373), (1816, 373), ACCENT_OCHRE)

    # Alt Katman: Soldan Sağa Mantıksal Sıra (5 -> 6) + 7 (Kapalı Döngü MLOps)
    y2_top, y2_bot = 688, 1138
    _draw_box(
        draw,
        (80, y2_top, 790, y2_bot),
        "FastAPI BFF & Streamlit Yedek",
        [
            "REST BFF: /api/v1/* · /predict · /drift",
            "Tarama, simülasyon & temel analiz uçları",
            "Gözlemlenebilirlik: /health · /metrics",
            "Gizlilik dostu günlük tuzlu hash analitiği",
            "Streamlit yedek arayüzü (Hugging Face Spaces)",
            "CORS, şema doğrulama & tek konteyner sunum",
        ],
        ACCENT_PEACOCK,
        "5. SERVİS & YAYIN KATMANI",
        f_tag,
        f_title,
        f_body,
    )
    _draw_box(
        draw,
        (860, y2_top, 1570, y2_bot),
        "React 19 + TypeScript SPA Terminali",
        [
            "Anlık sekme geçişli 7 kurumsal çalışma alanı",
            "TradingView mum + hacim grafiği & Recharts",
            "7 canlı Sanzo Wada teması (WCAG AA)",
            "1/N etkileşimli İpucu rehberi & 3-durumlu tablo",
            "Mobil alt bar, çekmece menü & PWA desteği",
            "Gizli #analytics yönetici ziyaretçi özeti",
        ],
        ACCENT_OCHRE,
        "6. MODERN WEB ARAYÜZÜ",
        f_tag,
        f_title,
        f_body,
    )
    _draw_box(
        draw,
        (1640, y2_top, 2320, y2_bot),
        "Kapalı Döngü MLOps & ControlCenter",
        [
            "18:23 TRT günlük tarama & e-posta bülteni",
            "Haftalık otomatik yeniden eğitim (retrain.yml)",
            "8 alt sistem canlı sağlık teşhisi (system_health)",
            "PSI veri sapması & 14G Kavram Kayması",
            "XAI post-mortem kök neden analizi",
            "HMAC-SHA256 ControlCenter webhook köprüsü",
        ],
        BULL_JADE,
        "7. OTONOM OPERASYONLAR",
        f_tag,
        f_title,
        f_body,
    )

    # 3 & 4 -> 5 veri/tahmin/risk otobüsü (ortogonal)
    bus_y = 598
    draw.line([(1495, y_bot + 2), (1495, bus_y)], fill=ACCENT_OCHRE, width=5)
    draw.line([(2070, y_bot + 2), (2070, bus_y)], fill=BEAR_CORAL, width=5)
    draw.line([(2070, bus_y), (1495, bus_y)], fill=BEAR_CORAL, width=5)
    draw.line([(1495, bus_y), (435, bus_y)], fill=ACCENT_OCHRE, width=5)
    _draw_arrow(draw, (435, bus_y), (435, y2_top - 4), ACCENT_OCHRE)
    _draw_pill_label(draw, 960, bus_y, "Tahmin, Risk & Analiz Çıktıları", ACCENT_OCHRE, f_pill)

    # 5 -> 6 yatay servis -> web arayüzü oku
    _draw_arrow(draw, (792, 913), (856, 913), ACCENT_PEACOCK)

    # 7 -> 3 kapalı döngü geri besleme oku (halo boşluklu)
    fb_x = 1695
    draw.line([(fb_x, bus_y - 10), (fb_x, bus_y + 10)], fill=BG_CANVAS, width=14)
    _draw_arrow(draw, (fb_x, y2_top - 2), (fb_x, y_bot + 4), BULL_JADE)
    _draw_pill_label(draw, 1845, 652, "Kapalı Döngü: Retrain", BULL_JADE, f_pill)

    # 7 -> 5 alt telemetri otobüsü (system_health & drift -> FastAPI)
    tel_y = 1184
    draw.line([(1980, y2_bot + 2), (1980, tel_y)], fill=BULL_JADE, width=4)
    draw.line([(1980, tel_y), (435, tel_y)], fill=BULL_JADE, width=4)
    _draw_arrow(draw, (435, tel_y), (435, y2_bot + 4), BULL_JADE)
    _draw_pill_label(
        draw,
        1215,
        tel_y,
        "system_health.json · PSI & Kavram Kayması Telemetrisi",
        BULL_JADE,
        f_pill,
    )

    # Alt bilgi
    draw.line([(80, 1236), (WIDTH - 80, 1236)], fill=BORDER_SUBTLE, width=2)
    draw.text(
        (80, 1262),
        "BIST Trend Forecaster · Borsa İstanbul BIST 100 · "
        "Açık Kaynak Kantitatif Analiz & MLOps Platformu",
        fill=TEXT_MUTED,
        font=f_foot,
    )
    draw.text(
        (WIDTH - 560, 1262),
        "github.com/themuhammedguler/BIST-Trend-Forecaster",
        fill=ACCENT_PEACOCK,
        font=f_foot,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    quantized = img.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    quantized.save(OUT_PATH, format="PNG", optimize=True)
    print(f"Mimari diyagram üretildi: {OUT_PATH} ({os.path.getsize(OUT_PATH):,} bayt)")


if __name__ == "__main__":
    generate_diagram()
