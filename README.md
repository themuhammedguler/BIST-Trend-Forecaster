<div align="center">

<img src="assets/logo.png" alt="BIST Trend Forecaster Logo" width="120" />

# BIST Trend Forecaster (v4.0)
### Borsa İstanbul (BIST 30) Yapay Zeka Tabanlı Yön Tahmin, Quant & MLOps Karar Destek Platformu

[![CI Pipeline](https://img.shields.io/github/actions/workflow/status/themuhammedguler/BIST-Trend-Forecaster/ci.yml?branch=main&label=CI%20Pipeline&logo=github&style=for-the-badge)](https://github.com/themuhammedguler/BIST-Trend-Forecaster/actions)
[![Unit Tests](https://img.shields.io/badge/Tests-455%2B%20Passed-5FA881?style=for-the-badge&logo=pytest&logoColor=white)](https://github.com/themuhammedguler/BIST-Trend-Forecaster)
[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.13-5B9AA0?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-161F28?style=for-the-badge&logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)
[![License](https://img.shields.io/badge/License-MIT-D49B54?style=for-the-badge)](LICENSE)

<br/>

[Canlı Streamlit Uygulaması](https://bist-trend-forecaster.streamlit.app/) • [Hugging Face Space](https://huggingface.co/spaces/themuhammedguler/BIST-Trend-Forecaster) • [Deney ve Kıyaslama Raporu](docs/experiments/model_benchmark_report.md)

</div>

---

## Proje Genel Bakışı

**BIST Trend Forecaster**, Borsa İstanbul (BIST 30) endeksindeki hisse senetlerinin **1 Günlük, 1 Haftalık (5G) ve 1 Aylık (20G)** yön eğilimlerini ve risk metriklerini tahmin eden uçtan uca bir makine öğrenimi (MLOps) karar destek platformudur.

Platform; **3-Model Topluluk Motoru (XGBoost + LightGBM + CatBoost)**, **24 enflasyon-bağımsız öznitelik**, **TreeSHAP açıklanabilirlik**, **Modern Portföy Teorisi (Markowitz MPT)**, **Kelly pozisyon boyutlandırma**, **Piyasa Şoku Koruma Kalkanı**, **bağımsız FastAPI çıkarım servisi** ve **ControlCenter 8 bileşenli sağlık/gözlemlenebilirlik köprüsü** ile donatılmıştır.

### Canlı Demo ve Erişim

| Platform | Durum | Canlı Bağlantı |
| :--- | :---: | :--- |
| **Streamlit Cloud** | Yayında | [![Streamlit App](https://static.streamlit.app/badges/streamlit_badge_black_white.svg)](https://bist-trend-forecaster.streamlit.app/) |
| **Hugging Face Spaces** | Yayında | [![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-5B9AA0)](https://huggingface.co/spaces/themuhammedguler/BIST-Trend-Forecaster) |

---

## Mimari Akış

```mermaid
flowchart LR
    A["Veri Toplama\n(yfinance BIST 30 + Makro + Canlı Kotasyon)"] --> B["Feature Engineering v4.0\n(24 Enflasyon-Bağımsız Öznitelik + Pandera)"]
    B --> C["3-Model Ensemble & Çoklu Vade\n(XGBoost · LightGBM · CatBoost · 1G/5G/20G)"]
    C --> D["Karar & Risk Motoru\n(TreeSHAP · Risk Guard · Kelly · Markowitz MPT)"]
    D --> E["Streamlit Sanzo Wada UI\n(3 Gruplu 11 Modüler Analiz Kartı)"]
    C --> F["FastAPI + Prometheus + ControlCenter\n(/health · /predict · /drift · /metrics)"]
    C --> G["Otonom GitHub Actions\n(18:30 TRT Günlük Tarama + Haftalık Retrain)"]
```

---

## Öne Çıkan Yetenekler

- **Çoklu Vade Trend Matrisi (1G / 5G / 20G) & Konfluans Skoru:** Kısa, orta ve uzun vadeli bağımsız modeller, %95 istatistiksel fiyat koridoru ve vade uyum teşhisi.
- **3-Model Topluluk Motoru (v4.0-ensemble):** XGBoost, LightGBM ve CatBoost yumuşak oylaması + üstel zaman ağırlıklı eğitim (`half_life_days=730`) + Champion vs. Challenger terfi kapısı (`Test Accuracy ~%54.5–%54.8`, `ROC-AUC ~0.541+`).
- **BIST 30 Piyasa Fırsat Radarı:** 30 hisseyi 3-model ensemble ile tarar; canlı piyasa nabzı, sektör & sinyal yönü filtresi, sektörel ısı haritası (Treemap), Markowitz MPT + Kelly portföy dağılımı, kalıcı URL izleme sepeti ve tek tıkla detay analize geçiş sunar.
- **Risk Masası, Strateji Laboratuvarı & Paper Trading:** Gruplanmış ADX / Pivot / R:R / Fibonacci / ATR kartları, Piyasa Şoku Koruma Kalkanı (`risk_guard.py`), In-Sample / Out-of-Sample ayırıcılı Backtest, Threshold Sweep, Olasılık Kalibrasyonu (Brier / ECE) ve BIST 30 Walk-Forward portföy simülasyonu.
- **Temel Analiz, KAP LLM & Kantitatif Karne:** Gemini hız-sınırlayıcı korumalı (`rate_limiter.py`) KAP duygu analizi, DuPont ROE, Altman Z-Skoru, DCF değerleme, Makro Şok Tornado simülatörü ve rakip (Peer) kıyaslama matrisi.
- **Kapalı Döngü MLOps & ControlCenter Köprüsü:** 8 alt sistemli canlı sağlık teşhisi (`src/health_diagnostics.py` → `data/system_health.json`), PSI veri sapması, 14 günlük gerçekleşen Kavram Kayması (`--check-concept-drift` → otomatik Optuna `--tune`), XAI post-mortem kök neden analizi (`src/diagnosis.py`) ve HMAC-SHA256 ControlCenter push webhook'u.
- **Sanzo Wada Tasarım Sistemi:** *A Dictionary of Color Combinations* (1933) pigment kombinasyonlarından (`#0E141B` / `#161F28` / `#F2EDE4` / `#D49B54` / `#5B9AA0` / `#5FA881` / `#D16052`) türetilmiş tekil palet (`src/ui/palette.py`).

---

## Feature Engineering v4.0 (24 Öznitelik)

| Kategori | Göstergeler | Açıklama |
| :--- | :--- | :--- |
| **Momentum & Salınım** | `rsi`, `stoch_k`, `williams_r`, `roc_5` | Aşırı alım/satım, momentum ivmesi ve döngüsel salınımlar |
| **Hacim & Para Akışı** | `mfi`, `vol_ratio`, `vol_change` | Para Akışı Endeksi (MFI) ve 20 günlük hacim oranı |
| **Trend & Ortalamalar** | `macd`, `macd_ratio`, `sma_10_ratio`, `sma_50_ratio`, `dist_high_20` | Normalize MACD, 10/50G HO sapmaları ve 20G zirveye uzaklık |
| **Volatilite & Risk** | `atr_ratio`, `bb_width`, `volatility`, `ret_vol_10` | Enflasyondan bağımsız getiri volatilitesi, ATR ve Bollinger genişliği |
| **Gecikmeli Getiriler** | `lag_1_ret`, `lag_2_ret` | Dünkü ve önceki günün yüzdesel getirileri |
| **Makro & Rejim** | `xu100_ret`, `xu100_trend_20`, `rel_strength_bist`, `usdtry_change` | BIST 100 getirisi, 20G endeks trend rejimi, rölatif güç ve USD/TRY |
| **Takvim Döngüleri** | `day_of_week`, `month` | Haftanın günü ve ay mevsimselliği |

---

## Kurulum ve Çalıştırma

### 1. Yerel Ortam (Streamlit + Opsiyonel FastAPI)

```bash
git clone https://github.com/themuhammedguler/BIST-Trend-Forecaster.git
cd BIST-Trend-Forecaster

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Ortam değişkenleri şablonunu kopyalayın
cp .env.example .env

# Streamlit arayüzü
pip install -r requirements.txt
streamlit run app.py

# Opsiyonel: Bağımsız FastAPI Çıkarım Servisi (varsayılan port 8002)
pip install -r requirements-api.txt
uvicorn api.main:app --host 0.0.0.0 --port 8002
```

### 2. Docker Compose (Streamlit + FastAPI)

```bash
docker compose up -d --build
```
- Streamlit Arayüzü: `http://localhost:8501`
- FastAPI & Swagger: `http://localhost:8002/docs`
- Sağlık & Gözlemlenebilirlik: `GET /health`, `GET /api/v1/observability/summary`, `GET /metrics`

---

## Testler ve Kod Kalitesi

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
ruff format . --check
```

---

## Proje Dizin Yapısı

```text
BIST-TREND-FORECASTER/
├── .github/workflows/           # CI, 18:30 TRT günlük tarama, haftalık retrain, keep-alive
├── api/                         # Bağımsız FastAPI çıkarım, sağlık & Prometheus servisi
│   ├── main.py                  # /health, /api/v1/observability/summary, /predict, /drift, /metrics
│   └── schemas.py               # Pydantic v2 yanıt şemaları
├── data/
│   ├── bist30_combined.csv      # BIST 30 + makro tarihsel veri seti
│   ├── prediction_audit.json    # Otonom günlük tahmin gerçekleşme defteri
│   └── system_health.json       # ControlCenter 8 bileşenli sağlık anlık görüntüsü
├── models/                      # XGBoost (1G/5G/20G), LightGBM, CatBoost, meta & plots
├── scripts/
│   ├── sync_hf.py               # Frontmatter korumalı Hugging Face Spaces senkronizasyonu
│   ├── notify_controlcenter.py  # HMAC-SHA256 ControlCenter push webhook bildirici
│   └── keep_alive_ping.py       # 6 saatlik konteyner uyku önleyici ping
├── src/
│   ├── ui/                      # Modüler Sanzo Wada Streamlit arayüz paketi
│   │   ├── palette.py           # Sanzo Wada tekil renk sistemi
│   │   ├── components.py        # Ortak önbellekler, kilitli Plotly & hata koruma
│   │   ├── single_ticker.py     # Ana Teknik Tahmin görünümü ve sayfa yönlendirici
│   │   ├── scanner.py           # BIST 30 Piyasa Fırsat Radarı
│   │   ├── risk_desk_view.py    # Risk Masası, Backtest, Laboratuvar & Paper Trading
│   │   ├── fundamental_view.py  # Temel Analiz, KAP LLM, Kantitatif Karne & Peer
│   │   └── mlops_view.py        # 8 Bileşen Sağlığı, PSI, Kavram Kayması & XAI Post-Mortem
│   ├── health_diagnostics.py    # 8 alt sistemli öz-teşhis motoru
│   ├── diagnosis.py             # Yanılgı kök neden (XAI post-mortem) analizi
│   ├── risk_guard.py            # Piyasa şoku devre kesici kalkanı
│   ├── rate_limiter.py          # Oturum bazlı kayan pencere LLM hız sınırlayıcı
│   ├── ensemble.py              # XGBoost + LightGBM + CatBoost topluluk motoru
│   ├── calibration.py           # Olasılık kalibrasyonu (Brier / ECE / Reliability)
│   └── ...                      # features, backtest, drift, explain, tracker, scanner vb.
├── tests/                       # 455+ birim, API, workflow ve AppTest UI testi
├── .env.example                 # Ortam değişkenleri şablonu
├── app.py                       # Ana Streamlit giriş noktası
├── Dockerfile                   # Slim non-root üretim konteyneri
└── docker-compose.yml           # Streamlit (8501) + FastAPI (8002) orkestrasyonu
```

---

## Yasal Uyarı

Bu platformda sunulan tüm yapay zeka yön tahminleri, olasılık hesaplamaları, teknik göstergeler ve portföy optimizasyonu çıktıları **yalnızca bilgilendirme ve karar destek amaçlıdır**. SPK kapsamında **Yatırım Danışmanlığı / Yatırım Tavsiyesi Değildir (YTD)**.

---

<div align="center">

Geliştirici: **Muhammed Güler**  
[GitHub Profil](https://github.com/themuhammedguler) • [LinkedIn](https://www.linkedin.com/in/themuhammedguler) • [Hugging Face](https://huggingface.co/themuhammedguler)

BIST Trend Forecaster © 2026 · Açık Kaynak Karar Destek Platformu

</div>
