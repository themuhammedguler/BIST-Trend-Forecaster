<div align="center">

<img src="assets/logo.png" alt="BIST Trend Forecaster Logo" width="120" />

# BIST Trend Forecaster
### Borsa İstanbul BIST 100 Yapay Zeka Tabanlı Yön Tahmin, Kantitatif Analiz ve MLOps Platformu

[![CI Pipeline](https://img.shields.io/github/actions/workflow/status/themuhammedguler/BIST-Trend-Forecaster/ci.yml?branch=main&label=CI%20Pipeline&logo=github&style=for-the-badge)](https://github.com/themuhammedguler/BIST-Trend-Forecaster/actions)
[![Unit Tests](https://img.shields.io/badge/Tests-460%2B%20Passed-5FA881?style=for-the-badge&logo=pytest&logoColor=white)](https://github.com/themuhammedguler/BIST-Trend-Forecaster)
[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.13-5B9AA0?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-161F28?style=for-the-badge&logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)
[![License](https://img.shields.io/badge/License-MIT-D49B54?style=for-the-badge)](LICENSE)

<br/>

[Canlı Streamlit Uygulaması](https://bist-trend-forecaster.streamlit.app/) • [Hugging Face Space](https://huggingface.co/spaces/themuhammedguler/BIST-Trend-Forecaster) • [Deney ve Kıyaslama Raporu](docs/experiments/model_benchmark_report.md)

</div>

---

## Proje Genel Bakışı ve Problem Tanımı

Borsa İstanbul'da yüksek enflasyon ve kur oynaklığı nedeniyle 2018'den 2026'ya hisse fiyat ölçekleri onlarca kat değişmiştir. Bu ortamda klasik makine öğrenimi yaklaşımları üç temel noktada kırılır: rastgele veri bölünmesi geleceği sızdırır (*look-ahead bias*), tekil ağaç modelleri aşırı özgüvenli (yüksek Log Loss) olasılıklar üretir ve üretimde izlenmeyen modeller piyasa rejimi değiştiğinde sessizce bozulur.

**BIST Trend Forecaster**, bu sorunları uçtan uca çözmek için tasarlanmış bir **kantitatif analiz ve kapalı döngü MLOps karar destek platformudur**. BIST 100 endeksindeki 100 hisse için **1 günlük, 1 haftalık (5G) ve 1 aylık (20G)** yön olasılıklarını üretir; bu sinyalleri açıklanabilir yapay zeka (TreeSHAP), piyasa şoku koruması, portföy optimizasyonu, temel/KAP analizi ve otomatik model sağlık izleme altyapısıyla tek bir çatı altında birleştirir.

### Canlı Erişim

| Platform | Durum | Bağlantı |
| :--- | :---: | :--- |
| **Streamlit Cloud** | Yayında | [![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://bist-trend-forecaster.streamlit.app/) |
| **Hugging Face Spaces** | Yayında | [![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-5B9AA0?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/themuhammedguler/BIST-Trend-Forecaster) |

---

## Sistem Mimarisi

```mermaid
flowchart LR
    A["Veri Toplama\n(yfinance BIST 100 + Makro + Canlı Kotasyon)"] --> B["Öznitelik & Veri Kapısı\n(24 Ölçek-Duyarsız Gösterge + Pandera)"]
    B --> C["Kalibre 3-Model Topluluk\n(XGBoost · LightGBM · CatBoost · OOF · T=1.35)"]
    C --> D["Karar, Risk & Portföy Motoru\n(TreeSHAP · Risk Guard · Kelly · Markowitz MPT)"]
    D --> E["Kurumsal Web Arayüzü\n(7 Modüler Çalışma Alanı — Streamlit)"]
    C --> F["FastAPI & Gözlemlenebilirlik\n(/health · /predict · /drift · /metrics · ControlCenter)"]
    C --> G["Otonom Operasyonlar\n(18:23 TRT Günlük Tarama · Haftalık Retrain)"]
```

---

## Öne Çıkan Yetenekler

- **Çoklu Vade Trend Matrisi ve Konfluans Analizi:** Kısa vadeli gürültüyü orta ve uzun vadeli trendden ayırmak için 1 günlük, 1 haftalık (5 iş günü) ve 1 aylık (20 iş günü) bağımsız modeller çalıştırılır. Her vade için son 20 günlük oynaklıktan türetilen %95 istatistiksel fiyat koridoru ve üç vadenin ortak yönünü sentezleyen konfluans skoru hesaplanır.
- **Kalibre 3-Model Topluluk Motoru:** Tek bir ağaç algoritmasının varyansını azaltmak için XGBoost, LightGBM ve CatBoost modelleri BIST 100 verisi üzerinde birlikte eğitilir. Eğitim seti içinde ileri yürüyüşlü (*Out-of-Fold*) doğrulamayla çeşitlilik kısıtlı ağırlıklar (`%30 / %20 / %50`) öğrenilir ve 1-parametreli Sıcaklık Ölçekleme (*Temperature Scaling*, `T = 1.35`) uygulanarak `0.50` karar sınırı bozulmadan olasılık kalitesi (Log Loss `0.6903`) iyileştirilir.
- **BIST 100 Piyasa Fırsat Radarı ve Portföy Optimizasyonu:** Endeksteki 100 hisseyi canlı seans kotasyonlarıyla eş zamanlı tarayarak yükseliş potansiyeli en yüksek ve risk düzeyi en kritik hisseleri ayrıştırır. Sektörel ısı haritası (Treemap), Markowitz Maksimum Sharpe sermaye dağılımı, Kelly pozisyon boyutlandırma ve tarayıcı adresinde kalıcı tutulan kişisel izleme sepetini tek çalışma alanında sunar.
- **Risk Masası, Piyasa Şoku Kalkanı ve Simülasyon Merkezi:** ADX trend gücü, Pivot destek/direnç, Risk/Ödül (R:R), Fibonacci ve 14 günlük ATR zarar-kes / hedef seviyelerini anlık hesaplar. Endeks veya kur şoklarında `risk_guard` kalkanı alım sinyallerini otomatik nakit korumasına çeker; Simülasyon Merkezi ise TL bazlı Sanal Portföy, Makro Şok Tornado, BIST 100 Walk-Forward ve Eşik/Kalibrasyon analizlerini bir arada yürütür.
- **Temel Analiz, KAP Duygu Motoru ve Hibrit Karar:** Teknik model olasılığını yalnızca fiyat hareketleriyle sınırlı bırakmaz; şirketin son KAP bildirimlerini hız sınırlayıcı korumalı Gemini modeliyle (ve yedek haber sınıflandırıcıyla) puanlayarak teknik sinyalle birleştirir. DuPont ROE ayrıştırması, Altman Z-Skoru, DCF değerleme, bilanço özeti ve Eşler Arası (Peer) rakip kıyaslama matrisiyle temel resmi tamamlar.
- **Açıklanabilir Yapay Zeka ve Kapalı Döngü MLOps:** Her tahminin arkasındaki en etkili 8 göstergeyi TreeSHAP şelale grafiğiyle şeffaf biçimde açıklar. Pandera şema doğrulaması, 8 alt sistemli canlı sağlık teşhisi, PSI veri sapması, 14 günlük gerçekleşen Kavram Kayması izleme (kritik eşikte otomatik Optuna hiperparametre araması), XAI post-mortem kök neden analizi ve FastAPI + ControlCenter entegrasyonuyla modeli üretimde uçtan uca yönetir.

---

## Mühendislik Kararları: Neyi, Neden ve Nasıl Yaptık?

| Karar | Neden? (Çözülen Sorun) | Nasıl Uyguladık? |
| :--- | :--- | :--- |
| **Zaman Serisi Kesimi (Temporal Split)** | Rastgele `train_test_split` finansal veride geleceği sızdırır ve yapay yüksek doğruluk üretir. | Tüm BIST 100 hisseleri tek bir tarihsel kesim noktasıyla (`get_temporal_split`) ayrılır; test seti (`2026-02-06` sonrası) eğitime ve kalibrasyona hiç dahil edilmez. |
| **Üstel Zaman Ağırlıklı Eğitim (`half_life_days=730`)** | Eski piyasa rejimlerini tamamen atmak örneklem gücünü düşürürken, eşit ağırlık vermek güncel BIST rejimine uyumu yavaşlatır. | Yakın dönem gözlemlere üstel olarak daha fazla ağırlık veren ve ortalaması `1.0`'a normalize edilen zaman sönümleme vektörü kullanılır. |
| **1-Parametreli Temperature Scaling (`TemperatureScaler`)** | Serbest kesimli Platt kalibrasyonu rejim değişikliğinde `0.50` karar sınırını kaydırarak yön doğruluğunu düşürebilir. | Yalnızca logit ölçeğini ayarlayan tek parametreli sıcaklık ölçekleyici (`T = 1.35`) ile doğruluk korunurken Log Loss ve Brier skoru düşürülür. |
| **Champion vs. Challenger Terfi Kapısı** | Her haftalık yeniden eğitimde mevcut modeli körlemesine ezmek üretim kalitesini geriletebilir. | Yeni aday model, mevcut canlı şampiyonla aynı örneklem dışı test kesitinde (`0.5 × ROC-AUC + 0.5 × Accuracy`) yarıştırılır; eşiği geçemeyen aday reddedilir ve canlı ağırlıklar korunur. |
| **Eğitim–Servis Tutarlılığı (Zero Train-Serve Skew)** | Yalnızca çoklu hisse tablosunda hesaplanabilen öznitelikler canlı tek-hisse çıkarımında bozulur. | Tüm 24 öznitelik tek hissenin OHLCV verisi ile BIST 100 / USD/TRY makro serisinden eğitimde ve canlıda birebir aynı kodla üretilir; artımlı veri indirmede Pandera şema kapısı uygulanır. |

---

## Örneklem Dışı Model Performansı

Aşağıdaki metrikler, eğitim ve kalibrasyona hiç dahil edilmemiş **dokunulmamış 2026 BIST 100 örneklem dışı (Out-of-Sample) test kesiti** (`2026-02-06 → 2026-12-24`, `168.510` eğitim / `21.979` test satırı) üzerinde doğrudan ölçülmüştür:

| Model | Doğruluk (Accuracy) | Dengeli Doğruluk | ROC-AUC | Log Loss | Rol / Not |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (Ana Model)** | **`%54.64`** | **`%54.30`** | **`0.5412`** | **`0.6903`** | Champion kapısından geçmiş düzenli 1G model (TreeSHAP kaynağı) |
| **LightGBM (Düzenli)** | `%53.63` | `%53.13` | `0.5384` | `0.6916` | Sığ ve yüksek düzenli ağaçlarla topluluk bileşeni |
| **CatBoost (Sığ Düzenli)** | `%52.85` | `%52.59` | `0.5375` | `0.6911` | Düşük varyanslı dengeleyici simetrik ağaçlar |
| **Kalibre Topluluk (Ensemble, `T=1.35`)** | `%53.78` | `%53.43` | `0.5391` | **`0.6903`** | OOF ağırlık (`0.30 / 0.20 / 0.50`) ile en düşük Log Loss (Fırsat Radarı & Günlük Bülten) |

---

## Platform Çalışma Alanları

| Grup | Çalışma Alanı | Ne Sunar? |
| :--- | :--- | :--- |
| **Piyasa & Sinyal** | **Teknik Tahmin & Grafikler** | Canlı seans fiyatı, 1G/5G/20G tahmin matrisi, Hibrit Karar kartı, kilitli mum grafiği, Top-8 TreeSHAP şelalesi ve 6 aylık Backtest. |
| **Piyasa & Sinyal** | **BIST 100 Fırsat Radarı** | 100 hissenin anlık ensemble taraması, Top 5 fırsat/risk, sektörel ısı haritası (Treemap), Markowitz/Kelly dağılımı ve kalıcı URL izleme sepeti. |
| **Piyasa & Sinyal** | **Risk Masası & Teknik Detaylar** | ADX, Golden/Death Cross, Pivot (S1/S2/R1/R2), R:R, Fibonacci, 14G ATR Stop-Loss/Hedef, mum formasyonları, makro göstergeler ve Kelly boyutlandırma. |
| **Temel & Kantitatif** | **Kantitatif Karne & Rakip Analizi** | DuPont ROE, Altman Z-Skoru, DCF değerleme, temettü güvenliği, bilanço özeti ve Eşler Arası (Peer) rakip kıyaslama matrisi. |
| **Temel & Kantitatif** | **KAP Haberleri & Duygu Analizi** | Son KAP bildirimleri, hız sınırlayıcı korumalı Gemini duygu/etki puanlaması ve kurumsal haber arşivi. |
| **Simülasyon & MLOps** | **Simülasyon & Strateji Merkezi** | 4 sekmeli merkez: Sanal Portföy (TL), Makro Şok (Tornado), BIST 100 Örneklem Dışı Walk-Forward ve Eşik/Kalibrasyon taraması. |
| **Simülasyon & MLOps** | **Model Doğrulama & MLOps** | 3 sekmeli operasyon konsolu: Tahmin Başarı Takibi (XAI Post-Mortem), 8 Bileşenli Sistem Sağlığı & PSI/Kavram Kayması ve Model/Deney Geçmişi. |

---

## Öznitelik Mühendisliği

Model, enflasyon ve fiyat ölçeğinden bağımsız **24 teknik, makro ve takvim özniteliği** kullanır:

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

### 1. Yerel Ortam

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

### 2. Docker Compose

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
├── .github/workflows/           # CI, 18:23 TRT günlük tarama, haftalık retrain, keep-alive
├── api/                         # Bağımsız FastAPI Çıkarım & Telemetri Servisi
│   ├── main.py                  # /health, /api/v1/observability/summary, /predict, /drift, /metrics
│   └── schemas.py               # Pydantic v2 yanıt şemaları
├── data/                        # Veri artefaktları (data/bist100/ yıllık CSV'ler, prediction_audit.json, system_health.json)
├── models/                      # XGBoost (1G/5G/20G), LightGBM, CatBoost, ensemble_weights.json, meta & plots
├── scripts/                     # Operasyon & dağıtım CLI betikleri (sync_hf, notify_controlcenter, keep_alive)
├── src/                         # Tek Yönlü Katmanlı Uygulama Paketi
│   ├── core/                    # config, network, session_calendar, rate_limiter
│   ├── data/                    # ingestion, validation (Pandera), features (24), live_data, live_market
│   ├── modeling/                # train, tune, ensemble, multi_horizon, calibration, metrics, explain, benchmark, metadata
│   ├── quant/                   # signals, patterns, risk_guard, risk_sizing, portfolio_optimizer, backtest, simulator, hybrid_decision, scanner
│   ├── fundamental/             # kap_news, kap_llm, fundamental_rag, colab_llm
│   ├── mlops/                   # drift, tracker, diagnosis, promotion, mlflow_tracking, health_diagnostics
│   ├── services/                # daily_updater, email_alerts, analytics
│   └── ui/                      # Modüler Streamlit Arayüzü
│       ├── palette.py           # Tekil tema ve renk sabitleri
│       ├── components.py        # Ortak KPI kartları, önbellekler, kilitli Plotly & hata koruma
│       └── views/               # single_ticker, scanner_view, risk_desk_view, fundamental_view, mlops_view
├── tests/                       # `src/` katmanlarını birebir aynalayan 460+ test paketi
├── .env.example                 # Ortam değişkenleri şablonu
├── app.py                       # Ana Streamlit giriş noktası (Streamlit Cloud & HF Spaces)
├── Dockerfile                   # Slim non-root üretim konteyneri
└── docker-compose.yml           # Streamlit (8501) + FastAPI (8002) orkestrasyonu
```

---

## Yasal Uyarı

Bu platformda sunulan tüm yapay zeka yön tahminleri, olasılık hesaplamaları, teknik göstergeler ve portföy optimizasyonu çıktıları **yalnızca bilgilendirme ve karar destek amaçlıdır**. SPK kapsamında **Yatırım Danışmanlığı / Yatırım Tavsiyesi Değildir (YTD)**.

---

<div align="center">

Geliştirici: **Muhammed Güler**  
[GitHub Profil](https://github.com/themuhammedguler) • [LinkedIn](https://www.linkedin.com/in/themuhammedguler) • [Hugging Face](https://huggingface.co/themuhammedguler) • [Kaggle](https://www.kaggle.com/themuhammedguler)

BIST Trend Forecaster © 2026 · Açık Kaynak Karar Destek Platformu

</div>
