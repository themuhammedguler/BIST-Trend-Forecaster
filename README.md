<div align="center">

<img src="assets/logo.png" alt="BIST Trend Forecaster Logo" width="120" />

# BIST Trend Forecaster
### Borsa İstanbul BIST 100 Yapay Zeka Tabanlı Yön Tahmin, Kantitatif Analiz ve MLOps Platformu

[![CI Pipeline](https://img.shields.io/github/actions/workflow/status/themuhammedguler/BIST-Trend-Forecaster/ci.yml?branch=main&label=CI%20Pipeline&logo=github&style=for-the-badge)](https://github.com/themuhammedguler/BIST-Trend-Forecaster/actions)
[![Unit Tests](https://img.shields.io/badge/Tests-470%2B%20Passed-5FA881?style=for-the-badge&logo=pytest&logoColor=white)](https://github.com/themuhammedguler/BIST-Trend-Forecaster)
[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.13-5B9AA0?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![React SPA](https://img.shields.io/badge/React%2019-TypeScript%20%2B%20Vite-D49B54?style=for-the-badge&logo=react&logoColor=white)](web/)
[![FastAPI](https://img.shields.io/badge/FastAPI-BFF%20%2B%20REST-5FA881?style=for-the-badge&logo=fastapi&logoColor=white)](api/main.py)
[![License](https://img.shields.io/badge/License-MIT-161F28?style=for-the-badge)](LICENSE)

<br/>

[Sistem Mimarisi](#sistem-mimarisi) • [Öne Çıkan Yetenekler](#öne-çıkan-yetenekler) • [Model Performansı](#örneklem-dışı-model-performansı) • [Çalışma Alanları](#platform-çalışma-alanları) • [Kurulum](#kurulum-ve-çalıştırma) • [Finansal Analist Chatbotu](https://financial-analyst-chatbot-project.streamlit.app/)

</div>

---

> [!NOTE]
> **UI Tadilatta:** Yeni arayüz (React 19 + FastAPI web terminali) aktif olarak tadilat ve geliştirme aşamasındadır. Bu süreçte mevcut canlı sürüm yayında kalmaya devam etmektedir.

## Proje Genel Bakışı ve Problem Tanımı

Borsa İstanbul'da yüksek enflasyon ve kur oynaklığı nedeniyle 2018'den 2026'ya hisse fiyat ölçekleri onlarca kat değişmiştir. Bu ortamda klasik makine öğrenimi yaklaşımları üç temel noktada kırılır: rastgele veri bölünmesi geleceği sızdırır (*look-ahead bias*), tekil ağaç modelleri aşırı özgüvenli (yüksek Log Loss) olasılıklar üretir ve üretimde izlenmeyen modeller piyasa rejimi değiştiğinde sessizce bozulur.

**BIST Trend Forecaster**, bu sorunları uçtan uca çözmek için tasarlanmış bir **kantitatif analiz ve kapalı döngü MLOps karar destek platformudur**. BIST 100 endeksindeki 100 hisse için **1 günlük, 1 haftalık ve 1 aylık** yön olasılıklarını üretir; bu sinyalleri açıklanabilir yapay zeka (TreeSHAP), piyasa şoku koruması, portföy optimizasyonu, temel/KAP analizi ve otomatik model sağlık izleme altyapısıyla tek bir çatı altında birleştirir.

### Canlı Erişim ve Kardeş Proje

| Platform | Durum | Bağlantı |
| :--- | :---: | :--- |
| **Hugging Face Spaces** *(Öne Çıkan Canlı Sürüm)* | Yayında | [![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Spaces-5B9AA0?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/themuhammedguler/BIST-Trend-Forecaster) |
| **Streamlit Cloud** *(Yedek Arayüz)* | Yayında | [![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://bist-trend-forecaster.streamlit.app/) |
| **Finansal Analist Chatbotu** *(Kardeş Proje)* | Yayında | [![Chatbot](https://img.shields.io/badge/Finansal%20Analist-Chatbot-D49B54?logo=github&logoColor=white)](https://financial-analyst-chatbot-project.streamlit.app/) · [GitHub](https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project) |

---

## Sistem Mimarisi

![BIST Trend Forecaster Sistem Mimarisi](assets/system_architecture.png)

---

## Öne Çıkan Yetenekler

- **React 19 + FastAPI Web Terminali ve 6 Canlı Sanzo Wada Teması:** Mevcut Streamlit arayüzü yedek olarak korunurken, 0 ms sayfa geçişli React 19 / TypeScript / Vite SPA terminali FastAPI BFF üzerinden tüm 7 çalışma alanını sunar. 4 koyu + 2 açık WCAG AA doğrulamalı Sanzo Wada teması, mobil alt navigasyon çubuğu, PWA (`manifest.webmanifest`) desteği ve her sayfada `1/N` etkileşimli İpucu rehberi içerir.
- **TradingView Lightweight Charts ve Akıllı Kıyaslama:** Mum grafiklerinde tam boy SMA 200, SMA 50, Pivot ve ATR hedefleri ile tek tıkla yakınlaştırmayı sıfırlayan kompakt `Sıfırla` butonu yer alır. Kıyaslama tabloları eşik altı kötü değerleri kırmızı, lideri yeşil, eşik üstü diğer değerleri nötr renklendirir; PPF Alpha ve senaryo etkileri işaretine göre renklendirilmiş kısa açıklamalarla sunulur.
- **Kalibre 3-Model Topluluk Motoru ve Çoklu Vade Matrisi:** XGBoost, LightGBM ve CatBoost modelleri BIST 100 verisi üzerinde birlikte eğitilir; ileri yürüyüşlü (*Out-of-Fold*) çeşitlilik kısıtlı ağırlıklar (`%30 / %20 / %50`) ve 1-parametreli Temperature Scaling (`T = 1.35`) uygulanır. 1G, 5G ve 20G vadeler için %95 istatistiksel fiyat koridoru ve konfluans skoru hesaplanır.
- **BIST 100 Piyasa Fırsat Radarı ve Portföy Optimizasyonu:** Endeksteki 100 hisseyi canlı seans kotasyonlarıyla tarayarak Top 5 fırsat ve risk hisselerini ayrıştırır; sektörel ısı haritası, Markowitz Maksimum Sharpe ve Kelly pozisyon boyutlandırması sunar.
- **Temel Analiz, KAP Duygu Motoru ve Gizlilik Dostu Analitik:** DuPont ROE, Altman Z-Skoru, DCF değerleme, Eşler Arası (Peer) kıyaslama ve hız sınırlayıcı korumalı Gemini KAP duygu analizini birleştirir. Çerez ve ham IP tutmayan günlük tuzlu hash tabanlı ziyaretçi analitiği ve `ADMIN_ANALYTICS_KEY` korumalı gizli `#analytics` yönetici özeti içerir.
- **Kapalı Döngü MLOps ve ControlCenter Entegrasyonu:** Pandera şema kapısı, 8 alt sistemli canlı sağlık teşhisi, PSI veri sapması, 14 günlük Kavram Kayması izleme, XAI post-mortem kök neden analizi ve HMAC-SHA256 ControlCenter webhook bildirimleri ile modeli üretimde yönetir.

---

## Örneklem Dışı Model Performansı

Aşağıdaki metrikler, eğitim ve kalibrasyona hiç dahil edilmemiş **dokunulmamış 2026 BIST 100 örneklem dışı (Out-of-Sample) test kesiti** (`2026-02-06 → 2026-12-24`, `168.510` eğitim / `21.979` test satırı) üzerinde doğrudan ölçülmüştür:

| Model | Doğruluk | Dengeli Doğruluk | ROC-AUC | Log Loss | Rol / Not |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **XGBoost Ana Model** | **`%54.64`** | **`%54.30`** | **`0.5412`** | **`0.6903`** | Champion kapısından geçmiş düzenli 1G model (TreeSHAP kaynağı) |
| **LightGBM Düzenli** | `%53.63` | `%53.13` | `0.5384` | `0.6916` | Sığ ve yüksek düzenli ağaçlarla topluluk bileşeni |
| **CatBoost Sığ Düzenli** | `%52.85` | `%52.59` | `0.5375` | `0.6911` | Düşük varyanslı dengeleyici simetrik ağaçlar |
| **Kalibre Topluluk `T=1.35`** | `%53.78` | `%53.43` | `0.5391` | **`0.6903`** | OOF ağırlık (`0.30 / 0.20 / 0.50`) ile en düşük Log Loss |

---

## Platform Çalışma Alanları

| Grup | Çalışma Alanı | Ne Sunar? |
| :--- | :--- | :--- |
| **Piyasa & Sinyal** | **Teknik Tahmin & Grafikler** | Canlı seans fiyatı, 1G/5G/20G tahmin matrisi, Hibrit Karar, TradingView mum + tam boy SMA 200, Top-8 TreeSHAP ve 6A Backtest + PPF Alpha. |
| **Piyasa & Sinyal** | **BIST 100 Fırsat Radarı** | 100 hissenin anlık ensemble taraması, Top 5 fırsat/risk, sektör/sinyal filtreleri ve tek tıkla detay analize geçiş. |
| **Piyasa & Sinyal** | **Risk Masası & Teknik Detaylar** | Gruplanmış ADX, Pivot (S1/S2/R1/R2), R:R, Fibonacci, 14G ATR Stop-Loss/Hedef, makro göstergeler ve Kelly boyutlandırma. |
| **Temel & Kantitatif** | **Kantitatif Karne & Rakip Analizi** | DuPont ROE, Altman Z-Skoru, DCF değerleme, temettü güvenliği ve 3-durumlu Eşler Arası (Peer) rakip kıyaslama matrisi. |
| **Temel & Kantitatif** | **KAP Haberleri & Duygu Analizi** | Son KAP bildirimleri, hız sınırlayıcı korumalı Gemini duygu/etki puanlaması ve kurumsal haber arşivi. |
| **Simülasyon & MLOps** | **Simülasyon & Strateji Merkezi** | Sanal Portföy & PPF Alpha, Makro Şok Tornado ve BIST 100 Örneklem Dışı Walk-Forward (hazır senaryo açılır listeleriyle). |
| **Simülasyon & MLOps** | **Model Doğrulama & MLOps** | 8 bileşenli Sistem Sağlığı, PSI & 14G Kavram Kayması, 1G Tahmin Sicili ve 3-durumlu Model Kıyaslama. |

---

## Kurulum ve Çalıştırma

### 1. Modern React 19 + FastAPI Web Terminali

```bash
git clone https://github.com/themuhammedguler/BIST-Trend-Forecaster.git
cd BIST-Trend-Forecaster

python -m venv venv
.\venv\Scripts\activate
pip install -r requirements-api.txt

# React 19 SPA derlemesi
cd web && npm install && npm run build && cd ..

# FastAPI + React SPA tek sunucuda (http://localhost:8002)
uvicorn api.main:app --host 0.0.0.0 --port 8002
```

### 2. Yedek Streamlit Arayüzü

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Testler ve Kod Kalitesi

```bash
# Backend testleri ve Ruff kontrolleri
pip install -r requirements-dev.txt
pytest -q
ruff check .
ruff format . --check

# Frontend WCAG AA tema kontrast & 3-durumlu tablo testleri + derleme
cd web && npm run test && npm run build
```

---

<div align="center">

Geliştirici: **Muhammed Güler**  
[GitHub](https://github.com/themuhammedguler) • [LinkedIn](https://www.linkedin.com/in/themuhammedguler) • [Hugging Face](https://huggingface.co/themuhammedguler) • [Kaggle](https://www.kaggle.com/themuhammedguler)

BIST Trend Forecaster © 2026 · Açık Kaynak Karar Destek Platformu

</div>
