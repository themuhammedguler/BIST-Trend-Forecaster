export type WorkspaceId =
  | "technical"
  | "scanner"
  | "risk-desk"
  | "fundamental"
  | "peer"
  | "kap"
  | "simulation"
  | "mlops";

export interface TourStep {
  targetId: string;
  title: string;
  description: string;
  subTab?: string;
}

export const WORKSPACE_TOUR_STEPS: Record<WorkspaceId, TourStep[]> = {
  technical: [
    {
      targetId: "tech-hero",
      title: "Anlık Fiyat & Model Kararı",
      description:
        "Canlı seans fiyatı, 1 günlük yön sinyali ve Piyasa Şoku Kalkanı durumu tek bakışta burada yer alır."
    },
    {
      targetId: "tech-candles",
      title: "Mum Grafiği & Tam Boy SMA 200",
      description:
        "Tam boy SMA 200, SMA 50, Pivot ve ATR hedefleri yer alır. Yakınlaştırdıktan sonra Sıfırla ile başa dönebilirsiniz."
    },
    {
      targetId: "tech-horizons",
      subTab: "overview",
      title: "Çoklu Vade Matrisi",
      description:
        "1 Gün, 1 Hafta ve 1 Ay vadelerinin yükseliş ihtimalleri ile %95 istatistiksel fiyat koridorunu karşılaştırır."
    },
    {
      targetId: "tech-shap",
      subTab: "overview",
      title: "Açıklanabilir Yapay Zeka (TreeSHAP)",
      description:
        "Modelin tahmin olasılığını yukarı veya aşağı iten en etkili 8 göstergeyi şeffaf biçimde gösterir."
    },
    {
      targetId: "tech-backtest",
      subTab: "backtest",
      title: "6 Aylık Backtest & PPF Alpha",
      description:
        "Model stratejisini Al-Tut ve Para Piyasası Fonu (PPF) getirisiyle 3-durumlu kıyaslama tablosunda değerlendirir."
    }
  ],
  scanner: [
    {
      targetId: "scan-filters",
      subTab: "table",
      title: "Sektör & Sinyal Filtreleri",
      description: "100 hisseyi sektör veya model yön sinyaline göre anında süzebilirsiniz."
    },
    {
      targetId: "scan-table",
      subTab: "table",
      title: "Tüm BIST 100 Liderlik Tablosu",
      description: "Herhangi bir hisseye tıklayarak doğrudan Teknik Analiz ekranına geçebilirsiniz."
    },
    {
      targetId: "scan-pulse",
      subTab: "highlights",
      title: "BIST 100 Canlı Piyasa Nabzı",
      description: "Günün en çok yükselen ve en çok gerileyen BIST 100 hisselerini anlık özetler."
    },
    {
      targetId: "scan-top",
      subTab: "highlights",
      title: "Top 5 Fırsat & Risk",
      description: "Topluluk modelinin en güçlü alım ve en yüksek risk gördüğü hisseleri ayrıştırır."
    }
  ],
  "risk-desk": [
    {
      targetId: "risk-groups",
      title: "Gruplanmış Risk Masası",
      description: "Trend gücü (ADX), Pivot destek/direnç, R:R oranı ve Fibonacci seviyeleri tek ızgarada."
    },
    {
      targetId: "risk-atr",
      title: "14G ATR Çıkış & Hedefler",
      description: "Oynaklığa duyarlı Stop-Loss, Hedef 1 ve Hedef 2 seviyelerini otomatik hesaplar."
    },
    {
      targetId: "risk-kelly",
      title: "Kelly Pozisyon Boyutlandırma",
      description: "Model güveni ve hisse oynaklığına göre önerilen maksimum portföy payını sunar."
    }
  ],
  fundamental: [
    {
      targetId: "fund-quant",
      title: "Finansal Karne (DuPont & Altman Z)",
      description: "Özkaynak kârlılığı ayrıştırması, bilanço dayanıklılığı, DCF ve temettü güvenliğini özetler."
    }
  ],
  peer: [
    {
      targetId: "fund-peer",
      title: "Akıllı 3-Durumlu Rakip Kıyaslama",
      description: "Seçili hisseyi rakibiyle kıyaslar: eşik altı kırmızı, lider yeşil, eşik üstü diğer değerler nötr görünür."
    }
  ],
  kap: [
    {
      targetId: "kap-summary",
      title: "KAP Duygu & Etki Skoru",
      description: "Son KAP bildirimleri hız sınırlayıcı korumalı Gemini veya kural tabanlı motorla puanlanır."
    },
    {
      targetId: "kap-table",
      title: "Bildirim Arşivi",
      description: "Şirkete ait güncel KAP başlıklarını tarih ve etki kategorisiyle listeler."
    }
  ],
  simulation: [
    {
      targetId: "sim-paper",
      subTab: "paper",
      title: "Sanal Portföy & PPF Alpha",
      description: "Hazır senaryo açılır listesiyle TL bazlı strateji getirisini Al-Tut ve PPF ile karşılaştırın."
    },
    {
      targetId: "sim-paper-controls",
      subTab: "paper",
      title: "Histerezis & 3-Model Topluluk Kontrolleri",
      description:
        "Histerezis / Tutma Bandı açıkken model giriş eşiğinden alıp çıkış eşiğine düşmedikçe satmaz; gereksiz al-sat testeresini ve komisyon kaybını azaltır. 3-Model Kalibre Topluluk açıkken XGBoost, LightGBM ve CatBoost ortak oylaması kullanılır; kapalıyken yalnızca ana XGBoost modeli test edilir."
    },
    {
      targetId: "sim-macro",
      subTab: "macro",
      title: "Makro Şok Tornado Simülatörü",
      description: "Kur, faiz ve petrol şoklarının şirket kârlılığına etkisini hazır senaryolarla test edin."
    },
    {
      targetId: "sim-wf",
      subTab: "walkforward",
      title: "BIST 100 Örneklem Dışı Walk-Forward",
      description: "Top-K portföy backtestini BIST 100 Eşit Ağırlık ve XU100 endeksiyle kıyaslar."
    },
    {
      targetId: "sim-cal",
      subTab: "calibration",
      title: "Eşik Taraması & Kalibrasyon",
      description: "Farklı güven eşiklerindeki getiriyi ve model olasılık kalibrasyonunu (Brier / ECE) gösterir."
    }
  ],
  mlops: [
    {
      targetId: "mlops-health",
      subTab: "health",
      title: "8 Alt Sistem Bileşen Sağlığı",
      description: "Model, veri seti, öznitelik hattı ve 14G kavram kayması durumunu canlı denetler."
    },
    {
      targetId: "mlops-audit",
      subTab: "audit",
      title: "Tahmin Başarı Takibi",
      description: "Gerçekleşmiş 1 günlük tahmin isabetini ve XAI kök neden özetini gösterir."
    },
    {
      targetId: "mlops-models",
      subTab: "models",
      title: "Model Kıyaslama & Deney Geçmişi",
      description: "XGBoost, LightGBM, CatBoost ve Topluluk metriklerini 3-durumlu tabloda karşılaştırır."
    }
  ]
};
