# api/schemas.py
"""FastAPI çıkarım servisi için Pydantic v2 yanıt şemaları."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ComponentHealth(BaseModel):
    status: str = Field(..., description="Bileşen durumu (ok | degraded | error)")
    latency_ms: float = Field(..., description="Kontrol süresi (ms)")
    message: str = Field(..., description="İnsan tarafından okunabilir teşhis özeti")
    details: dict[str, object] = Field(
        default_factory=dict, description="Bileşene özel ek metrikler"
    )


class HealthResponse(BaseModel):
    status: str = Field(..., description="Servis sağlık durumu (ok | degraded | error)")
    version: str = Field(default="4.0.0", description="Servis sürümü")
    checked_at: str | None = Field(None, description="Kontrol zaman damgası (UTC ISO)")
    model_loaded: bool = Field(..., description="Birincil XGBoost modelinin yüklü olup olmadığı")
    ensemble_models: list[str] = Field(
        default_factory=list, description="Aktif topluluk (Ensemble) alt modelleri"
    )
    model_version: str = Field(..., description="Aktif model sürümü")
    data_cutoff_date: str | None = Field(None, description="Model eğitim veri kesim tarihi")
    feature_count: int = Field(..., description="Model girdi öznitelik sayısı")
    test_accuracy: float | None = Field(None, description="Örneklem dışı test doğruluğu")
    dependencies: dict[str, str] = Field(
        default_factory=dict,
        description="ControlCenter alt sistem sağlık haritası (component -> ok|degraded|error)",
    )
    failing_components: list[str] = Field(
        default_factory=list, description="Hata (error) veren bileşen adları"
    )
    degraded_components: list[str] = Field(
        default_factory=list, description="Uyarı (degraded) veren bileşen adları"
    )
    components: dict[str, ComponentHealth] = Field(
        default_factory=dict, description="Bileşen bazlı ayrıntılı teşhis sonuçları"
    )


class ObservabilitySummaryResponse(BaseModel):
    status: str = Field(..., description="Genel sistem durumu (ok | degraded | error)")
    service: str = Field(default="bist-trend-forecaster", description="Servis kimliği")
    version: str = Field(default="4.0.0", description="Servis sürümü")
    checked_at: str = Field(..., description="Teşhis zaman damgası (UTC ISO)")
    total_latency_ms: float = Field(..., description="Toplam öz-teşhis süresi (ms)")
    dependencies: dict[str, str] = Field(default_factory=dict)
    failing_components: list[str] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    inference_counters: dict[str, float] = Field(default_factory=dict)
    components: dict[str, ComponentHealth] = Field(default_factory=dict)


class PredictionResponse(BaseModel):
    ticker: str = Field(..., description="BIST 100 hisse kodu (örn. THYAO)")
    as_of_date: str = Field(..., description="Tahminin hesaplandığı en son işlem tarihi")
    last_close: float = Field(..., description="Hissenin son kapanış fiyatı (TL)")
    signal: str = Field(..., description="Yön sinyali (Yükseliş | Düşüş | Nötr)")
    probability_up: float = Field(..., ge=0.0, le=1.0, description="1G yükseliş olasılığı")
    confidence_band: str = Field(..., description="Sinyal güven bandı")
    ensemble_votes: dict[str, float] = Field(
        default_factory=dict,
        description="XGBoost, LightGBM, CatBoost ve Topluluk (Ensemble) oyları",
    )
    horizons: dict[str, float] = Field(
        default_factory=dict,
        description="Çoklu vade (1d, 5d, 20d) yükseliş olasılıkları",
    )
    model_version: str = Field(..., description="Tahmini üreten model sürümü")


class DriftResponse(BaseModel):
    feature_drift_status: str = Field(..., description="PSI genel durum etiketi")
    max_psi: float = Field(..., description="Maksimum teknik gösterge PSI değeri")
    mean_psi: float = Field(..., description="Ortalama teknik gösterge PSI değeri")
    critical_features: list[str] = Field(
        default_factory=list, description="PSI > 0.25 olan kritik öznitelikler"
    )
    concept_drift_status: str = Field(..., description="Son 14G gerçekleşen kavram kayması durumu")
    concept_drift_hit_rate_14d: float | None = Field(
        None, description="Son 14 günlük gerçekleşen 1G isabet oranı (%)"
    )
    concept_drift_samples: int = Field(
        ..., description="Değerlendirilen gerçekleşmiş tahmin sayısı"
    )
    needs_retraining: bool = Field(
        ..., description="İsabet < %45 nedeniyle otomatik yeniden eğitim gerekliliği"
    )
