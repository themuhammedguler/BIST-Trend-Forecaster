"""Financial Analyst ChatBot Project ile RAG temel analiz entegrasyon istemcisi.

Bu modül, themuhammedguler/Financial-Analyst-ChatBot-Project tarafından üretilen
KAP, bilanço ve faaliyet raporu özetlerini (FundamentalReport) yapılandırılmış
JSON formatında çeker, önbelleğe alır ve arayüzde sunulmasını sağlar.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from src.core import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeyMetrics:
    """Temel finansal rasyolar."""

    pe_ratio: float | None = None
    pb_ratio: float | None = None
    net_profit_margin_trend: str = "Yatay"
    debt_to_equity: str = "Yönetilebilir"
    extra_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FundamentalReport:
    """Chatbot projesinden alınan yapılandırılmış temel analiz raporu."""

    ticker: str
    company_name: str
    report_date: str
    fundamental_summary: str
    sentiment_score: float
    sentiment_label: str
    key_metrics: KeyMetrics
    catalysts: list[str] = field(default_factory=list)
    risk_factors: list[str] = field(default_factory=list)
    recent_disclosures: list[dict[str, Any]] = field(default_factory=list)
    source: str = "unknown"
    error_message: str | None = None

    @property
    def badge(self) -> str:
        """Duygu skoruna ve etiketine göre görsel rozet döndürür."""
        score_str = f"{self.sentiment_score:+.2f}"
        if self.sentiment_label.lower() in ("pozitif", "positive"):
            return f"🟢 Pozitif ({score_str})"
        if self.sentiment_label.lower() in ("negatif", "negative"):
            return f"🔴 Negatif ({score_str})"
        return f"🟡 Nötr ({score_str})"

    @property
    def kap_disclosures(self) -> list[Any]:
        """recent_disclosures verilerini KAPDisclosure nesneleri olarak döndürür."""
        return convert_disclosures_to_kap(self.ticker, self.recent_disclosures)


def clean_ticker(ticker: str) -> str:
    """Hisse kodunu temizler ve standartlaştırır (örn: THYAO.IS -> THYAO)."""
    return ticker.upper().replace(".IS", "").strip()


def build_chatbot_deeplink(ticker: str, base_url: str | None = None) -> str:
    """Seçili hisse için Chatbot uygulamasına giden derin bağlantı (deep link) üretir."""
    norm_ticker = clean_ticker(ticker)
    url = (base_url or config.FINANCIAL_CHATBOT_URL).rstrip("/")
    return f"{url}/?ticker={norm_ticker}"


def convert_disclosures_to_kap(ticker: str, disclosures: list[dict[str, Any]]) -> list[Any]:
    """Chatbot projesinden gelen recent_disclosures verisini KAPDisclosure listesine dönüştürür."""
    from src.fundamental import kap_news

    results: list[kap_news.KAPDisclosure] = []
    clean = clean_ticker(ticker)
    for d in disclosures:
        if not isinstance(d, dict):
            continue
        title = str(d.get("Başlık") or d.get("title") or "").strip()
        if not title:
            continue
        date = str(d.get("Tarih") or d.get("date") or d.get("publish_date") or "").strip()
        cat = str(d.get("Kategori") or d.get("category") or "Özel Durum").strip()
        impact = str(d.get("Etki") or d.get("impact") or "Pozitif").strip().lower()

        if any(w in impact for w in ("pozitif", "positive", "olumlu")):
            category = kap_news.EventCategory.POSITIVE
            badge = f"🟢 {cat}"
        elif any(w in impact for w in ("negatif", "negative", "olumsuz")):
            category = kap_news.EventCategory.NEGATIVE
            badge = f"🔴 {cat}"
        else:
            category = kap_news.EventCategory.NEUTRAL
            badge = f"⚪ {cat}"

        summary = str(d.get("Özet") or d.get("summary") or title).strip()
        results.append(
            kap_news.KAPDisclosure(
                ticker=clean,
                title=title,
                summary=summary,
                publish_date=date,
                category=category,
                badge=badge,
                event_type=cat,
            )
        )
    return results


def parse_report_payload(payload: dict[str, Any], source: str = "unknown") -> FundamentalReport:
    """Ham sözlük verisini FundamentalReport nesnesine dönüştürür."""
    ticker = clean_ticker(str(payload.get("ticker", "BIST")))
    company_name = str(payload.get("company_name", ticker))
    report_date = str(payload.get("report_date", ""))
    fundamental_summary = str(payload.get("fundamental_summary", ""))

    try:
        sentiment_score = float(payload.get("sentiment_score", 0.0))
    except (TypeError, ValueError):
        sentiment_score = 0.0

    sentiment_label = str(payload.get("sentiment_label", "Nötr")).capitalize()

    raw_metrics = payload.get("key_metrics", {})
    if not isinstance(raw_metrics, dict):
        raw_metrics = {}

    def _to_float_or_none(val: Any) -> float | None:
        if val is None or val == "":
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    key_metrics = KeyMetrics(
        pe_ratio=_to_float_or_none(raw_metrics.get("pe_ratio")),
        pb_ratio=_to_float_or_none(raw_metrics.get("pb_ratio")),
        net_profit_margin_trend=str(raw_metrics.get("net_profit_margin_trend", "Yatay")),
        debt_to_equity=str(raw_metrics.get("debt_to_equity", "Yönetilebilir")),
        extra_metrics=raw_metrics.get("extra_metrics", {})
        if isinstance(raw_metrics.get("extra_metrics"), dict)
        else {},
    )

    catalysts = [str(c) for c in payload.get("catalysts", []) if isinstance(c, (str, int, float))]
    risk_factors = [
        str(r) for r in payload.get("risk_factors", []) if isinstance(r, (str, int, float))
    ]
    raw_disclosures = payload.get("recent_disclosures", payload.get("kap_events", []))
    disclosures = [dict(d) for d in raw_disclosures if isinstance(d, dict)]

    return FundamentalReport(
        ticker=ticker,
        company_name=company_name,
        report_date=report_date,
        fundamental_summary=fundamental_summary,
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        key_metrics=key_metrics,
        catalysts=catalysts,
        risk_factors=risk_factors,
        recent_disclosures=disclosures,
        source=source,
    )


def enrich_key_metrics_with_live_market_data(ticker: str, key_metrics: KeyMetrics) -> KeyMetrics:
    """Rapor içeriğinde eksik olan F/K veya PD/DD rasyolarını Yahoo Finance'den tamamlar."""
    if key_metrics.pe_ratio is not None and key_metrics.pb_ratio is not None:
        return key_metrics

    new_pe = key_metrics.pe_ratio
    new_pb = key_metrics.pb_ratio

    try:
        import yfinance as yf

        from src.core.network import ensure_ascii_ca_bundle

        ensure_ascii_ca_bundle()
        norm_sym = f"{clean_ticker(ticker)}.IS"
        t = yf.Ticker(norm_sym)
        info = getattr(t, "info", {}) or {}

        if new_pe is None:
            pe_val = info.get("trailingPE") or info.get("forwardPE")
            if isinstance(pe_val, (int, float)) and pe_val > 0:
                new_pe = round(float(pe_val), 2)

        if new_pb is None:
            pb_val = info.get("priceToBook")
            if isinstance(pb_val, (int, float)) and pb_val > 0:
                new_pb = round(float(pb_val), 2)
    except Exception as exc:
        logger.debug("Canlı piyasa çarpanları çekilemedi (%s): %s", ticker, exc)

    if new_pe != key_metrics.pe_ratio or new_pb != key_metrics.pb_ratio:
        return KeyMetrics(
            pe_ratio=new_pe,
            pb_ratio=new_pb,
            net_profit_margin_trend=key_metrics.net_profit_margin_trend,
            debt_to_equity=key_metrics.debt_to_equity,
            extra_metrics=dict(key_metrics.extra_metrics),
        )
    return key_metrics


def _fetch_from_url(url: str, timeout: float) -> dict[str, Any] | None:
    """HTTP GET isteği gönderip JSON cevabını döndürür."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "BIST-Trend-Forecaster/1.0 (Integration Client)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.status == 200:
                body = response.read().decode("utf-8")
                return json.loads(body)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
    ) as exc:
        logger.debug("URL'den temel analiz çekilemedi (%s): %s", url, exc)
    return None


def fetch_fundamental_report(
    ticker: str,
    api_url: str | None = None,
    raw_repo: str | None = None,
    timeout: float | None = None,
    local_reports_dir: str | Path | None = None,
    enrich_live_metrics: bool = True,
) -> FundamentalReport | None:
    """
    Belirtilen hisse için en güncel temel analiz raporunu getirir.

    Öncelik Sırası:
    1. Yerel rapor dizini (local_reports_dir)
    2. FastAPI servisi (FINANCIAL_CHATBOT_API_URL)
    3. GitHub Raw deposu (FINANCIAL_CHATBOT_RAW_REPO)
    """
    clean = clean_ticker(ticker)
    t_out = timeout if timeout is not None else config.FINANCIAL_CHATBOT_TIMEOUT_SECONDS
    report: FundamentalReport | None = None

    # 1. Yerel rapor kontrolü (testler veya paylaşımlı disk için)
    if local_reports_dir:
        for fname in (f"{clean}_latest.json", f"{clean}.json"):
            local_path = Path(local_reports_dir) / fname
            if local_path.is_file():
                try:
                    data = json.loads(local_path.read_text(encoding="utf-8"))
                    report = parse_report_payload(data, source="local_cache")
                    if report is not None:
                        break
                except Exception as e:
                    logger.debug("Yerel rapor okunamadı (%s): %s", local_path, e)

    # 2. FastAPI Servisi Kontrolü
    if report is None:
        active_api = api_url if api_url is not None else config.FINANCIAL_CHATBOT_API_URL
        if active_api:
            endpoint = f"{active_api.rstrip('/')}/api/v1/fundamental/{clean}"
            data = _fetch_from_url(endpoint, timeout=t_out)
            if data:
                report = parse_report_payload(data, source="api")

    # 3. GitHub Raw Deposu Kontrolü
    if report is None:
        active_repo = raw_repo or config.FINANCIAL_CHATBOT_RAW_REPO
        if active_repo:
            for raw_path in (f"reports/{clean}_latest.json", f"data/reports/{clean}.json"):
                raw_url = f"https://raw.githubusercontent.com/{active_repo}/main/{raw_path}"
                data = _fetch_from_url(raw_url, timeout=t_out)
                if data:
                    report = parse_report_payload(data, source="github_raw")
                    break

    if report is not None and enrich_live_metrics:
        if report.key_metrics.pe_ratio is None or report.key_metrics.pb_ratio is None:
            enriched = enrich_key_metrics_with_live_market_data(clean, report.key_metrics)
            report = replace(report, key_metrics=enriched)

    return report


# ============================================================================
# v2.0 KANTİTATİF DEĞERLEME, MAKRO STRES TESTİ VE PEER KIYASLAMA MOTORU
# (Financial-Analyst-ChatBot-Project v2.0.0 API & Deterministik Yedek Katmanı)
# ============================================================================

MACRO_TICKER_PROFILES: dict[str, dict[str, Any]] = {
    "THYAO": {
        "sector": "Havacılık / Ulaştırma",
        "fx_beta": 7.2,
        "rate_beta": -0.8,
        "oil_beta": -8.5,
        "fx_driver": (
            "Satış gelirlerinin %85+'i döviz (EUR/USD) cinsindendir. "
            "TL değer kaybı operasyonel marjları genişletir."
        ),
        "rate_driver": (
            "Uçak filosu finansmanı ağırlıklı olarak küresel döviz cinsi "
            "leasing ile yapılır; TL faiz duyarlılığı düşüktür."
        ),
        "oil_driver": (
            "Jet yakıtı giderleri toplam operasyonel maliyetin yaklaşık "
            "%38'ini oluşturur; petrol yükselişi kârı baskılar."
        ),
    },
    "PGSUS": {
        "sector": "Havacılık / Ulaştırma",
        "fx_beta": 6.8,
        "rate_beta": -1.0,
        "oil_beta": -9.0,
        "fx_driver": (
            "Uluslararası yolcu gelirleri döviz bazlıdır. Kur artışı pozitif katkı sağlar."
        ),
        "rate_driver": "Faiz duyarlılığı orta-düşük düzeydedir.",
        "oil_driver": "Akaryakıt tüketimi operasyonel kârlılığı doğrudan belirler.",
    },
    "TUPRS": {
        "sector": "Rafineri & Enerji",
        "fx_beta": 4.0,
        "rate_beta": -1.5,
        "oil_beta": 7.5,
        "fx_driver": (
            "Rafineri ürün satış fiyatları Akdeniz piyasası ve USD kuru ile "
            "endekslidir. Stok kârı dövizle paralel artar."
        ),
        "rate_driver": "İşletme sermayesi ve ham petrol alım finansmanı faiz gideri yaratır.",
        "oil_driver": (
            "Ham petrol fiyat artışı rafineri crack marjlarını genişletir ve "
            "pozitif stok değerleme kârı üretir."
        ),
    },
    "FROTO": {
        "sector": "Otomotiv",
        "fx_beta": 6.5,
        "rate_beta": -3.0,
        "oil_beta": -1.2,
        "fx_driver": (
            "Avrupa'ya yüksek ihracat ve 'cost-plus' (maliyet artı) "
            "sözleşmeler güçlü kur koruması sağlar."
        ),
        "rate_driver": "Yurtiçi taşıt kredisi faizlerindeki artış iç pazar talebini yavaşlatır.",
        "oil_driver": "Lojistik navlun giderleri üzerinden sınırlı negatif etki yaratır.",
    },
    "EREGL": {
        "sector": "Demir & Çelik",
        "fx_beta": 3.5,
        "rate_beta": -3.5,
        "oil_beta": -2.0,
        "fx_driver": (
            "Yassı çelik fiyatları uluslararası dolar paritesiyle belirlenir; "
            "gelirler döviz endekslidir."
        ),
        "rate_driver": (
            "İnşaat, sanayi ve yatırım talebi yüksek faiz ortamında "
            "yavaşlayarak çelik tüketimini azaltır."
        ),
        "oil_driver": "Küresel enerji ve metalurjik kömür maliyetlerini artırır.",
    },
    "ASELS": {
        "sector": "Savunma Sanayii",
        "fx_beta": 4.5,
        "rate_beta": -1.8,
        "oil_beta": -0.8,
        "fx_driver": (
            "Milyar dolarlık uluslararası ihracat bakiye siparişleri ve "
            "kur garantili kamu sözleşmeleri."
        ),
        "rate_driver": "Uzun vadeli Ar-Ge ve işletme sermayesi borçlanma maliyeti.",
        "oil_driver": "Enerji yoğunluğu düşüktür; petrol fiyatlarına duyarlılığı asgaridir.",
    },
    "BIMAS": {
        "sector": "Organize Perakende",
        "fx_beta": -2.2,
        "rate_beta": 2.0,
        "oil_beta": -2.5,
        "fx_driver": "İthal girdi maliyetleri artarken raf fiyatı geçişkenliği zaman alabilir.",
        "rate_driver": (
            "Net borçsuz ve güçlü nakit akışı sayesinde yüksek gecelik faiz "
            "ortamında faiz geliri elde eder."
        ),
        "oil_driver": "Geniş mağaza ağı ve lojistik tır filosu akaryakıt zamlarından etkilenir.",
    },
    "SISE": {
        "sector": "Cam & Sanayi",
        "fx_beta": 5.0,
        "rate_beta": -2.5,
        "oil_beta": -4.0,
        "fx_driver": "Küresel ölçekte ihracat ağı döviz gelirlerini destekler.",
        "rate_driver": "Kapasite yatırımları finansmanı için faiz yükü oluşturur.",
        "oil_driver": (
            "Cam fırınlarında doğalgaz ve enerji tüketimi çok yüksektir; "
            "enerji fiyatları marjı eritir."
        ),
    },
    "AKBNK": {
        "sector": "Bankacılık",
        "fx_beta": 0.5,
        "rate_beta": -3.8,
        "oil_beta": -1.0,
        "fx_driver": "Yasal düzenlemeler gereği yabancı para net genel pozisyonu nötre yakındır.",
        "rate_driver": (
            "Mevduat maliyetleri kredilerden daha hızlı yeniden fiyatlandığı için "
            "faiz artışında Net Faiz Marjı (NIM) kısa vadede daralır."
        ),
        "oil_driver": "Enflasyon ve makroekonomik istikrar kanalıyla dolaylı etki eder.",
    },
    "GARAN": {
        "sector": "Bankacılık",
        "fx_beta": 0.6,
        "rate_beta": -3.6,
        "oil_beta": -1.0,
        "fx_driver": "Dengeli döviz bilançosu ile kur şoklarına karşı korumalıdır.",
        "rate_driver": "Faiz artışları ilk etapta fonlama maliyetini artırır.",
        "oil_driver": "Dolaylı makroekonomik etki.",
    },
    "PETKM": {
        "sector": "Petrokimya",
        "fx_beta": 2.5,
        "rate_beta": -2.5,
        "oil_beta": -4.5,
        "fx_driver": "Ürün fiyatları dolar endekslidir.",
        "rate_driver": "İşletme sermayesi ihtiyacı borçlanmayı artırır.",
        "oil_driver": (
            "Hammadde olarak nafta tüketir; petrol artışı etilen-nafta makasını daraltır."
        ),
    },
    "ARCLK": {
        "sector": "Dayanıklı Tüketim",
        "fx_beta": 4.2,
        "rate_beta": -3.4,
        "oil_beta": -1.8,
        "fx_driver": "Avrupa (Whirlpool/Beko) ihracat gelirleri kur artışından pozitif beslenir.",
        "rate_driver": "Kredi kartı taksit ve finansman maliyeti iç talebi ve net kârı baskılar.",
        "oil_driver": "Plastik/petrokimya türevi hammadde ve küresel lojistik giderlerini artırır.",
    },
    "EKGYO": {
        "sector": "Gayrimenkul (GYO)",
        "fx_beta": 1.2,
        "rate_beta": -5.5,
        "oil_beta": -1.0,
        "fx_driver": "Arsa ve konut değerlemeleri enflasyon/kur geçişkenliğiyle orta vadede artar.",
        "rate_driver": "Yüksek konut kredisi faizleri gayrimenkul satış hızını yavaşlatır.",
        "oil_driver": "İnşaat ve demir-çimento nakliye maliyetleri üzerinden sınırlı negatif etki.",
    },
    "ENKAI": {
        "sector": "İnşaat & Enerji",
        "fx_beta": 6.4,
        "rate_beta": 1.5,
        "oil_beta": 1.2,
        "fx_driver": "Yurt dışı müteahhitlik projeleri ve döviz nakit rezervi kurdan kazanır.",
        "rate_driver": "Net nakit pozisyonu sayesinde yüksek faiz ortamında finansal gelir yazar.",
        "oil_driver": "Petrol ihracatçısı ülkelerdeki altyapı yatırımlarını doğrudan destekler.",
    },
    "GUBRF": {
        "sector": "Kimya & Gübre & Maden",
        "fx_beta": 3.8,
        "rate_beta": -2.2,
        "oil_beta": -2.8,
        "fx_driver": "Söğüt altın madeni gelirleri ve gübre fiyatlaması dolar bazlıdır.",
        "rate_driver": "Tarımsal kredi maliyetleri çiftçi gübre talebini etkiler.",
        "oil_driver": "Doğalgaz ve amonyak hammadde maliyetleri enerji fiyatlarına duyarlıdır.",
    },
    "HALKB": {
        "sector": "Bankacılık",
        "fx_beta": 0.3,
        "rate_beta": -4.4,
        "oil_beta": -1.0,
        "fx_driver": "Kamu bankası döviz pozisyonu dengelidir.",
        "rate_driver": "KOBİ kredi-mevduat makası yüksek politika faizinde kısa vadede daralır.",
        "oil_driver": "Enflasyon beklentileri üzerinden tahvil portföyünü dolaylı etkiler.",
    },
    "HEKTS": {
        "sector": "Tarım & Kimya",
        "fx_beta": 1.5,
        "rate_beta": -4.8,
        "oil_beta": -2.2,
        "fx_driver": "İthal aktif madde maliyetleri ile döviz bazlı fiyatlama kısmen dengelenir.",
        "rate_driver": "Yüksek işletme sermayesi ve finansman borcu faiz artışına çok duyarlıdır.",
        "oil_driver": "Kimyasal hammadde ve tedarik zinciri maliyetlerini artırır.",
    },
    "ISCTR": {
        "sector": "Bankacılık",
        "fx_beta": 1.4,
        "rate_beta": -3.5,
        "oil_beta": -1.0,
        "fx_driver": "Şişecam başta olmak üzere sanayi iştirakleri döviz gelirleriyle katkı sunar.",
        "rate_driver": "Mevduat fonlama maliyeti artışı kısa vadeli net faiz marjını sınırlar.",
        "oil_driver": "İştiraklerin enerji maliyetleri ve makro enflasyon kanalıyla dolaylı etki.",
    },
    "KCHOL": {
        "sector": "Holding",
        "fx_beta": 4.8,
        "rate_beta": -2.4,
        "oil_beta": 0.5,
        "fx_driver": "Otomotiv (FROTO/TOASO) ve dayanıklı tüketim ihracatı kur kalkanı sunar.",
        "rate_driver": "Bankacılık (YKBNK) ve dayanıklı tüketim talebi faiz artışından etkilenir.",
        "oil_driver": "Tüpraş rafineri kârlılığı enerji fiyat artışlarında holdingi dengeler.",
    },
    "KOZAA": {
        "sector": "Madencilik",
        "fx_beta": 5.8,
        "rate_beta": 1.8,
        "oil_beta": -1.4,
        "fx_driver": "Altın ve metal satışları tamamen ons/dolar kuru üzerinden fiyatlanır.",
        "rate_driver": "Güçlü solo nakit bilançosu yüksek TL faizinden mevduat geliri üretir.",
        "oil_driver": "Açık ocak ve tesis enerji/mazot giderleri üzerinden sınırlı maliyet artışı.",
    },
    "KOZAL": {
        "sector": "Altın Madenciliği",
        "fx_beta": 6.2,
        "rate_beta": 2.4,
        "oil_beta": -1.2,
        "fx_driver": "Ons altın ve USD/TRY yükselişi ciroya birebir pozitif yansır.",
        "rate_driver": "Sıfır finansal borç ve yüksek nakit varlığıyla faizden net kâr yazar.",
        "oil_driver": "Madencilik iş makinesi akaryakıt maliyetlerini sınırlı etkiler.",
    },
    "KRDMD": {
        "sector": "Demir & Çelik",
        "fx_beta": 3.2,
        "rate_beta": -3.8,
        "oil_beta": -2.2,
        "fx_driver": "Uzun çelik, ray ve profil satış fiyatları dolar bazında belirlenir.",
        "rate_driver": "Altyapı ve inşaat sektörü kredi faizlerine yüksek duyarlılık gösterir.",
        "oil_driver": "Kok kömürü ve enerji maliyetleri marjları etkiler.",
    },
    "SAHOL": {
        "sector": "Holding",
        "fx_beta": 3.4,
        "rate_beta": -2.2,
        "oil_beta": -0.6,
        "fx_driver": "Enerji üretim, malzeme teknolojileri ve solo döviz pozisyonu koruma sağlar.",
        "rate_driver": "Akbank ağırlığı nedeniyle faize duyarlıdır; solo nakdi tampon oluşturur.",
        "oil_driver": "Sanayi ve çimento iştiraklerinde enerji maliyetlerini etkiler.",
    },
    "SASA": {
        "sector": "Polyester & Petrokimya",
        "fx_beta": 3.6,
        "rate_beta": -4.2,
        "oil_beta": -3.8,
        "fx_driver": "PTA ve polyester elyaf fiyatları küresel dolar paritesine endekslidir.",
        "rate_driver": "Yüksek yatırım kredileri nedeniyle finansman gideri faize duyarlıdır.",
        "oil_driver": "Petrokimya türevi hammaddeler (PX/MEG) petrol fiyatlarıyla hareket eder.",
    },
    "TCELL": {
        "sector": "Telekomünikasyon",
        "fx_beta": -1.2,
        "rate_beta": -1.4,
        "oil_beta": -0.6,
        "fx_driver": "Altyapı yatırımları döviz bazlıdır ancak kur koruma türevleri güçlüdür.",
        "rate_driver": "Düzenli nakit akışı ve ARPU enflasyon uyarlaması faiz etkisini sınırlar.",
        "oil_driver": "Baz istasyonu elektrik giderleri dışında petrol duyarlılığı çok düşüktür.",
    },
    "TKFEN": {
        "sector": "İnşaat & Tarım",
        "fx_beta": 4.0,
        "rate_beta": -2.6,
        "oil_beta": 0.4,
        "fx_driver": "Yurt dışı taahhüt bakiye siparişleri ve Toros Tarım ihracatı döviz bazlıdır.",
        "rate_driver": "Tarımsal işletme sermayesi finansman maliyetleri faizden etkilenir.",
        "oil_driver": "Hazar ve Orta Doğu petrol üreticisi ülkelerin yatırım bütçesini destekler.",
    },
    "TOASO": {
        "sector": "Otomotiv",
        "fx_beta": 4.6,
        "rate_beta": -3.6,
        "oil_beta": -1.2,
        "fx_driver": "İhracat sözleşmeleri kur korumalıdır; iç pazar ise kur şokuna duyarlıdır.",
        "rate_driver": "Taşıt kredisi faizleri yurtiçi binek ve hafif ticari satışlarını etkiler.",
        "oil_driver": "Lojistik ve tedarik maliyetleri üzerinden sınırlı etki.",
    },
    "TSKB": {
        "sector": "Kalkınma & Yatırım Bankası",
        "fx_beta": 2.2,
        "rate_beta": -1.2,
        "oil_beta": -0.5,
        "fx_driver": "Kredi portföyünün büyük çoğunluğu uzun vadeli döviz yatırım kredileridir.",
        "rate_driver": "Mevduat toplamadığı ve kalkınma fonu kullandığı için NIM istikrarlıdır.",
        "oil_driver": "Yenilenebilir enerji projeleri finansman talebini dolaylı destekler.",
    },
    "TTKOM": {
        "sector": "Telekomünikasyon",
        "fx_beta": -1.8,
        "rate_beta": -2.1,
        "oil_beta": -0.6,
        "fx_driver": "Fiber ve 5G altyapı yatırımları döviz cinsi CAPEX gerektirir.",
        "rate_driver": "Taahhütlü abone sözleşmeleri yenilendikçe nakit akışı faizi dengeler.",
        "oil_driver": "Saha operasyonları dışında doğrudan petrol duyarlılığı düşüktür.",
    },
    "YKBNK": {
        "sector": "Bankacılık",
        "fx_beta": 0.6,
        "rate_beta": -3.9,
        "oil_beta": -1.0,
        "fx_driver": "Sendikasyon ve yabancı para pozisyonu tam koruma (hedge) altındadır.",
        "rate_driver": "TL mevduat fiyatlaması ve kredi büyüme sınırları marjı etkiler.",
        "oil_driver": "Makroekonomik enflasyon beklentileri üzerinden dolaylı etki.",
    },
    "AEFES": {
        "sector": "Gıda & İçecek",
        "fx_beta": 2.0,
        "rate_beta": -1.8,
        "oil_beta": -1.5,
        "fx_driver": "Yurt dışı operasyonlar ve ihracat kur etkisini dengeler.",
        "rate_driver": "Tüketici talebi ve işletme sermayesi faizden etkilenir.",
        "oil_driver": "Ambalaj ve dağıtım lojistik maliyetleri petrol fiyatlarına duyarlıdır.",
    },
    "AGHOL": {
        "sector": "Holding",
        "fx_beta": 3.5,
        "rate_beta": -2.0,
        "oil_beta": -0.4,
        "fx_driver": "İhracatçı iştirakler ve solo döviz pozisyonu kur kalkanı sağlar.",
        "rate_driver": "Finansal iştirakler ve iç talep faiz artışından etkilenir.",
        "oil_driver": "Sanayi iştiraklerinin enerji maliyetleri üzerinden sınırlı etki.",
    },
    "AHGAZ": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "AKCNS": {
        "sector": "Çimento & İnşaat Malzemeleri",
        "fx_beta": 2.4,
        "rate_beta": -3.6,
        "oil_beta": -2.6,
        "fx_driver": "İhracat gelirleri kur artışından pozitif katkı sağlar.",
        "rate_driver": "Konut ve altyapı kredi faizleri iç pazar talebini etkiler.",
        "oil_driver": "Fırın yakıtı ve enerji giderleri petrol/kömür fiyatlarına duyarlıdır.",
    },
    "AKFYE": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "AKSA": {
        "sector": "Kimya & Petrokimya",
        "fx_beta": 3.2,
        "rate_beta": -3.0,
        "oil_beta": -3.2,
        "fx_driver": "Küresel dolar bazlı ürün fiyatlaması ciroyu destekler.",
        "rate_driver": "İşletme sermayesi ve yatırım kredileri faize duyarlıdır.",
        "oil_driver": "Nafta ve petrokimya hammaddeleri petrol fiyat artışından baskılanır.",
    },
    "AKSEN": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "ALARK": {
        "sector": "Holding",
        "fx_beta": 3.5,
        "rate_beta": -2.0,
        "oil_beta": -0.4,
        "fx_driver": "İhracatçı iştirakler ve solo döviz pozisyonu kur kalkanı sağlar.",
        "rate_driver": "Finansal iştirakler ve iç talep faiz artışından etkilenir.",
        "oil_driver": "Sanayi iştiraklerinin enerji maliyetleri üzerinden sınırlı etki.",
    },
    "ALBRK": {
        "sector": "Bankacılık",
        "fx_beta": 0.6,
        "rate_beta": -3.8,
        "oil_beta": -1.0,
        "fx_driver": "Döviz pozisyonu regülasyonlarla dengelenmektedir.",
        "rate_driver": "Politika faizi artışı kısa vadede kredi-mevduat makasını baskılar.",
        "oil_driver": "Makro enflasyon beklentileri üzerinden dolaylı etki.",
    },
    "ALTNY": {
        "sector": "Savunma & Teknoloji",
        "fx_beta": 5.0,
        "rate_beta": -1.2,
        "oil_beta": -0.5,
        "fx_driver": "Döviz bazlı savunma ve teknoloji sözleşmeleri kur avantajı sunar.",
        "rate_driver": "Uzun vadeli kamu/ihracat avansları faiz etkisini sınırlar.",
        "oil_driver": "Enerji yoğunluğu düşük olduğu için petrol duyarlılığı sınırlıdır.",
    },
    "ANHYT": {
        "sector": "Sigorta & Finans",
        "fx_beta": 1.4,
        "rate_beta": 2.2,
        "oil_beta": -0.5,
        "fx_driver": "Döviz bazlı teknik rezervler ve finansal yatırımlar kurdan destek alır.",
        "rate_driver": "Yüksek TL faiz ortamı sigorta/finans yatırım gelirlerini güçlendirir.",
        "oil_driver": "Enerji maliyetlerine doğrudan duyarlılık düşüktür.",
    },
    "ANSGR": {
        "sector": "Sigorta & Finans",
        "fx_beta": 1.4,
        "rate_beta": 2.2,
        "oil_beta": -0.5,
        "fx_driver": "Döviz bazlı teknik rezervler ve finansal yatırımlar kurdan destek alır.",
        "rate_driver": "Yüksek TL faiz ortamı sigorta/finans yatırım gelirlerini güçlendirir.",
        "oil_driver": "Enerji maliyetlerine doğrudan duyarlılık düşüktür.",
    },
    "ASTOR": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "AYGAZ": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "BERA": {
        "sector": "Holding",
        "fx_beta": 3.5,
        "rate_beta": -2.0,
        "oil_beta": -0.4,
        "fx_driver": "İhracatçı iştirakler ve solo döviz pozisyonu kur kalkanı sağlar.",
        "rate_driver": "Finansal iştirakler ve iç talep faiz artışından etkilenir.",
        "oil_driver": "Sanayi iştiraklerinin enerji maliyetleri üzerinden sınırlı etki.",
    },
    "BINHO": {
        "sector": "Holding",
        "fx_beta": 3.5,
        "rate_beta": -2.0,
        "oil_beta": -0.4,
        "fx_driver": "İhracatçı iştirakler ve solo döviz pozisyonu kur kalkanı sağlar.",
        "rate_driver": "Finansal iştirakler ve iç talep faiz artışından etkilenir.",
        "oil_driver": "Sanayi iştiraklerinin enerji maliyetleri üzerinden sınırlı etki.",
    },
    "BRSAN": {
        "sector": "Demir-Çelik",
        "fx_beta": 4.2,
        "rate_beta": -2.8,
        "oil_beta": -2.2,
        "fx_driver": "Çelik ürün fiyatları küresel dolar paritesine endekslidir.",
        "rate_driver": "İnşaat ve altyapı finansman maliyetleri iç talebi etkiler.",
        "oil_driver": "Kok kömürü ve enerji maliyetleri marjları baskılar.",
    },
    "BRYAT": {
        "sector": "Holding",
        "fx_beta": 3.5,
        "rate_beta": -2.0,
        "oil_beta": -0.4,
        "fx_driver": "İhracatçı iştirakler ve solo döviz pozisyonu kur kalkanı sağlar.",
        "rate_driver": "Finansal iştirakler ve iç talep faiz artışından etkilenir.",
        "oil_driver": "Sanayi iştiraklerinin enerji maliyetleri üzerinden sınırlı etki.",
    },
    "BTCIM": {
        "sector": "Çimento & İnşaat Malzemeleri",
        "fx_beta": 2.4,
        "rate_beta": -3.6,
        "oil_beta": -2.6,
        "fx_driver": "İhracat gelirleri kur artışından pozitif katkı sağlar.",
        "rate_driver": "Konut ve altyapı kredi faizleri iç pazar talebini etkiler.",
        "oil_driver": "Fırın yakıtı ve enerji giderleri petrol/kömür fiyatlarına duyarlıdır.",
    },
    "CANTE": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "CCOLA": {
        "sector": "Gıda & İçecek",
        "fx_beta": 2.0,
        "rate_beta": -1.8,
        "oil_beta": -1.5,
        "fx_driver": "Yurt dışı operasyonlar ve ihracat kur etkisini dengeler.",
        "rate_driver": "Tüketici talebi ve işletme sermayesi faizden etkilenir.",
        "oil_driver": "Ambalaj ve dağıtım lojistik maliyetleri petrol fiyatlarına duyarlıdır.",
    },
    "CIMSA": {
        "sector": "Çimento & İnşaat Malzemeleri",
        "fx_beta": 2.4,
        "rate_beta": -3.6,
        "oil_beta": -2.6,
        "fx_driver": "İhracat gelirleri kur artışından pozitif katkı sağlar.",
        "rate_driver": "Konut ve altyapı kredi faizleri iç pazar talebini etkiler.",
        "oil_driver": "Fırın yakıtı ve enerji giderleri petrol/kömür fiyatlarına duyarlıdır.",
    },
    "CVKMD": {
        "sector": "Madencilik",
        "fx_beta": 5.8,
        "rate_beta": 1.6,
        "oil_beta": -1.4,
        "fx_driver": "Altın ve maden satışları doğrudan ons/dolar üzerinden fiyatlanır.",
        "rate_driver": "Güçlü nakit akışı yüksek faiz ortamında finansal gelir üretebilir.",
        "oil_driver": "Saha iş makinesi akaryakıt maliyetleri sınırlı etki yaratır.",
    },
    "CWENE": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "DOAS": {
        "sector": "Otomotiv",
        "fx_beta": 4.4,
        "rate_beta": -3.4,
        "oil_beta": -1.4,
        "fx_driver": "İhracat ağırlıklı üretim kur artışından pozitif beslenir.",
        "rate_driver": "Taşıt kredisi faizleri yurt içi otomotiv satışlarını yavaşlatır.",
        "oil_driver": "Lojistik ve tedarik zinciri maliyetleri üzerinden sınırlı baskı.",
    },
    "DOHOL": {
        "sector": "Holding",
        "fx_beta": 3.5,
        "rate_beta": -2.0,
        "oil_beta": -0.4,
        "fx_driver": "İhracatçı iştirakler ve solo döviz pozisyonu kur kalkanı sağlar.",
        "rate_driver": "Finansal iştirakler ve iç talep faiz artışından etkilenir.",
        "oil_driver": "Sanayi iştiraklerinin enerji maliyetleri üzerinden sınırlı etki.",
    },
    "ECILC": {
        "sector": "Sağlık & İlaç",
        "fx_beta": 1.2,
        "rate_beta": -1.6,
        "oil_beta": -0.6,
        "fx_driver": "Sağlık turizmi ve döviz bazlı fiyatlama kur riskini azaltır.",
        "rate_driver": "Defansif talep yapısı faiz duyarlılığını düşük tutar.",
        "oil_driver": "Enerji ve lojistik maliyetleri üzerinden sınırlı etki.",
    },
    "ECZYT": {
        "sector": "Sigorta & Finans",
        "fx_beta": 1.4,
        "rate_beta": 2.2,
        "oil_beta": -0.5,
        "fx_driver": "Döviz bazlı teknik rezervler ve finansal yatırımlar kurdan destek alır.",
        "rate_driver": "Yüksek TL faiz ortamı sigorta/finans yatırım gelirlerini güçlendirir.",
        "oil_driver": "Enerji maliyetlerine doğrudan duyarlılık düşüktür.",
    },
    "EGEEN": {
        "sector": "Otomotiv",
        "fx_beta": 4.4,
        "rate_beta": -3.4,
        "oil_beta": -1.4,
        "fx_driver": "İhracat ağırlıklı üretim kur artışından pozitif beslenir.",
        "rate_driver": "Taşıt kredisi faizleri yurt içi otomotiv satışlarını yavaşlatır.",
        "oil_driver": "Lojistik ve tedarik zinciri maliyetleri üzerinden sınırlı baskı.",
    },
    "EGGUB": {
        "sector": "Kimya & Petrokimya",
        "fx_beta": 3.2,
        "rate_beta": -3.0,
        "oil_beta": -3.2,
        "fx_driver": "Küresel dolar bazlı ürün fiyatlaması ciroyu destekler.",
        "rate_driver": "İşletme sermayesi ve yatırım kredileri faize duyarlıdır.",
        "oil_driver": "Nafta ve petrokimya hammaddeleri petrol fiyat artışından baskılanır.",
    },
    "ENERY": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "ENJSA": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "ENTRA": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "EUREN": {
        "sector": "Çimento & İnşaat Malzemeleri",
        "fx_beta": 2.4,
        "rate_beta": -3.6,
        "oil_beta": -2.6,
        "fx_driver": "İhracat gelirleri kur artışından pozitif katkı sağlar.",
        "rate_driver": "Konut ve altyapı kredi faizleri iç pazar talebini etkiler.",
        "oil_driver": "Fırın yakıtı ve enerji giderleri petrol/kömür fiyatlarına duyarlıdır.",
    },
    "FENER": {
        "sector": "Spor & Eğlence",
        "fx_beta": -2.2,
        "rate_beta": -3.5,
        "oil_beta": -0.4,
        "fx_driver": "Yabancı para cinsinden sözleşme giderleri kur artışında baskı oluşturur.",
        "rate_driver": "Yüksek finansal borçluluk faiz artışına duyarlıdır.",
        "oil_driver": "Enerji fiyatlarına doğrudan duyarlılık düşüktür.",
    },
    "GLRMK": {
        "sector": "İnşaat & Taahhüt",
        "fx_beta": 5.2,
        "rate_beta": -1.8,
        "oil_beta": 0.8,
        "fx_driver": "Yurt dışı müteahhitlik sözleşmeleri döviz bazlı gelir üretir.",
        "rate_driver": "Yurt içi proje finansman maliyetleri faizden etkilenir.",
        "oil_driver": "Enerji ihracatçısı bölgelerdeki altyapı yatırımlarını destekler.",
    },
    "GLYHO": {
        "sector": "Sigorta & Finans",
        "fx_beta": 1.4,
        "rate_beta": 2.2,
        "oil_beta": -0.5,
        "fx_driver": "Döviz bazlı teknik rezervler ve finansal yatırımlar kurdan destek alır.",
        "rate_driver": "Yüksek TL faiz ortamı sigorta/finans yatırım gelirlerini güçlendirir.",
        "oil_driver": "Enerji maliyetlerine doğrudan duyarlılık düşüktür.",
    },
    "GRSEL": {
        "sector": "Ulaştırma & Havacılık",
        "fx_beta": 4.2,
        "rate_beta": -1.4,
        "oil_beta": -4.4,
        "fx_driver": "Döviz bazlı bilet/navlun gelirleri kur artışından güçlenir.",
        "rate_driver": "Filo ve altyapı finansman giderleri faize sınırlı duyarlıdır.",
        "oil_driver": "Akaryakıt ve jet yakıtı giderleri petrol artışından doğrudan baskılanır.",
    },
    "GWIND": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "ISDMR": {
        "sector": "Demir-Çelik",
        "fx_beta": 4.2,
        "rate_beta": -2.8,
        "oil_beta": -2.2,
        "fx_driver": "Çelik ürün fiyatları küresel dolar paritesine endekslidir.",
        "rate_driver": "İnşaat ve altyapı finansman maliyetleri iç talebi etkiler.",
        "oil_driver": "Kok kömürü ve enerji maliyetleri marjları baskılar.",
    },
    "ISMEN": {
        "sector": "Sigorta & Finans",
        "fx_beta": 1.4,
        "rate_beta": 2.2,
        "oil_beta": -0.5,
        "fx_driver": "Döviz bazlı teknik rezervler ve finansal yatırımlar kurdan destek alır.",
        "rate_driver": "Yüksek TL faiz ortamı sigorta/finans yatırım gelirlerini güçlendirir.",
        "oil_driver": "Enerji maliyetlerine doğrudan duyarlılık düşüktür.",
    },
    "KARSN": {
        "sector": "Otomotiv",
        "fx_beta": 4.4,
        "rate_beta": -3.4,
        "oil_beta": -1.4,
        "fx_driver": "İhracat ağırlıklı üretim kur artışından pozitif beslenir.",
        "rate_driver": "Taşıt kredisi faizleri yurt içi otomotiv satışlarını yavaşlatır.",
        "oil_driver": "Lojistik ve tedarik zinciri maliyetleri üzerinden sınırlı baskı.",
    },
    "KATMR": {
        "sector": "Otomotiv",
        "fx_beta": 4.4,
        "rate_beta": -3.4,
        "oil_beta": -1.4,
        "fx_driver": "İhracat ağırlıklı üretim kur artışından pozitif beslenir.",
        "rate_driver": "Taşıt kredisi faizleri yurt içi otomotiv satışlarını yavaşlatır.",
        "oil_driver": "Lojistik ve tedarik zinciri maliyetleri üzerinden sınırlı baskı.",
    },
    "KCAER": {
        "sector": "Demir-Çelik",
        "fx_beta": 4.2,
        "rate_beta": -2.8,
        "oil_beta": -2.2,
        "fx_driver": "Çelik ürün fiyatları küresel dolar paritesine endekslidir.",
        "rate_driver": "İnşaat ve altyapı finansman maliyetleri iç talebi etkiler.",
        "oil_driver": "Kok kömürü ve enerji maliyetleri marjları baskılar.",
    },
    "KORDS": {
        "sector": "Kimya & Petrokimya",
        "fx_beta": 3.2,
        "rate_beta": -3.0,
        "oil_beta": -3.2,
        "fx_driver": "Küresel dolar bazlı ürün fiyatlaması ciroyu destekler.",
        "rate_driver": "İşletme sermayesi ve yatırım kredileri faize duyarlıdır.",
        "oil_driver": "Nafta ve petrokimya hammaddeleri petrol fiyat artışından baskılanır.",
    },
    "LMKDC": {
        "sector": "Çimento & İnşaat Malzemeleri",
        "fx_beta": 2.4,
        "rate_beta": -3.6,
        "oil_beta": -2.6,
        "fx_driver": "İhracat gelirleri kur artışından pozitif katkı sağlar.",
        "rate_driver": "Konut ve altyapı kredi faizleri iç pazar talebini etkiler.",
        "oil_driver": "Fırın yakıtı ve enerji giderleri petrol/kömür fiyatlarına duyarlıdır.",
    },
    "MAVI": {
        "sector": "Tekstil & Giyim",
        "fx_beta": 1.8,
        "rate_beta": -2.6,
        "oil_beta": -1.0,
        "fx_driver": "Yurt dışı mağaza ve ihracat gelirleri kur etkisini dengeler.",
        "rate_driver": "Perakende tüketici kredisi ve kart faizleri iç talebi etkiler.",
        "oil_driver": "Lojistik ve tedarik maliyetleri üzerinden sınırlı etki.",
    },
    "MGROS": {
        "sector": "Perakende",
        "fx_beta": -1.4,
        "rate_beta": -1.6,
        "oil_beta": -1.2,
        "fx_driver": "İthal tedarik maliyetleri kur artışında marj baskısı yaratabilir.",
        "rate_driver": "Yüksek faiz ortamında tüketici harcamaları temkinli seyreder.",
        "oil_driver": "Mağaza lojistik ve soğutma giderleri enerji fiyatlarına duyarlıdır.",
    },
    "MPARK": {
        "sector": "Sağlık & İlaç",
        "fx_beta": 1.2,
        "rate_beta": -1.6,
        "oil_beta": -0.6,
        "fx_driver": "Sağlık turizmi ve döviz bazlı fiyatlama kur riskini azaltır.",
        "rate_driver": "Defansif talep yapısı faiz duyarlılığını düşük tutar.",
        "oil_driver": "Enerji ve lojistik maliyetleri üzerinden sınırlı etki.",
    },
    "OBAMS": {
        "sector": "Gıda & İçecek",
        "fx_beta": 2.0,
        "rate_beta": -1.8,
        "oil_beta": -1.5,
        "fx_driver": "Yurt dışı operasyonlar ve ihracat kur etkisini dengeler.",
        "rate_driver": "Tüketici talebi ve işletme sermayesi faizden etkilenir.",
        "oil_driver": "Ambalaj ve dağıtım lojistik maliyetleri petrol fiyatlarına duyarlıdır.",
    },
    "ODAS": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "OTKAR": {
        "sector": "Otomotiv",
        "fx_beta": 4.4,
        "rate_beta": -3.4,
        "oil_beta": -1.4,
        "fx_driver": "İhracat ağırlıklı üretim kur artışından pozitif beslenir.",
        "rate_driver": "Taşıt kredisi faizleri yurt içi otomotiv satışlarını yavaşlatır.",
        "oil_driver": "Lojistik ve tedarik zinciri maliyetleri üzerinden sınırlı baskı.",
    },
    "OYAKC": {
        "sector": "Çimento & İnşaat Malzemeleri",
        "fx_beta": 2.4,
        "rate_beta": -3.6,
        "oil_beta": -2.6,
        "fx_driver": "İhracat gelirleri kur artışından pozitif katkı sağlar.",
        "rate_driver": "Konut ve altyapı kredi faizleri iç pazar talebini etkiler.",
        "oil_driver": "Fırın yakıtı ve enerji giderleri petrol/kömür fiyatlarına duyarlıdır.",
    },
    "PAHOL": {
        "sector": "Holding",
        "fx_beta": 3.5,
        "rate_beta": -2.0,
        "oil_beta": -0.4,
        "fx_driver": "İhracatçı iştirakler ve solo döviz pozisyonu kur kalkanı sağlar.",
        "rate_driver": "Finansal iştirakler ve iç talep faiz artışından etkilenir.",
        "oil_driver": "Sanayi iştiraklerinin enerji maliyetleri üzerinden sınırlı etki.",
    },
    "RGYAS": {
        "sector": "Gayrimenkul",
        "fx_beta": 1.0,
        "rate_beta": -5.2,
        "oil_beta": -0.8,
        "fx_driver": "Portföy ekspertiz değerleri orta vadede enflasyonla artar.",
        "rate_driver": "Yüksek konut kredisi faizleri gayrimenkul talebini belirgin baskılar.",
        "oil_driver": "İnşaat girdi ve nakliye maliyetleri üzerinden sınırlı etki.",
    },
    "RYSAS": {
        "sector": "Ulaştırma & Havacılık",
        "fx_beta": 4.2,
        "rate_beta": -1.4,
        "oil_beta": -4.4,
        "fx_driver": "Döviz bazlı bilet/navlun gelirleri kur artışından güçlenir.",
        "rate_driver": "Filo ve altyapı finansman giderleri faize sınırlı duyarlıdır.",
        "oil_driver": "Akaryakıt ve jet yakıtı giderleri petrol artışından doğrudan baskılanır.",
    },
    "SNGYO": {
        "sector": "Gayrimenkul",
        "fx_beta": 1.0,
        "rate_beta": -5.2,
        "oil_beta": -0.8,
        "fx_driver": "Portföy ekspertiz değerleri orta vadede enflasyonla artar.",
        "rate_driver": "Yüksek konut kredisi faizleri gayrimenkul talebini belirgin baskılar.",
        "oil_driver": "İnşaat girdi ve nakliye maliyetleri üzerinden sınırlı etki.",
    },
    "SOKM": {
        "sector": "Perakende",
        "fx_beta": -1.4,
        "rate_beta": -1.6,
        "oil_beta": -1.2,
        "fx_driver": "İthal tedarik maliyetleri kur artışında marj baskısı yaratabilir.",
        "rate_driver": "Yüksek faiz ortamında tüketici harcamaları temkinli seyreder.",
        "oil_driver": "Mağaza lojistik ve soğutma giderleri enerji fiyatlarına duyarlıdır.",
    },
    "TABGD": {
        "sector": "Gıda & İçecek",
        "fx_beta": 2.0,
        "rate_beta": -1.8,
        "oil_beta": -1.5,
        "fx_driver": "Yurt dışı operasyonlar ve ihracat kur etkisini dengeler.",
        "rate_driver": "Tüketici talebi ve işletme sermayesi faizden etkilenir.",
        "oil_driver": "Ambalaj ve dağıtım lojistik maliyetleri petrol fiyatlarına duyarlıdır.",
    },
    "TAVHL": {
        "sector": "Ulaştırma & Havacılık",
        "fx_beta": 4.2,
        "rate_beta": -1.4,
        "oil_beta": -4.4,
        "fx_driver": "Döviz bazlı bilet/navlun gelirleri kur artışından güçlenir.",
        "rate_driver": "Filo ve altyapı finansman giderleri faize sınırlı duyarlıdır.",
        "oil_driver": "Akaryakıt ve jet yakıtı giderleri petrol artışından doğrudan baskılanır.",
    },
    "TCKRC": {
        "sector": "Cam & Sanayi",
        "fx_beta": 3.4,
        "rate_beta": -2.4,
        "oil_beta": -2.4,
        "fx_driver": "İhracat ve yurt dışı tesis gelirleri kur kalkanı sağlar.",
        "rate_driver": "Sanayi yatırım finansmanı faizden etkilenir.",
        "oil_driver": "Doğalgaz ve enerji giderleri marjları etkiler.",
    },
    "TRALT": {
        "sector": "Altın Madenciliği",
        "fx_beta": 6.2,
        "rate_beta": 2.4,
        "oil_beta": -1.2,
        "fx_driver": "Ons altın ve USD/TRY yükselişi ciroya birebir pozitif yansır.",
        "rate_driver": "Sıfır finansal borç ve yüksek nakit varlığıyla faizden net kâr yazar.",
        "oil_driver": "Madencilik iş makinesi akaryakıt maliyetlerini sınırlı etkiler.",
    },
    "TRENJ": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
    "TRGYO": {
        "sector": "Gayrimenkul",
        "fx_beta": 1.0,
        "rate_beta": -5.2,
        "oil_beta": -0.8,
        "fx_driver": "Portföy ekspertiz değerleri orta vadede enflasyonla artar.",
        "rate_driver": "Yüksek konut kredisi faizleri gayrimenkul talebini belirgin baskılar.",
        "oil_driver": "İnşaat girdi ve nakliye maliyetleri üzerinden sınırlı etki.",
    },
    "TRMET": {
        "sector": "Madencilik",
        "fx_beta": 5.8,
        "rate_beta": 1.8,
        "oil_beta": -1.4,
        "fx_driver": "Altın ve metal satışları tamamen ons/dolar kuru üzerinden fiyatlanır.",
        "rate_driver": "Güçlü solo nakit bilançosu yüksek TL faizinden mevduat geliri üretir.",
        "oil_driver": "Açık ocak ve tesis enerji/mazot giderleri üzerinden sınırlı maliyet artışı.",
    },
    "TTRAK": {
        "sector": "Otomotiv",
        "fx_beta": 4.4,
        "rate_beta": -3.4,
        "oil_beta": -1.4,
        "fx_driver": "İhracat ağırlıklı üretim kur artışından pozitif beslenir.",
        "rate_driver": "Taşıt kredisi faizleri yurt içi otomotiv satışlarını yavaşlatır.",
        "oil_driver": "Lojistik ve tedarik zinciri maliyetleri üzerinden sınırlı baskı.",
    },
    "TUKAS": {
        "sector": "Gıda & İçecek",
        "fx_beta": 2.0,
        "rate_beta": -1.8,
        "oil_beta": -1.5,
        "fx_driver": "Yurt dışı operasyonlar ve ihracat kur etkisini dengeler.",
        "rate_driver": "Tüketici talebi ve işletme sermayesi faizden etkilenir.",
        "oil_driver": "Ambalaj ve dağıtım lojistik maliyetleri petrol fiyatlarına duyarlıdır.",
    },
    "TURSG": {
        "sector": "Sigorta & Finans",
        "fx_beta": 1.4,
        "rate_beta": 2.2,
        "oil_beta": -0.5,
        "fx_driver": "Döviz bazlı teknik rezervler ve finansal yatırımlar kurdan destek alır.",
        "rate_driver": "Yüksek TL faiz ortamı sigorta/finans yatırım gelirlerini güçlendirir.",
        "oil_driver": "Enerji maliyetlerine doğrudan duyarlılık düşüktür.",
    },
    "ULKER": {
        "sector": "Gıda & İçecek",
        "fx_beta": 2.0,
        "rate_beta": -1.8,
        "oil_beta": -1.5,
        "fx_driver": "Yurt dışı operasyonlar ve ihracat kur etkisini dengeler.",
        "rate_driver": "Tüketici talebi ve işletme sermayesi faizden etkilenir.",
        "oil_driver": "Ambalaj ve dağıtım lojistik maliyetleri petrol fiyatlarına duyarlıdır.",
    },
    "VAKBN": {
        "sector": "Bankacılık",
        "fx_beta": 0.6,
        "rate_beta": -3.8,
        "oil_beta": -1.0,
        "fx_driver": "Döviz pozisyonu regülasyonlarla dengelenmektedir.",
        "rate_driver": "Politika faizi artışı kısa vadede kredi-mevduat makasını baskılar.",
        "oil_driver": "Makro enflasyon beklentileri üzerinden dolaylı etki.",
    },
    "VESTL": {
        "sector": "Dayanıklı Tüketim",
        "fx_beta": 3.8,
        "rate_beta": -3.4,
        "oil_beta": -1.6,
        "fx_driver": "Avrupa ve küresel ihracat gelirleri kur artışından beslenir.",
        "rate_driver": "Taksit ve kredi maliyetleri yurt içi talebi baskılar.",
        "oil_driver": "Plastik hammadde ve lojistik maliyetleri artar.",
    },
    "ZOREN": {
        "sector": "Enerji & Elektrik",
        "fx_beta": 2.6,
        "rate_beta": -2.8,
        "oil_beta": 1.4,
        "fx_driver": "YEKDEM ve döviz endeksli enerji tarifeleri kur artışını kısmen yansıtır.",
        "rate_driver": "Yüksek yatırım borçlanması faiz artışına duyarlıdır.",
        "oil_driver": "Enerji ve emtia fiyatlarındaki artış marjları destekleyebilir.",
    },
}

DEFAULT_MACRO_PROFILE: dict[str, Any] = {
    "sector": "Genel BIST Sanayi/Hizmet",
    "fx_beta": 2.0,
    "rate_beta": -2.0,
    "oil_beta": -1.2,
    "fx_driver": "İhracat potansiyeli ve döviz pozisyonuna bağlı olarak kârlılık etkilenir.",
    "rate_driver": "Yüksek faizler finansman maliyetini artırır ve iç talebi sınırlandırır.",
    "oil_driver": "Akaryakıt ve lojistik maliyetleri operasyonel kârı etkiler.",
}

DEFAULT_DIVIDEND_PROFILES: dict[str, dict[str, float | int]] = {
    "TUPRS": {
        "yield_pct": 10.5,
        "payout_pct": 82.0,
        "fcf_margin_pct": 14.2,
        "consecutive_years": 8,
    },
    "FROTO": {
        "yield_pct": 7.2,
        "payout_pct": 75.0,
        "fcf_margin_pct": 12.0,
        "consecutive_years": 10,
    },
    "TTRAK": {
        "yield_pct": 8.8,
        "payout_pct": 85.0,
        "fcf_margin_pct": 15.5,
        "consecutive_years": 9,
    },
    "EREGL": {
        "yield_pct": 5.4,
        "payout_pct": 65.0,
        "fcf_margin_pct": 8.0,
        "consecutive_years": 6,
    },
    "AKBNK": {
        "yield_pct": 3.8,
        "payout_pct": 20.0,
        "fcf_margin_pct": 18.0,
        "consecutive_years": 5,
    },
    "GARAN": {
        "yield_pct": 4.1,
        "payout_pct": 22.0,
        "fcf_margin_pct": 19.5,
        "consecutive_years": 4,
    },
    "BIMAS": {
        "yield_pct": 4.5,
        "payout_pct": 60.0,
        "fcf_margin_pct": 7.5,
        "consecutive_years": 7,
    },
    "THYAO": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 16.5,
        "consecutive_years": 0,
    },
    "PGSUS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 14.0,
        "consecutive_years": 0,
    },
    "ASELS": {
        "yield_pct": 1.5,
        "payout_pct": 25.0,
        "fcf_margin_pct": 6.5,
        "consecutive_years": 5,
    },
    "ARCLK": {
        "yield_pct": 2.8,
        "payout_pct": 35.0,
        "fcf_margin_pct": 5.2,
        "consecutive_years": 4,
    },
    "EKGYO": {
        "yield_pct": 3.4,
        "payout_pct": 40.0,
        "fcf_margin_pct": 8.4,
        "consecutive_years": 4,
    },
    "ENKAI": {
        "yield_pct": 4.8,
        "payout_pct": 55.0,
        "fcf_margin_pct": 17.5,
        "consecutive_years": 9,
    },
    "GUBRF": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 7.8,
        "consecutive_years": 0,
    },
    "HALKB": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.2,
        "consecutive_years": 0,
    },
    "HEKTS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -4.5,
        "consecutive_years": 0,
    },
    "ISCTR": {
        "yield_pct": 3.6,
        "payout_pct": 20.0,
        "fcf_margin_pct": 17.2,
        "consecutive_years": 5,
    },
    "KCHOL": {
        "yield_pct": 4.2,
        "payout_pct": 28.0,
        "fcf_margin_pct": 13.8,
        "consecutive_years": 8,
    },
    "KOZAA": {
        "yield_pct": 1.8,
        "payout_pct": 22.0,
        "fcf_margin_pct": 19.0,
        "consecutive_years": 2,
    },
    "KOZAL": {
        "yield_pct": 4.4,
        "payout_pct": 45.0,
        "fcf_margin_pct": 24.5,
        "consecutive_years": 3,
    },
    "KRDMD": {
        "yield_pct": 2.4,
        "payout_pct": 30.0,
        "fcf_margin_pct": 6.2,
        "consecutive_years": 3,
    },
    "PETKM": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 4.2,
        "consecutive_years": 0,
    },
    "SAHOL": {
        "yield_pct": 4.6,
        "payout_pct": 30.0,
        "fcf_margin_pct": 14.4,
        "consecutive_years": 7,
    },
    "SASA": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 3.5,
        "consecutive_years": 0,
    },
    "SISE": {
        "yield_pct": 2.9,
        "payout_pct": 32.0,
        "fcf_margin_pct": 7.8,
        "consecutive_years": 8,
    },
    "TCELL": {
        "yield_pct": 5.2,
        "payout_pct": 50.0,
        "fcf_margin_pct": 15.2,
        "consecutive_years": 7,
    },
    "TKFEN": {
        "yield_pct": 2.2,
        "payout_pct": 30.0,
        "fcf_margin_pct": 5.8,
        "consecutive_years": 3,
    },
    "TOASO": {
        "yield_pct": 8.4,
        "payout_pct": 80.0,
        "fcf_margin_pct": 13.4,
        "consecutive_years": 10,
    },
    "TSKB": {
        "yield_pct": 1.9,
        "payout_pct": 15.0,
        "fcf_margin_pct": 21.0,
        "consecutive_years": 3,
    },
    "TTKOM": {
        "yield_pct": 3.1,
        "payout_pct": 40.0,
        "fcf_margin_pct": 11.4,
        "consecutive_years": 4,
    },
    "YKBNK": {
        "yield_pct": 3.5,
        "payout_pct": 20.0,
        "fcf_margin_pct": 17.8,
        "consecutive_years": 4,
    },
    "AEFES": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 4.1,
        "consecutive_years": 0,
    },
    "AGHOL": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 2.0,
        "consecutive_years": 0,
    },
    "AHGAZ": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 35.3,
        "consecutive_years": 0,
    },
    "AKCNS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 6.9,
        "consecutive_years": 0,
    },
    "AKFYE": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 27.9,
        "consecutive_years": 0,
    },
    "AKSA": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 12.2,
        "consecutive_years": 0,
    },
    "AKSEN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -22.1,
        "consecutive_years": 0,
    },
    "ALARK": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 19.8,
        "consecutive_years": 0,
    },
    "ALBRK": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -25.0,
        "consecutive_years": 0,
    },
    "ALTNY": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -7.0,
        "consecutive_years": 0,
    },
    "ANHYT": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 25.7,
        "consecutive_years": 0,
    },
    "ANSGR": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 28.8,
        "consecutive_years": 0,
    },
    "ASTOR": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -11.9,
        "consecutive_years": 0,
    },
    "AYGAZ": {
        "yield_pct": 0.0,
        "payout_pct": 27.2,
        "fcf_margin_pct": 3.4,
        "consecutive_years": 0,
    },
    "BERA": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 6.5,
        "consecutive_years": 0,
    },
    "BINHO": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 6.5,
        "consecutive_years": 0,
    },
    "BRSAN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.0,
        "consecutive_years": 0,
    },
    "BRYAT": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -1.7,
        "consecutive_years": 0,
    },
    "BTCIM": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 4.9,
        "consecutive_years": 0,
    },
    "CANTE": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -24.8,
        "consecutive_years": 0,
    },
    "CCOLA": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 8.8,
        "consecutive_years": 0,
    },
    "CIMSA": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -3.7,
        "consecutive_years": 0,
    },
    "CVKMD": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -3.5,
        "consecutive_years": 0,
    },
    "CWENE": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -19.3,
        "consecutive_years": 0,
    },
    "DOAS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -0.1,
        "consecutive_years": 0,
    },
    "DOHOL": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -0.4,
        "consecutive_years": 0,
    },
    "ECILC": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -1.6,
        "consecutive_years": 0,
    },
    "ECZYT": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 40.0,
        "consecutive_years": 0,
    },
    "EGEEN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.0,
        "consecutive_years": 0,
    },
    "EGGUB": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 24.9,
        "consecutive_years": 0,
    },
    "ENERY": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 7.1,
        "consecutive_years": 0,
    },
    "ENJSA": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 5.8,
        "consecutive_years": 0,
    },
    "ENTRA": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 36.0,
        "consecutive_years": 0,
    },
    "EUREN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 4.2,
        "consecutive_years": 0,
    },
    "FENER": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 2.7,
        "consecutive_years": 0,
    },
    "GLRMK": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -10.4,
        "consecutive_years": 0,
    },
    "GLYHO": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 1.7,
        "consecutive_years": 0,
    },
    "GRSEL": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.5,
        "consecutive_years": 0,
    },
    "GWIND": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -12.1,
        "consecutive_years": 0,
    },
    "ISDMR": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 7.1,
        "consecutive_years": 0,
    },
    "ISMEN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 0.3,
        "consecutive_years": 0,
    },
    "KARSN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.1,
        "consecutive_years": 0,
    },
    "KATMR": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -25.0,
        "consecutive_years": 0,
    },
    "KCAER": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 8.0,
        "consecutive_years": 0,
    },
    "KORDS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 4.7,
        "consecutive_years": 0,
    },
    "LMKDC": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 6.4,
        "consecutive_years": 0,
    },
    "MAVI": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 14.6,
        "consecutive_years": 0,
    },
    "MGROS": {
        "yield_pct": 0.0,
        "payout_pct": 35.6,
        "fcf_margin_pct": 4.8,
        "consecutive_years": 0,
    },
    "MPARK": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.5,
        "consecutive_years": 0,
    },
    "OBAMS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 0.3,
        "consecutive_years": 0,
    },
    "ODAS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 6.5,
        "consecutive_years": 0,
    },
    "OTKAR": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -25.0,
        "consecutive_years": 0,
    },
    "OYAKC": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.4,
        "consecutive_years": 0,
    },
    "PAHOL": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -25.0,
        "consecutive_years": 0,
    },
    "RGYAS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 35.5,
        "consecutive_years": 0,
    },
    "RYSAS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 40.0,
        "consecutive_years": 0,
    },
    "SNGYO": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 9.2,
        "consecutive_years": 0,
    },
    "SOKM": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 5.3,
        "consecutive_years": 0,
    },
    "TABGD": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 11.8,
        "consecutive_years": 0,
    },
    "TAVHL": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 10.3,
        "consecutive_years": 0,
    },
    "TCKRC": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -3.5,
        "consecutive_years": 0,
    },
    "TRALT": {
        "yield_pct": 4.4,
        "payout_pct": 45.0,
        "fcf_margin_pct": 24.5,
        "consecutive_years": 3,
    },
    "TRENJ": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 11.4,
        "consecutive_years": 0,
    },
    "TRGYO": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 40.0,
        "consecutive_years": 0,
    },
    "TRMET": {
        "yield_pct": 1.8,
        "payout_pct": 22.0,
        "fcf_margin_pct": 19.0,
        "consecutive_years": 2,
    },
    "TUKAS": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -7.1,
        "consecutive_years": 0,
    },
    "TURSG": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 33.0,
        "consecutive_years": 0,
    },
    "ULKER": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 5.2,
        "consecutive_years": 0,
    },
    "VAKBN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": 5.5,
        "consecutive_years": 0,
    },
    "VESTL": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -25.0,
        "consecutive_years": 0,
    },
    "ZOREN": {
        "yield_pct": 0.0,
        "payout_pct": 0.0,
        "fcf_margin_pct": -15.4,
        "consecutive_years": 0,
    },
}

DEFAULT_DUPONT_PROFILES: dict[str, dict[str, float]] = {
    "THYAO": {"npm": 16.4, "at": 0.78, "em": 2.35, "roe": 30.1, "roa": 12.8},
    "PGSUS": {"npm": 14.2, "at": 0.72, "em": 2.60, "roe": 26.6, "roa": 10.2},
    "TUPRS": {"npm": 9.8, "at": 1.45, "em": 1.85, "roe": 26.3, "roa": 14.2},
    "FROTO": {"npm": 11.2, "at": 1.38, "em": 2.25, "roe": 34.8, "roa": 15.5},
    "EREGL": {"npm": 6.5, "at": 0.65, "em": 1.75, "roe": 7.4, "roa": 4.2},
    "ASELS": {"npm": 18.5, "at": 0.62, "em": 1.90, "roe": 21.8, "roa": 11.5},
    "BIMAS": {"npm": 5.2, "at": 2.40, "em": 2.10, "roe": 26.2, "roa": 12.5},
    "SISE": {"npm": 8.4, "at": 0.68, "em": 1.95, "roe": 11.1, "roa": 5.7},
    "AKBNK": {"npm": 24.5, "at": 0.12, "em": 8.50, "roe": 25.0, "roa": 2.9},
    "GARAN": {"npm": 26.0, "at": 0.13, "em": 8.20, "roe": 27.7, "roa": 3.4},
    "ARCLK": {"npm": 4.6, "at": 1.15, "em": 3.10, "roe": 16.4, "roa": 5.3},
    "EKGYO": {"npm": 19.2, "at": 0.42, "em": 2.15, "roe": 17.3, "roa": 8.1},
    "ENKAI": {"npm": 21.5, "at": 0.48, "em": 1.45, "roe": 15.0, "roa": 10.3},
    "GUBRF": {"npm": 9.4, "at": 0.88, "em": 2.10, "roe": 17.4, "roa": 8.3},
    "HALKB": {"npm": 11.8, "at": 0.10, "em": 10.50, "roe": 12.4, "roa": 1.2},
    "HEKTS": {"npm": -6.2, "at": 0.45, "em": 2.95, "roe": -8.2, "roa": -2.8},
    "ISCTR": {"npm": 22.8, "at": 0.12, "em": 8.60, "roe": 23.5, "roa": 2.7},
    "KCHOL": {"npm": 11.6, "at": 0.74, "em": 2.85, "roe": 24.5, "roa": 8.6},
    "KOZAA": {"npm": 24.0, "at": 0.56, "em": 1.42, "roe": 19.1, "roa": 13.4},
    "KOZAL": {"npm": 31.5, "at": 0.54, "em": 1.28, "roe": 21.8, "roa": 17.0},
    "KRDMD": {"npm": 5.8, "at": 0.72, "em": 1.85, "roe": 7.7, "roa": 4.2},
    "PETKM": {"npm": 3.9, "at": 0.82, "em": 2.30, "roe": 7.4, "roa": 3.2},
    "SAHOL": {"npm": 12.4, "at": 0.65, "em": 2.95, "roe": 23.8, "roa": 8.1},
    "SASA": {"npm": 10.8, "at": 0.58, "em": 2.75, "roe": 17.2, "roa": 6.3},
    "TCELL": {"npm": 15.6, "at": 0.76, "em": 2.25, "roe": 26.7, "roa": 11.9},
    "TKFEN": {"npm": 4.8, "at": 0.92, "em": 2.40, "roe": 10.6, "roa": 4.4},
    "TOASO": {"npm": 10.4, "at": 1.32, "em": 2.15, "roe": 29.5, "roa": 13.7},
    "TSKB": {"npm": 32.0, "at": 0.11, "em": 8.10, "roe": 28.5, "roa": 3.5},
    "TTKOM": {"npm": 11.2, "at": 0.74, "em": 2.45, "roe": 20.3, "roa": 8.3},
    "YKBNK": {"npm": 23.6, "at": 0.12, "em": 8.80, "roe": 24.9, "roa": 2.8},
    "AEFES": {"npm": 3.0, "at": 0.63, "em": 1.71, "roe": 7.2, "roa": 1.9},
    "AGHOL": {"npm": 0.4, "at": 0.75, "em": 2.24, "roe": 2.8, "roa": 0.5},
    "AHGAZ": {"npm": 6.0, "at": 0.4, "em": 1.15, "roe": 10.1, "roa": 2.4},
    "AKCNS": {"npm": 3.2, "at": 0.78, "em": 1.15, "roe": 3.5, "roa": 2.5},
    "AKFYE": {"npm": 38.5, "at": 0.1, "em": 1.17, "roe": 4.2, "roa": 3.2},
    "AKSA": {"npm": 8.9, "at": 0.58, "em": 1.75, "roe": 11.0, "roa": 5.2},
    "AKSEN": {"npm": 8.8, "at": 0.31, "em": 2.05, "roe": 6.2, "roa": 2.7},
    "ALARK": {"npm": 60.0, "at": 0.1, "em": 1.44, "roe": 8.5, "roa": 4.8},
    "ALBRK": {"npm": 26.9, "at": 0.1, "em": 5.18, "roe": 33.3, "roa": 1.9},
    "ALTNY": {"npm": 0.9, "at": 0.33, "em": 1.48, "roe": 0.6, "roa": 0.3},
    "ANHYT": {"npm": 20.9, "at": 0.1, "em": 1.15, "roe": 57.5, "roa": 1.8},
    "ANSGR": {"npm": 16.4, "at": 0.73, "em": 1.15, "roe": 43.0, "roa": 12.0},
    "ASTOR": {"npm": 9.4, "at": 0.76, "em": 1.21, "roe": 12.1, "roa": 7.1},
    "AYGAZ": {"npm": 12.9, "at": 1.13, "em": 1.15, "roe": 17.7, "roa": 14.6},
    "BERA": {"npm": -1.9, "at": 0.47, "em": 1.15, "roe": -1.3, "roa": -0.9},
    "BINHO": {"npm": 9.2, "at": 2.17, "em": 1.15, "roe": -29.6, "roa": -20.0},
    "BRSAN": {"npm": 3.9, "at": 1.03, "em": 1.35, "roe": 8.6, "roa": 4.0},
    "BRYAT": {"npm": 60.0, "at": 0.2, "em": 1.15, "roe": 12.7, "roa": 11.9},
    "BTCIM": {"npm": -3.3, "at": 0.42, "em": 1.24, "roe": -2.3, "roa": -1.4},
    "CANTE": {"npm": -30.7, "at": 0.22, "em": 1.15, "roe": -7.7, "roa": -6.8},
    "CCOLA": {"npm": 9.3, "at": 1.03, "em": 1.51, "roe": 23.8, "roa": 9.6},
    "CIMSA": {"npm": 8.6, "at": 0.55, "em": 1.82, "roe": 12.3, "roa": 4.7},
    "CVKMD": {"npm": 25.9, "at": 0.23, "em": 1.31, "roe": 13.7, "roa": 5.9},
    "CWENE": {"npm": 15.3, "at": 0.58, "em": 1.56, "roe": 20.2, "roa": 8.8},
    "DOAS": {"npm": -0.0, "at": 0.75, "em": 1.43, "roe": -0.0, "roa": -0.0},
    "DOHOL": {"npm": 7.3, "at": 0.52, "em": 1.46, "roe": 8.6, "roa": 3.8},
    "ECILC": {"npm": -26.2, "at": 0.13, "em": 1.15, "roe": -4.2, "roa": -3.4},
    "ECZYT": {"npm": -35.0, "at": 0.1, "em": 1.15, "roe": -3.2, "roa": -3.1},
    "EGEEN": {"npm": -5.5, "at": 0.44, "em": 1.17, "roe": -3.0, "roa": -2.4},
    "EGGUB": {"npm": 17.6, "at": 0.37, "em": 1.15, "roe": 8.2, "roa": 6.6},
    "ENERY": {"npm": 13.4, "at": 0.39, "em": 1.15, "roe": 9.9, "roa": 5.2},
    "ENJSA": {"npm": 2.5, "at": 1.04, "em": 1.86, "roe": 6.4, "roa": 2.6},
    "ENTRA": {"npm": -35.0, "at": 0.1, "em": 1.27, "roe": -3.5, "roa": -2.5},
    "EUREN": {"npm": -2.4, "at": 0.58, "em": 1.15, "roe": -1.9, "roa": -1.4},
    "FENER": {"npm": -19.7, "at": 0.5, "em": 1.75, "roe": -40.0, "roa": -9.9},
    "GLRMK": {"npm": 5.2, "at": 0.77, "em": 1.7, "roe": 12.4, "roa": 4.0},
    "GLYHO": {"npm": 18.7, "at": 0.3, "em": 5.73, "roe": 42.3, "roa": 5.7},
    "GRSEL": {"npm": 26.6, "at": 0.89, "em": 1.15, "roe": 30.8, "roa": 23.7},
    "GWIND": {"npm": 60.0, "at": 0.17, "em": 1.17, "roe": 13.4, "roa": 10.0},
    "ISDMR": {"npm": 10.1, "at": 0.57, "em": 1.22, "roe": 9.0, "roa": 5.8},
    "ISMEN": {"npm": 0.4, "at": 0.75, "em": 2.11, "roe": 21.4, "roa": 5.2},
    "KARSN": {"npm": 1.4, "at": 1.0, "em": 1.94, "roe": 3.9, "roa": 1.4},
    "KATMR": {"npm": 15.2, "at": 0.16, "em": 1.25, "roe": 3.6, "roa": 2.4},
    "KCAER": {"npm": 3.3, "at": 0.88, "em": 1.56, "roe": 6.3, "roa": 2.9},
    "KORDS": {"npm": 0.4, "at": 0.75, "em": 1.93, "roe": 0.9, "roa": 0.3},
    "LMKDC": {"npm": 17.7, "at": 0.9, "em": 1.15, "roe": 19.9, "roa": 15.9},
    "MAVI": {"npm": 3.2, "at": 1.81, "em": 1.41, "roe": 11.7, "roa": 5.8},
    "MGROS": {"npm": 1.1, "at": 2.18, "em": 1.39, "roe": 6.2, "roa": 2.4},
    "MPARK": {"npm": 10.0, "at": 0.74, "em": 1.63, "roe": 17.6, "roa": 7.4},
    "OBAMS": {"npm": -7.3, "at": 1.66, "em": 1.15, "roe": -14.4, "roa": -12.1},
    "ODAS": {"npm": -3.0, "at": 0.23, "em": 1.15, "roe": -1.8, "roa": -0.7},
    "OTKAR": {"npm": -13.3, "at": 0.79, "em": 11.0, "roe": -40.0, "roa": -10.5},
    "OYAKC": {"npm": 11.1, "at": 0.67, "em": 1.15, "roe": 9.3, "roa": 7.4},
    "PAHOL": {"npm": -35.0, "at": 0.1, "em": 1.15, "roe": -0.7, "roa": -0.6},
    "RGYAS": {"npm": 60.0, "at": 0.17, "em": 1.21, "roe": 14.7, "roa": 10.3},
    "RYSAS": {"npm": 22.4, "at": 0.29, "em": 1.57, "roe": 12.8, "roa": 6.6},
    "SNGYO": {"npm": 8.3, "at": 0.12, "em": 1.15, "roe": 1.7, "roa": 1.0},
    "SOKM": {"npm": -0.5, "at": 0.75, "em": 1.44, "roe": -4.4, "roa": -1.5},
    "TABGD": {"npm": 4.2, "at": 1.45, "em": 1.3, "roe": 9.9, "roa": 6.1},
    "TAVHL": {"npm": 8.6, "at": 0.36, "em": 2.33, "roe": 9.6, "roa": 3.1},
    "TCKRC": {"npm": 34.7, "at": 0.8, "em": 1.17, "roe": 38.7, "roa": 27.8},
    "TRALT": {"npm": 31.5, "at": 0.54, "em": 1.28, "roe": 21.8, "roa": 17.0},
    "TRENJ": {"npm": 6.6, "at": 0.44, "em": 1.15, "roe": 12.0, "roa": 2.9},
    "TRGYO": {"npm": 48.8, "at": 0.12, "em": 1.15, "roe": 7.1, "roa": 5.7},
    "TRMET": {"npm": 24.0, "at": 0.56, "em": 1.42, "roe": 19.1, "roa": 13.4},
    "TTRAK": {"npm": -2.3, "at": 1.17, "em": 1.66, "roe": -6.2, "roa": -2.7},
    "TUKAS": {"npm": -22.0, "at": 0.37, "em": 1.42, "roe": -12.9, "roa": -8.2},
    "TURSG": {"npm": 12.6, "at": 0.63, "em": 1.35, "roe": 27.9, "roa": 7.9},
    "ULKER": {"npm": 2.2, "at": 0.86, "em": 2.25, "roe": 5.8, "roa": 1.9},
    "VAKBN": {"npm": 22.1, "at": 0.1, "em": 5.8, "roe": 24.8, "roa": 1.4},
    "VESTL": {"npm": -27.2, "at": 0.48, "em": 8.7, "roe": -40.0, "roa": -13.1},
    "ZOREN": {"npm": -35.0, "at": 0.35, "em": 1.99, "roe": -26.1, "roa": -12.1},
}

DEFAULT_FCF_PROFILES: dict[str, float] = {
    "THYAO": 48500.0,
    "KCHOL": 42000.0,
    "TUPRS": 32000.0,
    "SAHOL": 28000.0,
    "GARAN": 26500.0,
    "FROTO": 24500.0,
    "AKBNK": 24000.0,
    "ISCTR": 22500.0,
    "YKBNK": 21000.0,
    "BIMAS": 16500.0,
    "ENKAI": 15200.0,
    "TCELL": 14800.0,
    "PGSUS": 13500.0,
    "EREGL": 12400.0,
    "TOASO": 11800.0,
    "SISE": 11200.0,
    "ASELS": 9800.0,
    "TTKOM": 9500.0,
    "SASA": 8200.0,
    "HALKB": 7800.0,
    "ARCLK": 7400.0,
    "TSKB": 6800.0,
    "EKGYO": 6500.0,
    "KOZAL": 6200.0,
    "KOZAA": 4800.0,
    "GUBRF": 4200.0,
    "KRDMD": 3900.0,
    "PETKM": 3400.0,
    "TKFEN": 2800.0,
    "HEKTS": 950.0,
    "AEFES": 11953.3,
    "AGHOL": 16712.1,
    "AHGAZ": 32179.7,
    "AKCNS": 2052.0,
    "AKFYE": 1835.9,
    "AKSA": 5202.3,
    "AKSEN": 2243.2,
    "ALARK": 2016.9,
    "ALBRK": 5458.9,
    "ALTNY": 250.0,
    "ANHYT": 9660.3,
    "ANSGR": 28128.6,
    "ASTOR": 2251.6,
    "AYGAZ": 3648.3,
    "BERA": 1022.7,
    "BINHO": 708.9,
    "BRSAN": 8487.8,
    "BRYAT": 250.0,
    "BTCIM": 735.8,
    "CANTE": 369.6,
    "CCOLA": 20300.1,
    "CIMSA": 2617.7,
    "CVKMD": 312.8,
    "CWENE": 946.9,
    "DOAS": 12192.4,
    "DOHOL": 5342.7,
    "ECILC": 517.2,
    "ECZYT": 379.6,
    "EGEEN": 401.3,
    "EGGUB": 1013.6,
    "ENERY": 2880.5,
    "ENJSA": 14210.2,
    "ENTRA": 1245.8,
    "EUREN": 387.0,
    "FENER": 399.3,
    "GLRMK": 2753.0,
    "GLYHO": 512.7,
    "GRSEL": 1192.4,
    "GWIND": 250.0,
    "ISDMR": 9803.2,
    "ISMEN": 6193.4,
    "KARSN": 1920.6,
    "KATMR": 250.0,
    "KCAER": 2055.6,
    "KORDS": 1682.2,
    "LMKDC": 586.0,
    "MAVI": 7908.3,
    "MGROS": 23517.0,
    "MPARK": 6343.0,
    "OBAMS": 1182.8,
    "ODAS": 488.8,
    "OTKAR": 2766.0,
    "OYAKC": 5646.0,
    "PAHOL": 250.0,
    "RGYAS": 5795.3,
    "RYSAS": 6163.5,
    "SNGYO": 1124.1,
    "SOKM": 17849.2,
    "TABGD": 7048.4,
    "TAVHL": 10226.2,
    "TCKRC": 356.0,
    "TRALT": 6200.0,
    "TRENJ": 3003.6,
    "TRGYO": 19420.1,
    "TRMET": 4800.0,
    "TTRAK": 4520.3,
    "TUKAS": 529.7,
    "TURSG": 34509.4,
    "ULKER": 6330.4,
    "VAKBN": 72052.8,
    "VESTL": 5049.2,
    "ZOREN": 1626.2,
}


def calculate_dupont_model(ticker: str, live_lookup: bool = False) -> dict[str, Any]:
    """3 aşamalı DuPont analizini (Net Kâr Marjı × Aktif Devir Hızı × Kaldıraç) hesaplar."""
    clean_sym = clean_ticker(ticker)
    prof = DEFAULT_DUPONT_PROFILES.get(
        clean_sym,
        {"npm": 8.5, "at": 0.85, "em": 2.2, "roe": 15.8, "roa": 7.2},
    )
    npm_pct = prof["npm"]
    asset_turnover = prof["at"]
    equity_multiplier = prof["em"]
    roe_pct = prof["roe"]
    roa_pct = prof["roa"]
    source = "deterministic_profile"

    if live_lookup:
        try:
            import yfinance as yf

            from src.core.network import ensure_ascii_ca_bundle

            ensure_ascii_ca_bundle()
            t = yf.Ticker(f"{clean_sym}.IS")
            info = getattr(t, "info", {}) or {}
            roe_raw = info.get("returnOnEquity")
            roa_raw = info.get("returnOnAssets")
            npm_raw = info.get("profitMargins")
            if roe_raw is not None and npm_raw is not None and float(npm_raw) > 0:
                npm_pct = round(float(npm_raw) * 100.0, 2)
                roe_pct = round(float(roe_raw) * 100.0, 2)
                roa_pct = (
                    round(float(roa_raw) * 100.0, 2)
                    if roa_raw is not None
                    else round(roe_pct * 0.45, 2)
                )
                asset_turnover = max(0.1, round(roa_pct / npm_pct, 2)) if npm_pct > 0 else 0.8
                equity_multiplier = max(1.0, round(roe_pct / roa_pct, 2)) if roa_pct > 0 else 2.2
                source = "live_yfinance"
        except Exception as exc:
            logger.debug("DuPont canlı hesaplama hatası (%s): %s", clean_sym, exc)

    if equity_multiplier > 3.5:
        driver = "Yüksek Finansal Kaldıraç (Borç / Aktif Yapısı)"
        quality = (
            "Özkaynak kârlılığı yüksek finansal kaldıraç ile destekleniyor; "
            "fonlama ve faiz maliyeti izlenmeli."
        )
    elif asset_turnover > 1.3:
        driver = "Hızlı Varlık Devir Hızı (Operasyonel Hız)"
        quality = (
            "Şirket varlıklarını çok verimli bir şekilde ciroya dönüştürüyor; "
            "operasyonel hacim ana itici güç."
        )
    else:
        driver = "Güçlü Net Kâr Marjı (Fiyatlama Gücü)"
        quality = (
            "Yüksek net kâr marjı şirketin güçlü pazar payı ve fiyatlama "
            "gücüne sahip olduğunu gösteriyor."
        )

    return {
        "ticker": clean_sym,
        "net_profit_margin_pct": round(npm_pct, 2),
        "asset_turnover": round(asset_turnover, 2),
        "equity_multiplier": round(equity_multiplier, 2),
        "roe_pct": round(roe_pct, 2),
        "roa_pct": round(roa_pct, 2),
        "driver": driver,
        "quality_assessment": quality,
        "source": source,
    }


def calculate_altman_z_score(ticker: str, dupont: dict[str, Any] | None = None) -> dict[str, Any]:
    """Gelişmekte olan piyasalar için uyarlanmış Altman Z-Skorunu hesaplar."""
    clean_sym = clean_ticker(ticker)
    dup = dupont if dupont is not None else calculate_dupont_model(clean_sym)

    npm = float(dup.get("net_profit_margin_pct", 8.0))
    lev = float(dup.get("equity_multiplier", 2.0))
    turnover = float(dup.get("asset_turnover", 0.9))
    roa = float(dup.get("roa_pct", 7.0))

    x1 = max(0.05, min(0.40, 0.25 - (lev - 2.0) * 0.05))
    x2 = max(0.05, min(0.50, npm * 0.025))
    x3 = max(0.02, min(0.35, (roa / 100.0) * 1.3))
    x4 = max(0.30, min(3.50, 4.0 / max(1.1, lev)))
    x5 = turnover

    z_score = round(1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5, 2)

    if z_score >= 2.90:
        zone = "Güvenli Bölge (Safe Zone)"
        zone_color = "#10B981"
        interpretation = (
            "Finansal dayanıklılık çok yüksek; kısa ve orta vadeli iflas "
            "veya temerrüt riski bulunmuyor."
        )
    elif z_score >= 1.80:
        zone = "Gri Bölge (Grey Zone)"
        zone_color = "#F59E0B"
        interpretation = (
            "Finansal yapı dengeli ancak işletme sermayesi ve borç çevirme "
            "oranları dikkatle takip edilmeli."
        )
    else:
        zone = "Stres Bölgesi (Distress Zone)"
        zone_color = "#EF4444"
        interpretation = "Yüksek borç yükü ve zayıf kârlılık marjı finansal kırılganlığı artırıyor."

    return {
        "ticker": clean_sym,
        "z_score": z_score,
        "zone": zone,
        "zone_color": zone_color,
        "interpretation": interpretation,
        "components": {
            "Likidite (X1)": round(x1, 3),
            "Kümülatif Kârlılık (X2)": round(x2, 3),
            "Faaliyet Getirisi (X3)": round(x3, 3),
            "Kaldıraç Gücü (X4)": round(x4, 3),
            "Varlık Verimi (X5)": round(x5, 3),
        },
    }


def calculate_dcf_valuation(
    ticker: str,
    base_fcf_million_tl: float | None = None,
    growth_rate_pct: float = 15.0,
    discount_rate_pct: float = 24.0,
    terminal_growth_pct: float = 6.0,
    years: int = 5,
) -> dict[str, Any]:
    """İndirgenmiş Nakit Akımları (DCF) 5 yıllık projeksiyon ve Gordon terminal değerlemesi."""
    clean_sym = clean_ticker(ticker)
    if base_fcf_million_tl is None or base_fcf_million_tl <= 0:
        base_fcf_million_tl = DEFAULT_FCF_PROFILES.get(clean_sym, 1500.0)

    g = growth_rate_pct / 100.0
    r = discount_rate_pct / 100.0
    tg = terminal_growth_pct / 100.0
    if r <= tg:
        r = tg + 0.05

    pv_cash_flows: list[float] = []
    current_cf = float(base_fcf_million_tl)
    for y in range(1, years + 1):
        current_cf = current_cf * (1.0 + g)
        pv = current_cf / ((1.0 + r) ** y)
        pv_cash_flows.append(round(pv, 2))

    terminal_value = (current_cf * (1.0 + tg)) / (r - tg)
    pv_terminal_value = terminal_value / ((1.0 + r) ** years)
    fair_enterprise_value = sum(pv_cash_flows) + pv_terminal_value

    return {
        "ticker": clean_sym,
        "base_fcf_million_tl": base_fcf_million_tl,
        "projected_pv_flows": pv_cash_flows,
        "pv_terminal_value": round(pv_terminal_value, 2),
        "estimated_fair_value_million_tl": round(fair_enterprise_value, 2),
        "assumptions": {
            "growth_rate_pct": growth_rate_pct,
            "discount_rate_pct": discount_rate_pct,
            "terminal_growth_pct": terminal_growth_pct,
            "projection_years": years,
        },
    }


def calculate_dividend_metrics(ticker: str) -> dict[str, Any]:
    """Temettü verimi, dağıtma oranı, serbest nakit akışı ve Temettü Güvenlik Skorunu hesaplar."""
    clean_sym = clean_ticker(ticker)
    profile = DEFAULT_DIVIDEND_PROFILES.get(
        clean_sym,
        {"yield_pct": 3.5, "payout_pct": 45.0, "fcf_margin_pct": 9.0, "consecutive_years": 3},
    )
    yield_pct = float(profile["yield_pct"])
    payout_pct = float(profile["payout_pct"])
    fcf_margin_pct = float(profile["fcf_margin_pct"])
    consecutive_years = int(profile["consecutive_years"])

    if yield_pct <= 0:
        score = 25.0
        category = "⚪ Temettü Dağıtmıyor (Büyüme/Yatırım Odaklı)"
        badge_color = "#64748B"
        takeaway = (
            "Şirket kârını temettü olarak dağıtmak yerine filo, kapasite "
            "veya teknoloji yatırımlarında değerlendirmektedir."
        )
    else:
        score = 0.0
        if 20.0 <= payout_pct <= 75.0:
            score += 40.0
        elif 75.0 < payout_pct <= 90.0:
            score += 25.0
        else:
            score += 15.0

        if fcf_margin_pct >= 10.0:
            score += 40.0
        elif fcf_margin_pct >= 5.0:
            score += 25.0
        elif fcf_margin_pct > 0:
            score += 15.0
        else:
            score += 5.0

        score += min(20.0, consecutive_years * 2.5)
        score = min(100.0, max(10.0, score))

        if score >= 75.0 and yield_pct >= 5.0:
            category = "👑 BIST Temettü Aristokratı / Güçlü Nakit"
            badge_color = "#10B981"
            takeaway = (
                "Şirket yüksek serbest nakit akışı yaratmakta ve kâr payı "
                "dağıtımını borçlanmadan, kendi nakdiyle finanse etmektedir."
            )
        elif score >= 55.0:
            category = "🛡️ Güvenli & Dengeli Temettü"
            badge_color = "#38BDF8"
            takeaway = (
                "Temettü ödeme gücü tatmin edici düzeydedir. Nakit akışı "
                "dağıtılan kâr payını karşılayabilecek kapasitededir."
            )
        else:
            category = "⚠️ Riskli / Sürdürülebilirlik Takip Edilmeli"
            badge_color = "#F59E0B"
            takeaway = (
                "Dağıtma oranı yüksek veya serbest nakit akışı dalgalıdır; "
                "gelecekte temettü kesintisi riski mevcuttur."
            )

    return {
        "ticker": clean_sym,
        "yield_pct": yield_pct,
        "payout_pct": payout_pct,
        "fcf_margin_pct": fcf_margin_pct,
        "consecutive_years": consecutive_years,
        "dividend_safety_score": round(score, 1),
        "category": category,
        "badge_color": badge_color,
        "takeaway": takeaway,
    }


def calculate_kelly_allocation(
    ticker: str,
    win_rate: float = 0.62,
    win_loss_ratio: float = 1.85,
    max_portfolio_cap_pct: float = 25.0,
) -> dict[str, Any]:
    """Kelly Kriteri (f* = p - (1 - p) / b) ile optimal Half-Kelly portföy ağırlığını hesaplar."""
    clean_sym = clean_ticker(ticker)
    p = max(0.01, min(0.99, win_rate))
    b = max(0.1, win_loss_ratio)
    q = 1.0 - p
    raw_kelly = p - (q / b)
    kelly_pct = max(0.0, raw_kelly * 100.0)
    conservative_kelly_pct = min(kelly_pct * 0.5, max_portfolio_cap_pct)

    if kelly_pct <= 0:
        recommendation = "Girmeyin / Pozisyon Açmayın (Negatif Matematiksel Beklenti)"
    elif conservative_kelly_pct >= 15.0:
        recommendation = f"Güçlü Tahsis (Maksimum %{conservative_kelly_pct:.1f} Portföy Payı)"
    else:
        recommendation = f"Ilımlı Tahsis (%{conservative_kelly_pct:.1f} Portföy Payı)"

    return {
        "ticker": clean_sym,
        "win_rate_pct": round(p * 100.0, 1),
        "win_loss_ratio": round(b, 2),
        "full_kelly_pct": round(kelly_pct, 1),
        "recommended_portfolio_allocation_pct": round(conservative_kelly_pct, 1),
        "recommendation": recommendation,
    }


def analyze_macro_sensitivity(
    ticker: str,
    usd_change_pct: float = 10.0,
    rate_change_bps: float = 250.0,
    oil_change_pct: float = 15.0,
) -> dict[str, Any]:
    """USD/TRY, TCMB Politika Faizi ve Brent Petrol şoklarının net kâr duyarlılığını hesaplar."""
    clean_sym = clean_ticker(ticker)
    profile = MACRO_TICKER_PROFILES.get(clean_sym, DEFAULT_MACRO_PROFILE)

    fx_impact = round((usd_change_pct / 10.0) * float(profile["fx_beta"]), 2)
    rate_impact = round((rate_change_bps / 250.0) * float(profile["rate_beta"]), 2)
    oil_impact = round((oil_change_pct / 15.0) * float(profile["oil_beta"]), 2)
    total_impact = round(fx_impact + rate_impact + oil_impact, 2)

    if total_impact >= 3.0:
        resilience_badge = "🚀 Makro Pozitif / Kur Korunaklı"
        badge_color = "#10B981"
        verdict = (
            f"{clean_sym}, mevcut senaryodaki kur ve emtia hareketlerinden "
            "net pozitif ayrışma potansiyeline sahiptir."
        )
    elif total_impact >= -2.0:
        resilience_badge = "🛡️ Dengeli & Dayanıklı Yapı"
        badge_color = "#38BDF8"
        verdict = (
            f"{clean_sym}, karşıt makro güçlerin birbirini dengelemesi sayesinde "
            "şoklara karşı yüksek bağışıklık göstermektedir."
        )
    else:
        resilience_badge = "⚠️ Makro Baskı / Yüksek Maliyet Riski"
        badge_color = "#F43F5E"
        verdict = (
            f"{clean_sym}, mevcut senaryodaki faiz artışı veya enerji maliyetleri "
            "nedeniyle marj daralması riskiyle karşı karşıyadır."
        )

    return {
        "ticker": clean_sym,
        "sector": profile["sector"],
        "scenarios": {
            "usd_try": {
                "change_pct": usd_change_pct,
                "impact_pct": fx_impact,
                "driver": profile["fx_driver"],
            },
            "interest_rate": {
                "change_bps": rate_change_bps,
                "impact_pct": rate_impact,
                "driver": profile["rate_driver"],
            },
            "brent_oil": {
                "change_pct": oil_change_pct,
                "impact_pct": oil_impact,
                "driver": profile["oil_driver"],
            },
        },
        "total_impact_pct": total_impact,
        "resilience_badge": resilience_badge,
        "badge_color": badge_color,
        "verdict": verdict,
    }


def compare_peers(ticker_a: str, ticker_b: str) -> dict[str, Any]:
    """İki BIST hissesini DuPont kârlılık marjları, kaldıraç ve Altman Z-Skoru bazında kıyaslar."""
    a = clean_ticker(ticker_a)
    b = clean_ticker(ticker_b)

    dup_a = calculate_dupont_model(a)
    dup_b = calculate_dupont_model(b)
    alt_a = calculate_altman_z_score(a, dup_a)
    alt_b = calculate_altman_z_score(b, dup_b)

    score_a = float(dup_a.get("roe_pct", 0.0)) + (float(alt_a.get("z_score", 0.0)) * 5.0)
    score_b = float(dup_b.get("roe_pct", 0.0)) + (float(alt_b.get("z_score", 0.0)) * 5.0)

    if score_a > score_b * 1.1:
        leader = a
        rationale = (
            f"{a}, daha yüksek operasyonel verimlilik ve sağlam bilanço Z-skoru "
            "sayesinde kârlılık kalitesinde öne çıkmaktadır."
        )
    elif score_b > score_a * 1.1:
        leader = b
        rationale = (
            f"{b}, kârlılık marjı ve sermaye dayanıklılık rasyolarında {a} "
            "hissesine göre avantaj sağlamaktadır."
        )
    else:
        leader = "Dengeli / Baş Başa"
        rationale = (
            "Her iki şirket de kârlılık ve finansal risk profili açısından "
            "birbirine yakın seviyelerdedir."
        )

    return {
        "company_a": {
            "ticker": a,
            "roe_pct": round(float(dup_a.get("roe_pct", 0.0)), 1),
            "net_margin_pct": round(float(dup_a.get("net_profit_margin_pct", 0.0)), 1),
            "asset_turnover": round(float(dup_a.get("asset_turnover", 0.0)), 2),
            "equity_multiplier": round(float(dup_a.get("equity_multiplier", 1.0)), 2),
            "z_score": round(float(alt_a.get("z_score", 0.0)), 2),
            "zone": alt_a.get("zone", ""),
        },
        "company_b": {
            "ticker": b,
            "roe_pct": round(float(dup_b.get("roe_pct", 0.0)), 1),
            "net_margin_pct": round(float(dup_b.get("net_profit_margin_pct", 0.0)), 1),
            "asset_turnover": round(float(dup_b.get("asset_turnover", 0.0)), 2),
            "equity_multiplier": round(float(dup_b.get("equity_multiplier", 1.0)), 2),
            "z_score": round(float(alt_b.get("z_score", 0.0)), 2),
            "zone": alt_b.get("zone", ""),
        },
        "quality_leader": leader,
        "analyst_rationale": rationale,
    }


def fetch_quant_metrics(
    ticker: str,
    growth_rate_pct: float = 15.0,
    discount_rate_pct: float = 24.0,
    api_url: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """`/api/v1/quant/{ticker}` uç noktasını veya deterministik motoru çalıştırır."""
    clean = clean_ticker(ticker)
    t_out = timeout if timeout is not None else config.FINANCIAL_CHATBOT_TIMEOUT_SECONDS
    active_api = api_url if api_url is not None else config.FINANCIAL_CHATBOT_API_URL

    if active_api:
        url = (
            f"{active_api.rstrip('/')}/api/v1/quant/{clean}"
            f"?growth_rate_pct={growth_rate_pct}&discount_rate_pct={discount_rate_pct}"
        )
        data = _fetch_from_url(url, timeout=t_out)
        if isinstance(data, dict) and "dupont" in data and "altman_z" in data:
            data["source"] = "api_v2"
            return data

    dup = calculate_dupont_model(clean)
    return {
        "ticker": clean,
        "dupont": dup,
        "altman_z": calculate_altman_z_score(clean, dup),
        "dcf_valuation": calculate_dcf_valuation(
            clean,
            growth_rate_pct=growth_rate_pct,
            discount_rate_pct=discount_rate_pct,
        ),
        "dividend_safety": calculate_dividend_metrics(clean),
        "kelly_allocation": calculate_kelly_allocation(clean),
        "source": "deterministic_engine",
    }


def fetch_macro_stress_test(
    ticker: str,
    usd_change_pct: float = 10.0,
    rate_change_bps: float = 250.0,
    oil_change_pct: float = 15.0,
    api_url: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """`/api/v1/macro-stress/{ticker}` uç noktasını veya deterministik simülatörü çalıştırır."""
    clean = clean_ticker(ticker)
    t_out = timeout if timeout is not None else config.FINANCIAL_CHATBOT_TIMEOUT_SECONDS
    active_api = api_url if api_url is not None else config.FINANCIAL_CHATBOT_API_URL

    if active_api:
        url = (
            f"{active_api.rstrip('/')}/api/v1/macro-stress/{clean}"
            f"?usd_change_pct={usd_change_pct}&rate_change_bps={rate_change_bps}"
            f"&oil_change_pct={oil_change_pct}"
        )
        data = _fetch_from_url(url, timeout=t_out)
        if isinstance(data, dict) and "total_impact_pct" in data:
            data["source"] = "api_v2"
            return data

    res = analyze_macro_sensitivity(
        clean,
        usd_change_pct=usd_change_pct,
        rate_change_bps=rate_change_bps,
        oil_change_pct=oil_change_pct,
    )
    res["source"] = "deterministic_engine"
    return res


def fetch_peer_comparison(
    ticker_a: str,
    ticker_b: str,
    api_url: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """`/api/v1/compare/{ticker_a}/{ticker_b}` uç noktasını veya yerel peer motorunu çalıştırır."""
    clean_a = clean_ticker(ticker_a)
    clean_b = clean_ticker(ticker_b)
    t_out = timeout if timeout is not None else config.FINANCIAL_CHATBOT_TIMEOUT_SECONDS
    active_api = api_url if api_url is not None else config.FINANCIAL_CHATBOT_API_URL

    if active_api:
        url = f"{active_api.rstrip('/')}/api/v1/compare/{clean_a}/{clean_b}"
        data = _fetch_from_url(url, timeout=t_out)
        if isinstance(data, dict) and "quality_leader" in data:
            data["source"] = "api_v2"
            return data

    res = compare_peers(clean_a, clean_b)
    res["source"] = "deterministic_engine"
    return res


DEFAULT_ANALYST_SYSTEM_PROMPT = (
    "Sen Borsa İstanbul Kıdemli Finansal Analistisin. "
    "Kullanıcıya verilen doğrulanmış finansal göstergeleri ve bilanço verilerini kullanarak "
    "açık, profesyonel, akıcı ve eksiksiz bir kurumsal değerlendirme sun. "
    "Uzun cebirsel LaTeX formülleri türetmekle vakit kaybetme; doğrudan şu 3 başlık altında yaz:\n"
    "1. 📊 Temel Finansal Durum & Rasyolar (Kârlılık, Borçluluk, Likidite)\n"
    "2. 🔍 DuPont Kârlılık Ayrıştırması & Ana İtici Güç (ROE Kalitesi)\n"
    "3. ⚠️ Temel Riskler, Katalizörler ve Gelecek Beklentileri"
)


def _build_offline_analyst_answer(question: str, ticker: str | None) -> str:
    """Colab/API çevrimdışıyken doğrulanmış kantitatif ve bilanço verileriyle yanıt üretir."""
    clean = clean_ticker(ticker or "THYAO")
    quant = fetch_quant_metrics(clean, api_url="")
    dup = quant["dupont"]
    alt = quant["altman_z"]
    dcf = quant["dcf_valuation"]
    div = quant["dividend_safety"]
    stress = fetch_macro_stress_test(clean, api_url="")
    rep = fetch_fundamental_report(clean, api_url="", enrich_live_metrics=False)

    summary_line = (
        f"- **Bilanço & Faaliyet Özeti:** {rep.fundamental_summary}\n"
        if rep is not None and rep.fundamental_summary
        else ""
    )
    return (
        f"### 📊 {clean} Kurumsal Finansal & Kantitatif Analiz Özeti\n\n"
        f"{summary_line}"
        f"- **DuPont 3-Aşamalı ROE Ayrıştırması:** Özkaynak Kârlılığı **%{dup['roe_pct']}** "
        f"(Net Kâr Marjı: `%{dup['net_profit_margin_pct']}` × "
        f"Aktif Devir Hızı: `{dup['asset_turnover']}x` × "
        f"Finansal Kaldıraç: `{dup['equity_multiplier']}x`). "
        f"Ana İtici Güç: *{dup['driver']}*.\n"
        f"- **Altman Z-Skoru & İflas Dayanıklılığı:** **{alt['z_score']}** — "
        f"**{alt['zone']}**. {alt['interpretation']}\n"
        f"- **DCF Adil Değerleme & Temettü Güvenliği:** 5 yıllık İndirgenmiş Nakit Akımları "
        f"modeline göre tahmini adil şirket değeri "
        f"**{dcf['estimated_fair_value_million_tl']:,.0f} Milyon TL**. "
        f"Temettü Güvenlik Skoru: **{div['dividend_safety_score']}/100** "
        f"(*{div['category']}*, Temettü Verimi: `%{div['yield_pct']}`).\n"
        f"- **Makroekonomik Şok Duyarlılığı:** +10% USD/TRY, +250 bps Politika Faizi ve "
        f"+15% Brent Petrol şokunda bileşik net kâr etkisi **{stress['total_impact_pct']:+.2f}%** "
        f"({stress['resilience_badge']})."
    )


def _query_gemini_analyst(
    prompt: str,
    system_prompt: str,
    timeout: float = 25.0,
) -> str | None:
    """GEMINI_API_KEY varsa 3.5-flash-lite (hata olursa 3.1-flash-lite yedek) ile yanıt üretir."""
    from src.fundamental import kap_llm

    api_key = kap_llm.get_gemini_api_key()
    if not api_key:
        return None

    for model_name in kap_llm.get_gemini_model_chain():
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        gen_config: dict[str, Any] = {
            "temperature": 0.25,
            "maxOutputTokens": 2048,
        }
        if "lite" not in model_name.lower():
            gen_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload = json.dumps(
            {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{system_prompt}\n\n{prompt}"},
                        ]
                    }
                ],
                "generationConfig": gen_config,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode("utf-8"))
                    candidates = body.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        if parts and parts[0].get("text"):
                            return str(parts[0]["text"]).strip()
        except Exception as exc:
            logger.debug("Gemini analist çağrısı başarısız (%s): %s", model_name, exc)
            continue
    return None


def ask_hybrid_analyst(
    question: str,
    ticker: str | None = None,
    provider: str = "colab",
    base_url: str | None = None,
    api_url: str | None = None,
    timeout: float = 45.0,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """`/api/v1/ask` uç noktasını çağırır; erişilemezse Colab veya Gemini sorgular."""
    active_api = api_url if api_url is not None else config.FINANCIAL_CHATBOT_API_URL
    if active_api:
        endpoint = f"{active_api.rstrip('/')}/api/v1/ask"
        payload = json.dumps(
            {
                "question": question,
                "company_filter": clean_ticker(ticker) if ticker else None,
                "provider": provider,
                "base_url": base_url,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "BIST-Trend-Forecaster/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode("utf-8"))
                    if isinstance(data, dict) and data.get("answer"):
                        data["source"] = "api_v2"
                        return data
        except Exception as exc:
            logger.debug("v2 /api/v1/ask çağrısı başarısız: %s", exc)

    from src.fundamental import colab_llm

    active_sys_prompt = system_prompt or DEFAULT_ANALYST_SYSTEM_PROMPT
    enriched_prompt = question
    if ticker:
        clean = clean_ticker(ticker)
        quant = fetch_quant_metrics(clean, api_url="")
        dup = quant["dupont"]
        alt = quant["altman_z"]
        div = quant["dividend_safety"]
        enriched_prompt = (
            f"[{clean} Doğrulanmış Kantitatif Veri: ROE=%{dup['roe_pct']}, "
            f"Net Kâr Marjı=%{dup['net_profit_margin_pct']}, "
            f"Aktif Devir={dup['asset_turnover']}x, Kaldıraç={dup['equity_multiplier']}x, "
            f"Altman Z={alt['z_score']} ({alt['zone']}), "
            f"Temettü Güvenliği={div['dividend_safety_score']}/100 ({div['category']})]\n\n"
            f"Soru: {question}"
        )

    answer = colab_llm.query_colab_llm(
        enriched_prompt,
        base_url=base_url or config.COLAB_LLM_URL,
        timeout=timeout,
        max_tokens=1024,
        system_prompt=active_sys_prompt,
        auto_continue=True,
    )
    if (
        not answer
        or answer.startswith("Colab LLM yanıt veremedi:")
        or answer.startswith("Colab LLM URL'si")
        or answer.startswith("Modelden geçerli")
    ):
        gemini_answer = _query_gemini_analyst(
            enriched_prompt,
            system_prompt=active_sys_prompt,
            timeout=min(timeout, 25.0),
        )
        if gemini_answer:
            return {
                "question": question,
                "answer": gemini_answer,
                "sources": [],
                "source": "gemini_cloud_llm",
            }
        return {
            "question": question,
            "answer": _build_offline_analyst_answer(question, ticker),
            "sources": [],
            "source": "deterministic_analyst_fallback",
        }
    return {
        "question": question,
        "answer": answer,
        "sources": [],
        "source": "colab_llm_with_quant_context",
    }
