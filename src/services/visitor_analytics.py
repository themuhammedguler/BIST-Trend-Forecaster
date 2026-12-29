"""Gizlilik dostu (çerezsiz, PII'sız) sunucu taraflı ziyaretçi analitiği modülü.

Günlük dönen tuzlu SHA-256 hash ile ham IP veya kişisel veri saklamadan:
  - Tekil ziyaretçi ve toplam sayfa görüntüleme sayısı
  - Cihaz dağılımı (Mobil / Masaüstü)
  - Ülke ve şehir dağılımı (bulut/ters-vekil başlıklarından)
  - Trafik kaynağı (referrer alan adı veya Doğrudan)
  - Çalışma alanı bazlı kullanım istatistikleri
toplanır ve yalnızca ADMIN_ANALYTICS_KEY ile korunan özet uçtan sunulur.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import threading
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from src.core import config

_LOCK = threading.Lock()
DEFAULT_ANALYTICS_PATH = os.path.join(
    os.path.dirname(config.DATA_PATH),
    "visitor_analytics.json",
)
_MAX_RETENTION_DAYS = 90
_MOBILE_TOKENS = ("mobile", "android", "iphone", "ipad", "ipod", "windows phone")


def _get_salt_seed() -> str:
    return os.getenv("ADMIN_ANALYTICS_KEY", "").strip() or "bist-trend-forecaster-daily-salt"


def compute_daily_visitor_hash(
    ip: str,
    user_agent: str,
    day_iso: str,
    secret_seed: str | None = None,
) -> str:
    """Günlük dönen tuzla geri döndürülemez 16 karakterlik anonim ziyaretçi karması üretir."""
    seed = secret_seed if secret_seed is not None else _get_salt_seed()
    daily_salt = hashlib.sha256(f"{seed}:{day_iso}".encode()).hexdigest()
    raw = f"{daily_salt}|{ip.strip()}|{user_agent.strip()}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def detect_device_type(user_agent: str) -> str:
    """User-Agent bilgisinden cihaz tipini (Mobil | Masaüstü) çıkarır."""
    ua = (user_agent or "").lower()
    if any(tok in ua for tok in _MOBILE_TOKENS):
        return "Mobil"
    return "Masaüstü"


def normalize_referrer(referrer: str | None, host: str | None = None) -> str:
    """Referrer URL'sini sade alan adına indirger; boş veya kendi alan adıysa 'Doğrudan' döner."""
    raw = (referrer or "").strip()
    if not raw:
        return "Doğrudan"
    try:
        parsed = urlparse(raw if "://" in raw else f"https://{raw}")
        domain = (parsed.hostname or "").lower().removeprefix("www.")
        if not domain:
            return "Doğrudan"
        if host:
            clean_host = host.split(":")[0].lower().removeprefix("www.")
            if domain == clean_host:
                return "Doğrudan"
        return domain
    except Exception:
        return "Doğrudan"


def extract_geo(headers: Mapping[str, str] | None) -> tuple[str, str]:
    """Ters vekil / Cloud Run / Cloudflare başlıklarından ülke ve şehir bilgisini okur."""
    if not headers:
        return "Bilinmiyor", "Bilinmiyor"
    lowered = {k.lower(): str(v).strip() for k, v in headers.items() if v}
    country = (
        lowered.get("x-appengine-country")
        or lowered.get("cf-ipcountry")
        or lowered.get("x-vercel-ip-country")
        or lowered.get("x-country-code")
        or "Bilinmiyor"
    )
    city = (
        lowered.get("x-appengine-city")
        or lowered.get("cf-ipcity")
        or lowered.get("x-vercel-ip-city")
        or lowered.get("x-city")
        or "Bilinmiyor"
    )
    if country.upper() in ("ZZ", "XX", "UNKNOWN"):
        country = "Bilinmiyor"
    if city.lower() in ("unknown", "none", ""):
        city = "Bilinmiyor"
    return country, city


def _load_store(storage_path: str) -> dict[str, Any]:
    if not os.path.exists(storage_path):
        return {"days": {}}
    try:
        with open(storage_path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("days"), dict):
            return data
    except Exception:
        pass
    return {"days": {}}


def _save_store_atomic(storage_path: str, data: dict[str, Any]) -> None:
    parent = os.path.dirname(storage_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".analytics_", suffix=".tmp", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, storage_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def record_visit(
    path: str = "/",
    view: str = "technical",
    ip: str = "",
    user_agent: str = "",
    referrer: str | None = None,
    headers: Mapping[str, str] | None = None,
    host: str | None = None,
    storage_path: str | None = None,
    day_iso: str | None = None,
) -> dict[str, Any]:
    """Anonim sayfa görüntüleme olayını günlük kovalara kaydeder."""
    target = storage_path or DEFAULT_ANALYTICS_PATH
    today = day_iso or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    v_hash = compute_daily_visitor_hash(ip or "unknown", user_agent or "unknown", today)
    device = detect_device_type(user_agent)
    ref_domain = normalize_referrer(referrer, host=host)
    country, city = extract_geo(headers)
    clean_view = (view or "technical").strip()[:48] or "technical"

    with _LOCK:
        store = _load_store(target)
        days: dict[str, Any] = store.setdefault("days", {})
        bucket = days.setdefault(
            today,
            {
                "views": 0,
                "unique_hashes": [],
                "devices": {},
                "countries": {},
                "cities": {},
                "referrers": {},
                "workspaces": {},
            },
        )
        bucket["views"] = int(bucket.get("views", 0)) + 1
        hashes = list(bucket.get("unique_hashes", []))
        is_new_visitor = v_hash not in hashes
        if is_new_visitor:
            hashes.append(v_hash)
            bucket["unique_hashes"] = hashes
            bucket["devices"][device] = int(bucket["devices"].get(device, 0)) + 1
            bucket["countries"][country] = int(bucket["countries"].get(country, 0)) + 1
            bucket["cities"][city] = int(bucket["cities"].get(city, 0)) + 1
            bucket["referrers"][ref_domain] = int(bucket["referrers"].get(ref_domain, 0)) + 1

        bucket["workspaces"][clean_view] = int(bucket["workspaces"].get(clean_view, 0)) + 1

        # Son 90 günü tut
        sorted_days = sorted(days.keys())
        if len(sorted_days) > _MAX_RETENTION_DAYS:
            for old_day in sorted_days[:-_MAX_RETENTION_DAYS]:
                days.pop(old_day, None)

        _save_store_atomic(target, store)

    return {
        "recorded": True,
        "date": today,
        "device": device,
        "referrer": ref_domain,
        "is_new_visitor": is_new_visitor,
    }


def get_admin_summary(storage_path: str | None = None) -> dict[str, Any]:
    """Gizli #analytics yönetici paneli için ham hash içermeyen toplu özet döndürür."""
    target = storage_path or DEFAULT_ANALYTICS_PATH
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    with _LOCK:
        store = _load_store(target)

    days: dict[str, Any] = store.get("days", {})
    total_views = 0
    total_uniques = 0
    devices: Counter[str] = Counter()
    countries: Counter[str] = Counter()
    cities: Counter[str] = Counter()
    referrers: Counter[str] = Counter()
    workspaces: Counter[str] = Counter()
    daily_trend: list[dict[str, Any]] = []

    for day_key in sorted(days.keys()):
        b = days[day_key]
        v = int(b.get("views", 0))
        u = len(b.get("unique_hashes", []))
        total_views += v
        total_uniques += u
        devices.update({k: int(val) for k, val in (b.get("devices") or {}).items()})
        countries.update({k: int(val) for k, val in (b.get("countries") or {}).items()})
        cities.update({k: int(val) for k, val in (b.get("cities") or {}).items()})
        referrers.update({k: int(val) for k, val in (b.get("referrers") or {}).items()})
        workspaces.update({k: int(val) for k, val in (b.get("workspaces") or {}).items()})
        daily_trend.append({"date": day_key, "views": v, "unique_visitors": u})

    today_bucket = days.get(today, {})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_views": total_views,
        "total_unique_visitors": total_uniques,
        "today_views": int(today_bucket.get("views", 0)),
        "today_unique_visitors": len(today_bucket.get("unique_hashes", [])),
        "daily_trend": daily_trend[-14:],
        "devices": [{"name": k, "count": v} for k, v in devices.most_common()],
        "top_countries": [{"name": k, "count": v} for k, v in countries.most_common(10)],
        "top_cities": [{"name": k, "count": v} for k, v in cities.most_common(10)],
        "top_referrers": [{"name": k, "count": v} for k, v in referrers.most_common(10)],
        "top_workspaces": [{"name": k, "count": v} for k, v in workspaces.most_common(10)],
    }


def verify_admin_analytics_key(provided_key: str | None) -> bool:
    """ADMIN_ANALYTICS_KEY ortam değişkenini sabit zamanlı karşılaştırma ile doğrular."""
    expected = os.getenv("ADMIN_ANALYTICS_KEY", "").strip()
    if not expected or not provided_key:
        return False
    return hmac.compare_digest(provided_key.strip(), expected)
