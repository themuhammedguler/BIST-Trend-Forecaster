"""Gizlilik dostu ziyaretçi analitiği birim testleri (tuzlu hash, cihaz, referrer, admin key)."""

from __future__ import annotations

from src.services import visitor_analytics


def test_daily_visitor_hash_is_deterministic_and_rotates_daily():
    h1 = visitor_analytics.compute_daily_visitor_hash(
        "198.51.100.7", "Mozilla/5.0", "2026-12-29", secret_seed="seed-a"
    )
    h2 = visitor_analytics.compute_daily_visitor_hash(
        "198.51.100.7", "Mozilla/5.0", "2026-12-29", secret_seed="seed-a"
    )
    h_next = visitor_analytics.compute_daily_visitor_hash(
        "198.51.100.7", "Mozilla/5.0", "2026-12-30", secret_seed="seed-a"
    )
    assert h1 == h2
    assert len(h1) == 16
    assert h1 != h_next
    assert "198.51.100.7" not in h1


def test_device_referrer_and_geo_helpers():
    assert visitor_analytics.detect_device_type("Mozilla/5.0 (iPhone; CPU iPhone OS)") == "Mobil"
    assert (
        visitor_analytics.detect_device_type("Mozilla/5.0 (Windows NT 10.0; Win64)") == "Masaüstü"
    )
    assert visitor_analytics.normalize_referrer("https://www.github.com/user/repo") == "github.com"
    assert (
        visitor_analytics.normalize_referrer("https://bist.app/page", host="bist.app") == "Doğrudan"
    )
    assert visitor_analytics.normalize_referrer("") == "Doğrudan"

    country, city = visitor_analytics.extract_geo(
        {"X-AppEngine-Country": "TR", "X-AppEngine-City": "Istanbul"}
    )
    assert (country, city) == ("TR", "Istanbul")


def test_record_visit_and_admin_summary_hides_raw_hashes(tmp_path):
    store = str(tmp_path / "visitor_analytics.json")
    visitor_analytics.record_visit(
        path="/",
        view="technical",
        ip="203.0.113.10",
        user_agent="Mozilla/5.0 (Windows NT 10.0)",
        referrer="https://linkedin.com/feed",
        headers={"CF-IPCountry": "TR", "CF-IPCity": "Ankara"},
        storage_path=store,
        day_iso="2026-12-29",
    )
    # Aynı ziyaretçinin ikinci sayfa görüntülemesi tekil sayıyı artırmamalı
    visitor_analytics.record_visit(
        path="/",
        view="scanner",
        ip="203.0.113.10",
        user_agent="Mozilla/5.0 (Windows NT 10.0)",
        referrer="https://linkedin.com/feed",
        headers={"CF-IPCountry": "TR", "CF-IPCity": "Ankara"},
        storage_path=store,
        day_iso="2026-12-29",
    )

    summary = visitor_analytics.get_admin_summary(storage_path=store)
    assert summary["total_views"] == 2
    assert summary["total_unique_visitors"] == 1
    assert summary["devices"][0] == {"name": "Masaüstü", "count": 1}
    assert summary["top_countries"][0] == {"name": "TR", "count": 1}
    assert summary["top_referrers"][0] == {"name": "linkedin.com", "count": 1}
    assert "203.0.113.10" not in str(summary)
    assert "unique_hashes" not in str(summary)


def test_verify_admin_analytics_key(monkeypatch):
    monkeypatch.delenv("ADMIN_ANALYTICS_KEY", raising=False)
    assert visitor_analytics.verify_admin_analytics_key("any") is False

    monkeypatch.setenv("ADMIN_ANALYTICS_KEY", "super-secret-key")
    assert visitor_analytics.verify_admin_analytics_key("wrong") is False
    assert visitor_analytics.verify_admin_analytics_key("super-secret-key") is True
