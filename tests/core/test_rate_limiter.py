# tests/test_rate_limiter.py
"""Oturum bazlı LLM hız sınırlayıcı (src/rate_limiter.py) birim testleri."""

from src.core.rate_limiter import SlidingWindowRateLimiter


def test_rate_limiter_allows_within_minute_and_hour_quota():
    limiter = SlidingWindowRateLimiter(max_per_minute=2, max_per_hour=5)
    ts: list[float] = []

    r1 = limiter.check_and_consume(ts, now=1000.0)
    assert r1.allowed is True
    assert r1.remaining_minute == 1

    r2 = limiter.check_and_consume(r1.updated_timestamps, now=1010.0)
    assert r2.allowed is True
    assert r2.remaining_minute == 0

    # 3. istek aynı dakika içinde reddedilmeli
    r3 = limiter.check_and_consume(r2.updated_timestamps, now=1020.0)
    assert r3.allowed is False
    assert r3.retry_after_seconds > 0
    assert "Dakikalık" in r3.message

    # 65 saniye sonra pencere yenilenmeli ve izin verilmeli
    r4 = limiter.check_and_consume(r3.updated_timestamps, now=1065.0)
    assert r4.allowed is True


def test_rate_limiter_enforces_hourly_cap():
    limiter = SlidingWindowRateLimiter(max_per_minute=2, max_per_hour=3)
    ts = [100.0, 300.0, 500.0]

    blocked = limiter.check_and_consume(ts, now=600.0)
    assert blocked.allowed is False
    assert "Saatlik" in blocked.message
    assert blocked.retry_after_seconds > 0

    # 1 saat dolduktan sonra eski kayıtlar düşmeli ve izin verilmeli
    unblocked = limiter.check_and_consume(ts, now=3750.0)
    assert unblocked.allowed is True
