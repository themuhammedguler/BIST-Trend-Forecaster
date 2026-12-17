# src/core/rate_limiter.py
"""Oturum bazlı kayan pencere (sliding-window) LLM hız sınırlayıcı (Rate Limiter).

Harici API anahtarlarının (Gemini / Colab) tek bir kullanıcı oturumu tarafından
hızlı ardışık isteklerle tüketilmesini önler. Harici kütüphane gerektirmez.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RateLimitResult:
    """Hız sınırı kontrol sonucunu ve güncel zaman damgası penceresini taşır."""

    allowed: bool
    retry_after_seconds: int
    remaining_minute: int
    remaining_hour: int
    updated_timestamps: list[float]
    message: str


class SlidingWindowRateLimiter:
    """Dakikalık ve saatlik istek kotalarını kayan zaman penceresiyle uygular."""

    def __init__(self, max_per_minute: int = 4, max_per_hour: int = 20):
        self.max_per_minute = max(1, int(max_per_minute))
        self.max_per_hour = max(self.max_per_minute, int(max_per_hour))

    def check_and_consume(
        self,
        timestamps: Sequence[float] | None,
        now: float | None = None,
    ) -> RateLimitResult:
        """Yeni bir isteğe izin verilip verilmeyeceğini hesaplar; izinliyse tüketir."""
        current = float(now if now is not None else time.time())
        hour_ago = current - 3600.0
        min_ago = current - 60.0

        recent_hour = sorted(float(t) for t in (timestamps or []) if float(t) > hour_ago)
        recent_min = [t for t in recent_hour if t > min_ago]

        if len(recent_min) >= self.max_per_minute:
            wait_sec = max(1, int(60.0 - (current - recent_min[0])) + 1)
            return RateLimitResult(
                allowed=False,
                retry_after_seconds=wait_sec,
                remaining_minute=0,
                remaining_hour=max(0, self.max_per_hour - len(recent_hour)),
                updated_timestamps=recent_hour,
                message=(
                    f"Dakikalık yapay zekâ sorgu sınırına ({self.max_per_minute} istek/dk) "
                    f"ulaştınız. Lütfen {wait_sec} saniye sonra tekrar deneyin."
                ),
            )

        if len(recent_hour) >= self.max_per_hour:
            wait_sec = max(1, int(3600.0 - (current - recent_hour[0])) + 1)
            wait_min = max(1, (wait_sec + 59) // 60)
            return RateLimitResult(
                allowed=False,
                retry_after_seconds=wait_sec,
                remaining_minute=0,
                remaining_hour=0,
                updated_timestamps=recent_hour,
                message=(
                    f"Saatlik yapay zekâ sorgu sınırına ({self.max_per_hour} istek/saat) "
                    f"ulaştınız. Lütfen yaklaşık {wait_min} dakika sonra tekrar deneyin."
                ),
            )

        updated = recent_hour + [current]
        return RateLimitResult(
            allowed=True,
            retry_after_seconds=0,
            remaining_minute=max(0, self.max_per_minute - (len(recent_min) + 1)),
            remaining_hour=max(0, self.max_per_hour - len(updated)),
            updated_timestamps=updated,
            message="İstek onaylandı.",
        )
