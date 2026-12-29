"""Marka logosundan (assets/logo.png) Web, PWA ve FastAPI ikon setini üretir."""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
SOURCE_LOGO = BASE_DIR / "assets" / "logo.png"
WEB_PUBLIC = BASE_DIR / "web" / "public"
ASSETS_DIR = BASE_DIR / "assets"


def generate_icons() -> None:
    if not SOURCE_LOGO.exists():
        raise FileNotFoundError(f"Kaynak logo bulunamadı: {SOURCE_LOGO}")

    WEB_PUBLIC.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    with Image.open(SOURCE_LOGO) as img:
        rgba = img.convert("RGBA")

        # PNG ikon seti (PWA + Apple Touch + Marka Avatarı)
        targets = [
            (WEB_PUBLIC / "apple-touch-icon.png", 180),
            (WEB_PUBLIC / "icon-192.png", 192),
            (WEB_PUBLIC / "icon-512.png", 512),
            (WEB_PUBLIC / "avatar.png", 256),
            (ASSETS_DIR / "avatar.png", 256),
        ]
        for out_path, size in targets:
            resized = rgba.resize((size, size), Image.Resampling.LANCZOS)
            quantized = resized.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            quantized.save(out_path, format="PNG", optimize=True)

        # Çoklu boyutlu favicon.ico
        ico_path = WEB_PUBLIC / "favicon.ico"
        rgba.save(
            ico_path,
            format="ICO",
            sizes=[(16, 16), (32, 32), (48, 48)],
        )

    print("Marka ve PWA ikon seti başarıyla üretildi:")
    for p in (
        WEB_PUBLIC / "favicon.ico",
        WEB_PUBLIC / "apple-touch-icon.png",
        WEB_PUBLIC / "icon-192.png",
        WEB_PUBLIC / "icon-512.png",
        WEB_PUBLIC / "avatar.png",
        ASSETS_DIR / "avatar.png",
    ):
        print(f"  - {p.relative_to(BASE_DIR)} ({os.path.getsize(p):,} bayt)")


if __name__ == "__main__":
    generate_icons()
