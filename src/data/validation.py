# src/data/validation.py
"""Pandera tabanlı veri şema ve kalite doğrulama kapısı (MLOps Data Quality Gate).

Hem tarihsel eğitim veri setinin (`bist100_combined.csv.gz`) hem de Yahoo Finance'ten
çekilen canlı OHLCV ve hesaplanmış 24 teknik özniteliğin bütünlüğünü doğrular.
Bozuk, negatif fiyatlı, NaN/Inf içeren veya eksik sütunlu verilerin modele
sızmasını eğitim ve çıkarım aşamasında engeller.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

try:
    import pandera.pandas as pa
    from pandera.errors import SchemaError, SchemaErrors

    HAS_PANDERA = True
except ImportError:  # pragma: no cover
    try:
        import pandera as pa  # type: ignore[no-redef]
        from pandera.errors import SchemaError, SchemaErrors

        HAS_PANDERA = True
    except ImportError:
        pa = None  # type: ignore[assignment]
        SchemaError = Exception  # type: ignore[assignment,misc]
        SchemaErrors = Exception  # type: ignore[assignment,misc]
        HAS_PANDERA = False

try:
    from src.core import config
except ImportError:
    from src.core import config


REQUIRED_OHLCV_COLUMNS = ("Date", "ticker", "open", "high", "low", "close", "volume")


def _build_ohlcv_schema(strict_bounds: bool = True):
    """OHLCV veri çerçeveleri için Pandera DataFrameSchema oluşturur."""
    finite_check = pa.Check(
        lambda s: bool(np.isfinite(s.to_numpy(dtype=float)).all()),
        name="is_finite",
        error="Sayısal sütun sonlu (finite) olmalıdır.",
    )
    df_checks = []
    if strict_bounds:
        df_checks.append(
            pa.Check(
                lambda df: bool((df["high"] >= df["low"] - 1e-6).all()),
                name="high_ge_low",
                error="high fiyatı low fiyatından küçük olamaz.",
            )
        )

    return pa.DataFrameSchema(
        columns={
            "Date": pa.Column(nullable=False),
            "ticker": pa.Column(
                str,
                checks=pa.Check.str_length(min_value=1),
                nullable=False,
                coerce=True,
            ),
            "open": pa.Column(
                float,
                checks=[pa.Check.gt(0.0), finite_check],
                nullable=False,
                coerce=True,
            ),
            "high": pa.Column(
                float,
                checks=[pa.Check.gt(0.0), finite_check],
                nullable=False,
                coerce=True,
            ),
            "low": pa.Column(
                float,
                checks=[pa.Check.gt(0.0), finite_check],
                nullable=False,
                coerce=True,
            ),
            "close": pa.Column(
                float,
                checks=[pa.Check.gt(0.0), finite_check],
                nullable=False,
                coerce=True,
            ),
            "volume": pa.Column(
                float,
                checks=[pa.Check.ge(0.0), finite_check],
                nullable=False,
                coerce=True,
            ),
        },
        checks=df_checks,
        strict=False,
        coerce=False,
    )


def validate_ohlcv_frame(
    df: pd.DataFrame,
    context: str = "training",
    strict_bounds: bool = True,
) -> pd.DataFrame:
    """Ham OHLCV veri çerçevesini Pandera şemasıyla doğrular.

    Geçersiz veri tespit edildiğinde açıklayıcı Türkçe `ValueError` fırlatır.
    """
    if df is None or df.empty:
        raise ValueError(f"[{context}] OHLCV veri çerçevesi boş olamaz.")

    missing_cols = [c for c in REQUIRED_OHLCV_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"[{context}] Zorunlu OHLCV sütunları eksik: {', '.join(missing_cols)}")

    if not HAS_PANDERA:  # pragma: no cover
        return df

    schema = _build_ohlcv_schema(strict_bounds=strict_bounds)
    try:
        return schema.validate(df, lazy=False)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError(f"[{context}] Pandera OHLCV şema doğrulaması başarısız: {exc}") from exc


def validate_features_frame(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    context: str = "features",
) -> pd.DataFrame:
    """Model girdi özniteliklerini Pandera şemasıyla doğrular (NaN/Inf ve sınır kontrolleri)."""
    if df is None or df.empty:
        raise ValueError(f"[{context}] Öznitelik veri çerçevesi boş olamaz.")

    target_cols = list(feature_cols) if feature_cols is not None else list(config.FEATURES)
    missing_cols = [c for c in target_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"[{context}] Zorunlu model öznitelikleri eksik: {', '.join(missing_cols)}"
        )

    if not HAS_PANDERA:  # pragma: no cover
        return df

    finite_check = pa.Check(
        lambda s: bool(np.isfinite(s.to_numpy(dtype=float)).all()),
        name="is_finite",
        error="Öznitelik NaN veya sonsuz (Inf) değer içeremez.",
    )
    bounded_checks = {
        "rsi": [pa.Check.in_range(0.0, 100.0)],
        "day_of_week": [pa.Check.in_range(0, 6)],
        "month": [pa.Check.in_range(1, 12)],
    }

    columns_schema = {}
    for col in target_cols:
        checks = [finite_check] + bounded_checks.get(col, [])
        columns_schema[col] = pa.Column(
            float,
            checks=checks,
            nullable=False,
            coerce=True,
        )

    schema = pa.DataFrameSchema(columns=columns_schema, strict=False, coerce=False)
    try:
        return schema.validate(df, lazy=False)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError(
            f"[{context}] Pandera öznitelik şema doğrulaması başarısız: {exc}"
        ) from exc
