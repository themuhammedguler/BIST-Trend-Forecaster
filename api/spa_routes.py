"""React 19 SPA Web Terminali için FastAPI BFF (/api/v1/*) uçları.

7 çalışma alanının tamamı için tekil JSON sözleşmeleri, gizlilik dostu ziyaretçi
analitiği ve tam boy SMA 200 destekli grafik serileri sunar.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.core import config, rate_limiter, session_calendar
from src.data import features, live_market
from src.fundamental import fundamental_rag, kap_llm, kap_news
from src.mlops import diagnosis, drift, health_diagnostics, mlflow_tracking, tracker
from src.modeling import calibration, cross_sectional, explain, multi_horizon
from src.modeling import metadata as model_metadata
from src.quant import (
    backtest,
    hybrid_decision,
    patterns,
    portfolio_optimizer,
    risk_guard,
    risk_sizing,
    scanner,
    signals,
    simulator,
)
from src.services import visitor_analytics

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["SPA"])

_SCANNER_CACHE: dict[str, Any] = {"ts": 0.0, "payload": None, "response": None}
_SCANNER_CACHE_TTL_SEC = 120.0
_LIVE_QUOTES_CACHE: dict[str, Any] = {"ts": 0.0, "quotes": {}}
_LIVE_QUOTES_TTL_SEC = 45.0
_TICKER_INDEX_CACHE: dict[str, Any] = {
    "df_id": 0,
    "df_len": 0,
    "frames": {},
    "macro_df": pd.DataFrame(),
}
_ANALYSIS_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_ANALYSIS_CACHE_TTL_SEC = 60.0
_OOS_CACHE: dict[str, Any] = {"key": None, "oos_df": None, "xu_ret": None}
_WF_RESULT_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_WF_RESULT_CACHE_TTL_SEC = 120.0
_KAP_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_KAP_CACHE_TTL_SEC = 600.0
_MLOPS_GLOBAL_CACHE: dict[str, Any] = {"ts": 0.0, "payload": None}
_MLOPS_GLOBAL_TTL_SEC = 60.0
_LLM_LIMITER = rate_limiter.SlidingWindowRateLimiter(max_per_minute=4, max_per_hour=25)
_LLM_TIMESTAMPS: list[float] = []


def _get_cached_live_quotes(force_refresh: bool = False) -> dict[str, live_market.LiveQuote]:
    """Tüm BIST 100 canlı kotasyonlarını tek toplu çağrıda çekip 45 sn önbellekte tutar."""
    now = time.monotonic()
    if (
        not force_refresh
        and _LIVE_QUOTES_CACHE["quotes"]
        and (now - float(_LIVE_QUOTES_CACHE["ts"])) < _LIVE_QUOTES_TTL_SEC
    ):
        return _LIVE_QUOTES_CACHE["quotes"]
    try:
        quotes = live_market.fetch_live_quotes(config.TICKERS)
    except Exception:
        quotes = {}
    if quotes:
        _LIVE_QUOTES_CACHE["ts"] = now
        _LIVE_QUOTES_CACHE["quotes"] = quotes
    return _LIVE_QUOTES_CACHE["quotes"]


def _get_indexed_dataset(raw_df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Veri setini bir kez hisse koduna göre O(1) sözlüğe indeksler."""
    df_id = id(raw_df)
    df_len = len(raw_df)
    if _TICKER_INDEX_CACHE["df_id"] == df_id and _TICKER_INDEX_CACHE["df_len"] == df_len:
        return _TICKER_INDEX_CACHE["frames"], _TICKER_INDEX_CACHE["macro_df"]

    macro_tickers = {"XU100", "USDTRY", "XU100.IS", "USDTRY=X"}
    norm_col = raw_df["ticker"].astype(str).str.upper().str.replace(".IS", "", regex=False)
    is_macro = raw_df["ticker"].isin(macro_tickers)
    macro_df = raw_df[is_macro].copy()
    if not macro_df.empty:
        macro_df["Date"] = pd.to_datetime(macro_df["Date"])

    stock_df = raw_df[~is_macro].copy()
    stock_df["Date"] = pd.to_datetime(stock_df["Date"])
    stock_df["_norm_ticker"] = norm_col[~is_macro].values
    frames: dict[str, pd.DataFrame] = {}
    for sym, grp in stock_df.groupby("_norm_ticker", sort=False):
        frames[str(sym)] = grp.drop(columns=["_norm_ticker"]).sort_values("Date")

    _TICKER_INDEX_CACHE["df_id"] = df_id
    _TICKER_INDEX_CACHE["df_len"] = df_len
    _TICKER_INDEX_CACHE["frames"] = frames
    _TICKER_INDEX_CACHE["macro_df"] = macro_df
    return frames, macro_df


class PaperTradingRequest(BaseModel):
    ticker: str = Field(..., description="BIST 100 hisse kodu")
    initial_capital: float = Field(default=100_000.0, ge=1_000.0, le=50_000_000.0)
    threshold: float = Field(default=0.53, ge=0.50, le=0.70)
    cost_pct: float = Field(default=0.10, ge=0.0, le=1.0)
    months: int = Field(default=6, ge=1, le=24)
    ppf_annual_rate: float = Field(default=0.42, ge=0.0, le=1.5)
    use_hysteresis: bool = Field(default=True)
    use_ensemble: bool = Field(default=True)


class MacroShockRequest(BaseModel):
    ticker: str = Field(..., description="BIST 100 hisse kodu")
    usd_change_pct: float = Field(default=10.0, ge=-40.0, le=60.0)
    rate_change_bps: float = Field(default=250.0, ge=-1500.0, le=1500.0)
    oil_change_pct: float = Field(default=15.0, ge=-50.0, le=80.0)


class WalkForwardRequest(BaseModel):
    ticker: str = Field(..., description="Eşik/kalibrasyon analizi için hisse kodu")
    threshold: float = Field(default=0.54, ge=0.50, le=0.65)
    top_k: int = Field(default=5, ge=1, le=15)
    cost_bps: int = Field(default=10, ge=0, le=50)


class AnalyticsEventRequest(BaseModel):
    path: str = Field(default="/", max_length=256)
    view: str = Field(default="technical", max_length=64)
    referrer: str | None = Field(default=None, max_length=512)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _normalize_ticker(ticker: str) -> str:
    clean = ticker.strip().upper().replace(".IS", "")
    alias_map = {"KOZAL": "TRALT", "KOZAA": "TRMET", "IPEKE": "TRENJ"}
    return alias_map.get(clean, clean)


def _get_dataset_and_models():
    from api import main as api_main

    raw_df = api_main._load_dataset()
    primary = api_main._load_primary_model()
    if primary is None:
        raise HTTPException(status_code=503, detail="Birincil tahmin modeli yüklü değil.")
    ens = api_main._load_ensemble()
    horizons = api_main._load_horizon_models()
    return raw_df, primary, ens, horizons


def _extract_ticker_frames(
    raw_df: pd.DataFrame,
    norm_ticker: str,
    live: bool = False,
    tail_rows: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, live_market.LiveQuote | None, pd.DataFrame]:
    """Hisse için tam boy SMA 200 hesaplanabilecek genişlikte OHLCV ve öznitelik seti üretir."""
    frames, macro_df = _get_indexed_dataset(raw_df)
    base_frame = frames.get(norm_ticker)
    if base_frame is None or base_frame.empty:
        raise HTTPException(
            status_code=404,
            detail=f"'{norm_ticker}' hissesi BIST 100 veri setinde bulunamadı.",
        )

    ticker_df = base_frame.tail(tail_rows).reset_index(drop=True).copy()

    df_processed = features.add_features(
        ticker_df,
        macro_df=macro_df if not macro_df.empty else None,
        drop_incomplete_target=False,
    )
    if df_processed.empty:
        raise HTTPException(
            status_code=422, detail=f"'{norm_ticker}' için yeterli öznitelik üretilemedi."
        )

    live_q: live_market.LiveQuote | None = None
    if live:
        try:
            quotes = _get_cached_live_quotes()
            q = quotes.get(norm_ticker)
            if q is not None and live_market.is_live_frame_recent(ticker_df):
                live_q = q
                df_processed, ticker_df = live_market.apply_live_quote_to_frames(
                    df_processed,
                    ticker_df,
                    live_q,
                    macro_data=macro_df if not macro_df.empty else None,
                )
        except Exception as exc:
            logger.debug("Canlı kotasyon birleştirme atlandı (%s): %s", norm_ticker, exc)

    return df_processed, ticker_df, live_q, macro_df


@router.get("/meta/tickers")
def get_meta_tickers() -> dict[str, Any]:
    """BIST 100 hisse listesi, sektörler, chatbot bağlantısı ve aktif model özetini döner."""
    meta = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
    tickers = []
    sectors_set: set[str] = set()
    for full_t in config.TICKERS:
        code = full_t.replace(".IS", "")
        sec = config.get_ticker_sector(full_t)
        sectors_set.add(sec)
        tickers.append({"code": code, "full_code": full_t, "sector": sec})

    return {
        "tickers": tickers,
        "sectors": sorted(sectors_set),
        "ticker_count": len(tickers),
        "chatbot_url": config.FINANCIAL_CHATBOT_URL,
        "model_version": str(meta.get("version", "4.1")),
        "data_cutoff_date": meta.get("data_cutoff_date"),
        "test_accuracy": meta.get("test_accuracy"),
        "default_confidence": config.PROB_THRESHOLD_HIGH,
    }


@router.get("/ticker/{ticker}/analysis")
def get_ticker_analysis(
    ticker: str,
    confidence: float = Query(default=config.PROB_THRESHOLD_HIGH, ge=0.51, le=0.70),
    live: bool = Query(default=False),
    cost: float = Query(default=0.001, ge=0.0, le=0.01),
    use_kelly: bool = Query(default=False),
    ppf_rate: float = Query(default=0.42, ge=0.0, le=1.5),
) -> dict[str, Any]:
    """Teknik Tahmin & Grafikler çalışma alanı için tekil toplu analiz paketi."""
    norm = _normalize_ticker(ticker)
    raw_df, primary, ens, horizons_cached = _get_dataset_and_models()
    cache_key = (
        norm,
        round(float(confidence), 3),
        bool(live),
        round(float(cost), 4),
        bool(use_kelly),
        round(float(ppf_rate), 3),
        len(raw_df),
    )
    now_ts = time.monotonic()
    cached_entry = _ANALYSIS_CACHE.get(cache_key)
    if cached_entry is not None and (now_ts - cached_entry[0]) < _ANALYSIS_CACHE_TTL_SEC:
        return cached_entry[1]

    df_processed, full_df, live_q, _ = _extract_ticker_frames(
        raw_df, norm, live=live, tail_rows=520
    )

    prob_low, prob_high = signals.symmetric_band(confidence)
    input_data = df_processed.iloc[[-1]]
    X_pred = features.align_model_features(primary, input_data)
    prob = float(primary.predict_proba(X_pred)[0][1])
    sig = signals.classify_signal(prob, prob_low, prob_high)
    sig_int = 1 if sig == signals.UP else 0

    shock = risk_guard.detect_market_shock(df_macro=input_data, ticker_df=full_df)
    effective_prob = prob
    if shock.is_shock and sig == signals.UP:
        sig_int, effective_prob, guard_note = risk_guard.apply_risk_guard(1, prob, shock)
        signal_code = "SHOCK"
        signal_label = "NAKİT / ŞOK KORUMASI"
    else:
        guard_note = ""
        signal_code = {signals.UP: "UP", signals.NEUTRAL: "NEUTRAL", signals.DOWN: "DOWN"}[sig]
        signal_label = {
            signals.UP: "YÜKSELİŞ BEKLENTİSİ",
            signals.NEUTRAL: "NÖTR / BELİRSİZ PİYASA",
            signals.DOWN: "DÜŞÜŞ / ZAYIF TREND",
        }[sig]

    if live_q is not None and live_q.last_price > 0:
        curr_price = float(live_q.last_price)
        change_pct = float(live_q.change_pct)
    elif len(full_df) >= 2:
        curr_price = float(full_df["close"].iloc[-1])
        prev_price = float(full_df["close"].iloc[-2])
        change_pct = ((curr_price - prev_price) / prev_price) * 100.0 if prev_price > 0 else 0.0
    else:
        curr_price = float(full_df["close"].iloc[-1])
        change_pct = 0.0

    session_info = session_calendar.get_session_info(input_data["Date"].iloc[-1])
    report = fundamental_rag.fetch_fundamental_report(norm, api_url="", enrich_live_metrics=False)
    f_score = report.sentiment_score if report is not None else None
    h_dec = hybrid_decision.evaluate_hybrid_decision(
        ticker=norm,
        technical_prob=effective_prob,
        fundamental_score=f_score,
        prob_high=prob_high,
        prob_low=prob_low,
    )

    votes: dict[str, float] = {}
    if ens is not None and len(ens.models) >= 2:
        try:
            raw_votes = ens.predict_model_votes(input_data)
            votes = {k: round(float(v) * 100.0, 1) for k, v in raw_votes.items()}
        except Exception as exc:
            logger.debug("Ensemble oylama atlandı: %s", exc)

    audit_snap = tracker.get_ticker_audit_snapshot(norm, price_frame=full_df)

    # Çoklu Vade (1G / 5G / 20G) + %95 Koridor (bellekteki önbellekli modelleri kullan)
    mh_models = {"1d": primary, **(horizons_cached or {})}
    mh_res = multi_horizon.predict_horizons(
        mh_models, input_data, prob_low=prob_low, prob_high=prob_high
    )
    vol = (
        float(full_df["close"].pct_change(fill_method=None).tail(20).std())
        if len(full_df) >= 10
        else 0.02
    )
    if np.isnan(vol) or vol <= 0:
        vol = 0.02
    corridors = multi_horizon.calculate_expected_price_corridor(curr_price, vol)
    horizons_payload = []
    for key, title in (
        ("1d", "Yarınki Seans (1 Gün)"),
        ("5d", "Bu Hafta (5 Gün)"),
        ("20d", "Bu Ay (20 Gün)"),
    ):
        fc = mh_res.forecasts.get(key)
        corr = corridors.get(key, {"min": curr_price * 0.98, "max": curr_price * 1.02, "pct": 2.0})
        if fc is not None:
            horizons_payload.append(
                {
                    "key": key,
                    "title": title,
                    "probability_pct": round(float(fc.probability) * 100.0, 1),
                    "signal": int(fc.signal),
                    "label": fc.label,
                    "corridor_min": round(float(corr["min"]), 2),
                    "corridor_max": round(float(corr["max"]), 2),
                    "corridor_pct": round(float(corr["pct"]), 1),
                }
            )

    # Tam boy SMA 200 + SMA 50 (hissenin tüm 2018-2026 tarihsel serisi üzerinde)
    frames_map, _ = _get_indexed_dataset(raw_df)
    hist_base = frames_map.get(norm)
    chart_df = (
        hist_base.copy() if (hist_base is not None and not hist_base.empty) else full_df.copy()
    )
    chart_df["Date"] = pd.to_datetime(chart_df["Date"])
    if live_q is not None and live_q.last_price > 0 and not full_df.empty:
        last_live_dt = pd.to_datetime(full_df["Date"].iloc[-1])
        if last_live_dt > chart_df["Date"].iloc[-1]:
            chart_df = pd.concat([chart_df, full_df.iloc[[-1]]], ignore_index=True)
        else:
            idx_last = chart_df.index[-1]
            chart_df.at[idx_last, "close"] = float(full_df["close"].iloc[-1])
            chart_df.at[idx_last, "high"] = float(full_df["high"].iloc[-1])
            chart_df.at[idx_last, "low"] = float(full_df["low"].iloc[-1])
            if "volume" in full_df.columns:
                chart_df.at[idx_last, "volume"] = float(full_df["volume"].iloc[-1])

    chart_df["sma50"] = chart_df["close"].rolling(50, min_periods=1).mean()
    chart_df["sma200"] = chart_df["close"].rolling(200, min_periods=1).mean()
    visible = chart_df

    date_strs = visible["Date"].dt.strftime("%Y-%m-%d").tolist()
    opens = visible["open"].to_numpy(dtype=float)
    highs = visible["high"].to_numpy(dtype=float)
    lows = visible["low"].to_numpy(dtype=float)
    closes = visible["close"].to_numpy(dtype=float)
    vols = (
        visible["volume"].to_numpy(dtype=float)
        if "volume" in visible.columns
        else np.zeros(len(visible), dtype=float)
    )
    s50_arr = visible["sma50"].to_numpy(dtype=float)
    s200_arr = visible["sma200"].to_numpy(dtype=float)

    candles = []
    sma50_pts = []
    sma200_pts = []
    for d_str, o, h, lo, c, v, s50, s200 in zip(
        date_strs, opens, highs, lows, closes, vols, s50_arr, s200_arr
    ):
        candles.append(
            {
                "time": d_str,
                "open": round(_safe_float(o), 2),
                "high": round(_safe_float(h), 2),
                "low": round(_safe_float(lo), 2),
                "close": round(_safe_float(c), 2),
                "volume": round(_safe_float(v), 0),
            }
        )
        sma50_pts.append({"time": d_str, "value": round(_safe_float(s50), 2)})
        sma200_pts.append({"time": d_str, "value": round(_safe_float(s200), 2)})

    sr = patterns.calculate_support_resistance(full_df)
    exits = patterns.calculate_atr_exit_levels(full_df)
    levels = {
        "r1": round(sr.resistance_1, 2) if sr else None,
        "pivot": round(sr.pivot, 2) if sr else None,
        "s1": round(sr.support_1, 2) if sr else None,
        "stop_loss": round(exits.stop_loss, 2) if exits else None,
        "stop_loss_pct": round(exits.stop_loss_pct, 1) if exits else None,
        "take_profit_1": round(exits.take_profit_1, 2) if exits else None,
        "take_profit_1_pct": round(exits.take_profit_1_pct, 1) if exits else None,
    }

    # Top-8 TreeSHAP
    explanation, base_prob = explain.explain_prediction(primary, X_pred)
    shap_summary = explain.summarize_drivers(explanation, norm)
    max_drivers = 8
    shap_items = []
    if len(explanation) > max_drivers:
        top_exp = explanation.iloc[:max_drivers]
        other_cnt = len(explanation) - max_drivers
        other_imp = float(explanation.iloc[max_drivers:]["impact"].sum() * 100.0)
        for _, er in top_exp.iterrows():
            f_name = str(er["feature"])
            shap_items.append(
                {
                    "feature": f_name,
                    "label": explain.FEATURE_LABELS.get(f_name, f_name),
                    "impact_pct": round(float(er["impact"]) * 100.0, 2),
                }
            )
        shap_items.append(
            {
                "feature": "other",
                "label": f"Diğer {other_cnt} Gösterge",
                "impact_pct": round(other_imp, 2),
            }
        )
    else:
        for _, er in explanation.iterrows():
            f_name = str(er["feature"])
            shap_items.append(
                {
                    "feature": f_name,
                    "label": explain.FEATURE_LABELS.get(f_name, f_name),
                    "impact_pct": round(float(er["impact"]) * 100.0, 2),
                }
            )

    # 6 Aylık Backtest (+ Kelly + PPF)
    bt_frame = df_processed[["Date", "close"] + config.FEATURES].copy()
    bt_window = backtest.recent_window(bt_frame, months=6)
    bt_probs = primary.predict_proba(features.align_model_features(primary, bt_window))[:, 1]
    bt_res = backtest.run_backtest(bt_window, bt_probs, threshold=prob_high, cost=cost)
    bt_kelly = (
        backtest.run_backtest(bt_window, bt_probs, threshold=prob_high, cost=cost, sizing="kelly")
        if use_kelly
        else None
    )

    n_bt = len(bt_res.curve)
    daily_ppf = (1.0 + max(0.0, ppf_rate)) ** (1.0 / 252.0) - 1.0
    ppf_cum_pct = (((1.0 + daily_ppf) ** np.arange(n_bt, dtype=float)) - 1.0) * 100.0

    bt_curve = []
    for i, idx_dt in enumerate(bt_res.curve.index):
        pt = {
            "date": pd.to_datetime(idx_dt).strftime("%Y-%m-%d"),
            "strategy_pct": round(_safe_float(bt_res.curve["strategy"].iloc[i]) * 100.0, 2),
            "buy_hold_pct": round(_safe_float(bt_res.curve["buy_hold"].iloc[i]) * 100.0, 2),
            "ppf_pct": round(float(ppf_cum_pct[i]), 2),
        }
        if bt_kelly is not None:
            pt["kelly_pct"] = round(_safe_float(bt_kelly.curve["strategy"].iloc[i]) * 100.0, 2)
        bt_curve.append(pt)

    def _row_dict(name: str, stats: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": name,
            "total_return_pct": round(_safe_float(stats["total_return"]) * 100.0, 2),
            "sharpe": round(_safe_float(stats["sharpe"]), 2),
            "max_drawdown_pct": round(_safe_float(stats["max_drawdown"]) * 100.0, 2),
            "win_rate_pct": round(_safe_float(stats["win_rate"]) * 100.0, 1),
            "profit_factor": round(_safe_float(stats["profit_factor"]), 2),
            "cagr_pct": round(_safe_float(stats["cagr"]) * 100.0, 1),
            "sortino": round(_safe_float(stats["sortino"]), 2),
            "calmar": round(_safe_float(stats["calmar"]), 2),
        }

    bt_rows = [_row_dict("Model Stratejisi", bt_res.strategy)]
    if bt_kelly is not None:
        bt_rows.append(_row_dict("Model (Kelly Dinamik)", bt_kelly.strategy))
    bt_rows.append(_row_dict("Al ve Tut", bt_res.buy_hold))

    ppf_final_pct = float(ppf_cum_pct[-1]) if len(ppf_cum_pct) > 0 else 0.0
    strat_ret_pct = round(_safe_float(bt_res.strategy["total_return"]) * 100.0, 2)
    ppf_alpha_pct = round(strat_ret_pct - ppf_final_pct, 2)

    meta_bt = model_metadata.load_metadata(config.MODEL_META_PATH) or {}

    result_payload = {
        "ticker": norm,
        "sector": config.get_ticker_sector(f"{norm}.IS"),
        "as_of_date": pd.to_datetime(input_data["Date"].iloc[0]).strftime("%Y-%m-%d"),
        "session_badge": session_info.badge_text,
        "next_session": session_info.next_session_str,
        "weekend_notice": session_info.weekend_notice,
        "current_price": round(curr_price, 2),
        "change_pct": round(change_pct, 2),
        "live_quote": (
            {
                "last_price": round(live_q.last_price, 2),
                "change_pct": round(live_q.change_pct, 2),
                "high": round(live_q.high, 2),
                "low": round(live_q.low, 2),
                "open": round(live_q.open_price, 2),
                "volume": round(live_q.volume, 0),
            }
            if live_q is not None
            else None
        ),
        "signal_code": signal_code,
        "signal_label": signal_label,
        "probability_up_pct": round(prob * 100.0, 1),
        "effective_probability_pct": round(effective_prob * 100.0, 1),
        "shock_assessment": {
            "is_shock": bool(shock.is_shock),
            "severity": shock.severity,
            "reasons": list(shock.reasons),
            "guard_note": guard_note,
        },
        "hybrid_decision": {
            "verdict": h_dec.verdict,
            "badge": h_dec.badge,
            "composite_score": round(float(h_dec.composite_score), 1),
            "alignment": h_dec.alignment,
            "summary": h_dec.summary,
            "technical_prob_pct": round(float(h_dec.technical_prob) * 100.0, 1),
            "fundamental_score": h_dec.fundamental_score,
        },
        "ensemble_votes": votes,
        "audit_snapshot": audit_snap,
        "horizons": horizons_payload,
        "confluence": {
            "score": round(float(mh_res.confluence_score), 2),
            "label": mh_res.confluence_label,
            "summary": mh_res.summary,
        },
        "chart": {
            "candles": candles,
            "sma50": sma50_pts,
            "sma200": sma200_pts,
            "levels": levels,
        },
        "shap": {
            "base_prob_pct": round(float(base_prob) * 100.0, 1),
            "final_prob_pct": round(prob * 100.0, 1),
            "summary": shap_summary,
            "items": shap_items,
        },
        "indicators": {
            "rsi": round(_safe_float(input_data["rsi"].iloc[0]), 2),
            "macd": round(_safe_float(input_data["macd"].iloc[0]), 2),
            "sma_10": round(_safe_float(input_data["sma_10"].iloc[0]), 2),
            "sma_50": round(_safe_float(input_data["sma_50"].iloc[0]), 2),
            "sma_200": round(_safe_float(visible["sma200"].iloc[-1]), 2),
            "volatility": round(_safe_float(input_data["volatility"].iloc[0]), 4),
        },
        "backtest": {
            "months": 6,
            "cutoff_date": meta_bt.get("data_cutoff_date"),
            "curve": bt_curve,
            "rows": bt_rows,
            "ppf_return_pct": round(ppf_final_pct, 2),
            "ppf_alpha_pct": ppf_alpha_pct,
            "exposure_pct": round(float(bt_res.exposure) * 100.0, 1),
            "trades": int(bt_res.trades),
        },
    }
    if len(_ANALYSIS_CACHE) >= 64:
        _ANALYSIS_CACHE.clear()
    _ANALYSIS_CACHE[cache_key] = (now_ts, result_payload)
    return result_payload


def _score_from_historical_csv(
    raw_df: pd.DataFrame,
    model: Any,
    live_quotes: dict[str, live_market.LiveQuote] | None = None,
    scanner_model: Any | None = None,
) -> pd.DataFrame:
    """Son 120 bar + güncel canlı kotasyonlarla BIST 100 taramasını hızlıca üretir."""
    frames, macro_df = _get_indexed_dataset(raw_df)
    today_tr = pd.Timestamp.now(tz="Europe/Istanbul").tz_localize(None).normalize()

    chunks: list[pd.DataFrame] = []
    for sym, grp in frames.items():
        sub = grp.tail(120).copy()
        if live_quotes:
            q = live_quotes.get(sym)
            if q is not None and q.last_price > 0 and live_market.is_live_frame_recent(sub):
                last_dt = pd.to_datetime(sub["Date"].iloc[-1]).normalize()
                proj_vol = live_market.project_intraday_volume(q.volume)
                if today_tr > last_dt and today_tr.weekday() < 5:
                    new_row = sub.iloc[[-1]].copy()
                    new_row["Date"] = today_tr
                    new_row["open"] = q.open_price if q.open_price > 0 else q.last_price
                    new_row["high"] = q.high if q.high > 0 else q.last_price
                    new_row["low"] = q.low if q.low > 0 else q.last_price
                    new_row["close"] = q.last_price
                    new_row["volume"] = proj_vol if proj_vol > 0 else new_row["volume"].iloc[0]
                    sub = pd.concat([sub, new_row], ignore_index=True)
                else:
                    idx = sub.index[-1]
                    sub.at[idx, "close"] = q.last_price
                    if q.high > 0:
                        sub.at[idx, "high"] = max(float(sub.at[idx, "high"]), q.high)
                    if q.low > 0:
                        sub.at[idx, "low"] = min(float(sub.at[idx, "low"]), q.low)
                    if proj_vol > 0:
                        sub.at[idx, "volume"] = proj_vol
        chunks.append(sub)

    if not chunks:
        return pd.DataFrame()

    stock_df = pd.concat(chunks, ignore_index=True)
    macro_recent = (
        macro_df.sort_values("Date").groupby("ticker").tail(160).copy()
        if not macro_df.empty
        else None
    )
    if (
        macro_recent is not None
        and not macro_recent.empty
        and live_quotes
        and today_tr.weekday() < 5
    ):
        xu_mask = macro_recent["ticker"].isin(["XU100", "XU100.IS"])
        if xu_mask.any():
            xu_sub = macro_recent[xu_mask].sort_values("Date")
            last_xu_dt = pd.to_datetime(xu_sub["Date"].iloc[-1]).normalize()
            if today_tr > last_xu_dt:
                xu_q = live_quotes.get("XU100")
                if xu_q is not None and xu_q.last_price > 0:
                    live_xu_close = float(xu_q.last_price)
                else:
                    chgs = [q.change_pct for q in live_quotes.values() if np.isfinite(q.change_pct)]
                    med_ret = (float(np.median(chgs)) / 100.0) if chgs else 0.0
                    live_xu_close = float(xu_sub["close"].iloc[-1]) * (1.0 + med_ret)
                new_xu = xu_sub.iloc[[-1]].copy()
                new_xu["Date"] = today_tr
                new_xu["close"] = live_xu_close
                macro_recent = pd.concat([macro_recent, new_xu], ignore_index=True)

    feat_df = features.add_features(stock_df, macro_df=macro_recent, drop_incomplete_target=False)
    latest = feat_df.sort_values("Date").groupby("ticker").tail(1).copy()
    if scanner_model is not None:
        probs = cross_sectional.score_cross_sectional_snapshot(latest, scanner_model)
    else:
        X_all = features.align_model_features(model, latest)
        probs = model.predict_proba(X_all)[:, 1]
    cs_sig = cross_sectional.compute_cross_sectional_signals(
        probs, z_threshold=cross_sectional.DEFAULT_Z_THRESHOLD
    )
    latest["_prob"] = probs
    latest["_z_score"] = cs_sig["z_score"].to_numpy()
    latest["percentile"] = cs_sig["percentile"].to_numpy()
    latest["signal_code"] = cs_sig["signal_code"].to_numpy()

    records = []
    for _, row in latest.iterrows():
        sym = str(row["ticker"]).upper().replace(".IS", "")
        full_t = f"{sym}.IS"
        prob = float(row["_prob"])
        z_val = float(row["_z_score"])
        pct_rank = float(row["percentile"])
        sig_code = str(row["signal_code"])
        price = _safe_float(row["close"])
        q = live_quotes.get(sym) if live_quotes else None
        if q is not None and q.last_price > 0:
            price = float(q.last_price)
            chg = float(q.change_pct)
        else:
            chg = _safe_float(row.get("lag_1_ret", 0.0)) * 100.0
        vol = _safe_float(row.get("volatility", 0.25), 0.25)
        records.append(
            {
                "Hisse": sym,
                "Sektör": config.get_ticker_sector(full_t),
                "ticker_code": full_t,
                "Son Fiyat (TL)": round(price, 2),
                "Günlük Değişim (%)": round(chg, 2),
                "Yükseliş Olasılığı (%)": round(prob * 100.0, 1),
                "Tahmin": "YUKARI"
                if sig_code == signals.UP
                else ("DÜŞÜŞ" if sig_code == signals.DOWN else "NÖTR"),
                "_prob": prob,
                "_z_score": round(z_val, 2),
                "percentile": round(pct_rank, 1),
                "signal_code": sig_code,
                "_volatility": vol,
                "volatility": round(vol, 4),
            }
        )
    df_scan = pd.DataFrame(records)
    if not df_scan.empty:
        df_scan.sort_values(by="_prob", ascending=False, inplace=True)
        df_scan.reset_index(drop=True, inplace=True)
    return df_scan


@router.get("/scanner")
def get_market_scanner(
    refresh: bool = Query(default=False),
    capital: float = Query(default=100_000.0, ge=1_000.0, le=50_000_000.0),
    max_weight: float = Query(default=0.35, ge=0.15, le=0.60),
    live: bool = Query(default=False),
) -> dict[str, Any]:
    """BIST 100 Piyasa Fırsat Radarı, canlı nabız, sektör özeti ve Markowitz/Kelly dağılımı."""
    now = time.monotonic()
    is_default_params = (
        abs(capital - 100_000.0) < 1e-3 and abs(max_weight - 0.35) < 1e-4 and not live
    )
    if (
        not refresh
        and is_default_params
        and _SCANNER_CACHE["response"] is not None
        and (now - float(_SCANNER_CACHE["ts"])) < _SCANNER_CACHE_TTL_SEC
    ):
        return _SCANNER_CACHE["response"]

    from api import main as api_main

    raw_df, primary, ens, _ = _get_dataset_and_models()
    active_model = ens if (ens is not None and len(ens.models) >= 2) else primary
    scanner_model = api_main._load_scanner_model()

    if (
        not refresh
        and not live
        and _SCANNER_CACHE["payload"] is not None
        and (now - float(_SCANNER_CACHE["ts"])) < _SCANNER_CACHE_TTL_SEC
    ):
        scan_df, failed, pulse = _SCANNER_CACHE["payload"]
    else:
        pulse_quotes = _get_cached_live_quotes(force_refresh=refresh)

        if live:
            scan_df, failed = scanner.scan_market(
                config.TICKERS,
                active_model,
                include_macro=True,
                scanner_model=scanner_model,
            )
            if scan_df.empty:
                scan_df = _score_from_historical_csv(
                    raw_df, active_model, live_quotes=pulse_quotes, scanner_model=scanner_model
                )
                failed = []
        else:
            scan_df = _score_from_historical_csv(
                raw_df, active_model, live_quotes=pulse_quotes, scanner_model=scanner_model
            )
            failed = []

        sorted_q = sorted(pulse_quotes.values(), key=lambda x: x.change_pct, reverse=True)
        pulse = {
            "gainers": [
                {
                    "ticker": q.ticker,
                    "price": round(q.last_price, 2),
                    "change_pct": round(q.change_pct, 2),
                }
                for q in sorted_q[:4]
            ],
            "losers": [
                {
                    "ticker": q.ticker,
                    "price": round(q.last_price, 2),
                    "change_pct": round(q.change_pct, 2),
                }
                for q in reversed(sorted_q[-4:])
            ],
        }
        _SCANNER_CACHE["ts"] = now
        _SCANNER_CACHE["payload"] = (scan_df, failed, pulse)

    top_bull, top_bear = scanner.top_and_bottom(scan_df, n=5)
    mpt = portfolio_optimizer.compute_markowitz_allocation(
        scan_df, max_tickers=5, total_capital=capital, max_weight=max_weight, raw_df=raw_df
    )
    kelly_df = risk_sizing.calculate_portfolio_allocation(scan_df, max_tickers=5)

    def _serialize_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for _, r in df.iterrows():
            raw_prob = _safe_float(r.get("_prob"), _safe_float(r["Yükseliş Olasılığı (%)"]) / 100.0)
            sig = str(r.get("signal_code") or "")
            if sig not in (signals.UP, signals.DOWN, signals.NEUTRAL):
                sig = signals.classify_signal(
                    raw_prob, config.PROB_THRESHOLD_LOW, config.PROB_THRESHOLD_HIGH
                )
            sig_label = (
                "Yükseliş" if sig == signals.UP else ("Düşüş" if sig == signals.DOWN else "Nötr")
            )
            out.append(
                {
                    "ticker": str(r["Hisse"]),
                    "sector": str(r["Sektör"]),
                    "price": round(_safe_float(r["Son Fiyat (TL)"]), 2),
                    "change_pct": round(_safe_float(r["Günlük Değişim (%)"]), 2),
                    "prob_pct": round(_safe_float(r["Yükseliş Olasılığı (%)"]), 1),
                    "z_score": round(_safe_float(r.get("_z_score", 0.0)), 2),
                    "percentile": round(_safe_float(r.get("percentile", 50.0)), 1),
                    "signal": sig_label,
                }
            )
        return out

    rows_serialized = _serialize_rows(scan_df)
    bull_cnt = sum(1 for r in rows_serialized if r["signal"] == "Yükseliş")
    bear_cnt = sum(1 for r in rows_serialized if r["signal"] == "Düşüş")
    neu_cnt = len(rows_serialized) - bull_cnt - bear_cnt
    avg_prob_pct = (
        round(sum(r["prob_pct"] for r in rows_serialized) / len(rows_serialized), 1)
        if rows_serialized
        else 50.0
    )
    regime_label = (
        "Fırsat Ağırlıklı Kesit"
        if bull_cnt > bear_cnt * 1.25
        else (
            "Seçici / Temkinli Kesit" if bear_cnt > bull_cnt * 1.25 else "Dengeli Kesitsel Dağılım"
        )
    )

    sector_summary = []
    if not scan_df.empty:
        for sec, grp in scan_df.groupby("Sektör"):
            sector_summary.append(
                {
                    "sector": str(sec),
                    "count": int(len(grp)),
                    "avg_prob_pct": round(float(grp["Yükseliş Olasılığı (%)"].mean()), 1),
                    "avg_change_pct": round(float(grp["Günlük Değişim (%)"].mean()), 2),
                }
            )
        sector_summary.sort(key=lambda x: x["avg_prob_pct"], reverse=True)

    dist_stats = (
        cross_sectional.compute_distribution_stats(
            scan_df["_prob"].to_numpy(), z_threshold=cross_sectional.DEFAULT_Z_THRESHOLD
        )
        if not scan_df.empty and "_prob" in scan_df.columns
        else cross_sectional.compute_distribution_stats([])
    )

    response_payload = {
        "pulse": pulse,
        "breadth": {
            "bull": bull_cnt,
            "neutral": neu_cnt,
            "bear": bear_cnt,
            "avg_prob_pct": avg_prob_pct,
            "regime_label": regime_label,
            "z_threshold": cross_sectional.DEFAULT_Z_THRESHOLD,
        },
        "distribution": dist_stats,
        "rows": rows_serialized,
        "top_bull": _serialize_rows(top_bull),
        "top_bear": _serialize_rows(top_bear),
        "sectors": sector_summary,
        "failed": failed,
        "markowitz": {
            "expected_annual_return_pct": round(mpt.expected_annual_return * 100.0, 1),
            "annual_volatility_pct": round(mpt.annual_volatility * 100.0, 1),
            "sharpe_ratio": round(mpt.sharpe_ratio, 2),
            "allocations": mpt.allocation_table.to_dict(orient="records")
            if not mpt.allocation_table.empty
            else [],
        },
        "kelly": kelly_df.to_dict(orient="records") if not kelly_df.empty else [],
    }
    if is_default_params:
        _SCANNER_CACHE["response"] = response_payload
    return response_payload


@router.get("/ticker/{ticker}/risk-desk")
def get_risk_desk(ticker: str) -> dict[str, Any]:
    """Risk Masası & Teknik Detaylar çalışma alanı için gruplanmış risk/gösterge paketi."""
    norm = _normalize_ticker(ticker)
    raw_df, primary, _, _ = _get_dataset_and_models()
    df_processed, full_df, _, macro_df = _extract_ticker_frames(
        raw_df, norm, live=False, tail_rows=320
    )

    input_data = df_processed.iloc[[-1]]
    X_pred = features.align_model_features(primary, input_data)
    prob = float(primary.predict_proba(X_pred)[0][1])
    curr_price = float(full_df["close"].iloc[-1])

    sr = patterns.calculate_support_resistance(full_df)
    exits = patterns.calculate_atr_exit_levels(full_df)
    adx_val = patterns.calculate_adx(full_df) if hasattr(patterns, "calculate_adx") else None
    detected_patterns = patterns.detect_candlestick_patterns(full_df)

    sma50 = float(full_df["close"].rolling(50, min_periods=1).mean().iloc[-1])
    sma200 = float(full_df["close"].rolling(200, min_periods=1).mean().iloc[-1])
    cross_status = (
        "Golden Cross (SMA 50 > SMA 200)" if sma50 >= sma200 else "Death Cross (SMA 50 < SMA 200)"
    )

    rr_ratio = None
    rr_label = "Nötr"
    upside_tl = 0.0
    downside_tl = 0.0
    if sr is not None:
        upside_tl = round(sr.resistance_1 - curr_price, 2)
        downside_tl = round(curr_price - sr.support_1, 2)
        if downside_tl > 0:
            rr_ratio = round(max(0.0, upside_tl) / downside_tl, 2)
            rr_label = "CAZİP" if rr_ratio >= 1.5 else ("DENGELİ" if rr_ratio >= 1.0 else "ZAYIF")

    recent_high = float(full_df["high"].tail(60).max())
    recent_low = float(full_df["low"].tail(60).min())
    fib_span = recent_high - recent_low
    fib = {
        "fib_382": round(recent_high - 0.382 * fib_span, 2),
        "fib_500": round(recent_high - 0.500 * fib_span, 2),
        "fib_618": round(recent_high - 0.618 * fib_span, 2),
    }

    kelly_rec = risk_sizing.recommend_position_size(
        ticker=norm,
        prob=prob,
        volatility=_safe_float(input_data["volatility"].iloc[0], 0.25),
    )

    macro_summary = {}
    for m_sym, key in (("XU100", "xu100"), ("USDTRY", "usdtry")):
        sub = macro_df[
            macro_df["ticker"]
            .astype(str)
            .str.upper()
            .str.replace(".IS", "", regex=False)
            .str.replace("=X", "", regex=False)
            == m_sym
        ].sort_values("Date")
        if len(sub) >= 2:
            last_c = float(sub["close"].iloc[-1])
            prev_c = float(sub["close"].iloc[-2])
            chg = ((last_c - prev_c) / prev_c) * 100.0 if prev_c > 0 else 0.0
            macro_summary[key] = {"close": round(last_c, 2), "change_pct": round(chg, 2)}

    return {
        "ticker": norm,
        "current_price": round(curr_price, 2),
        "trend": {
            "adx": round(float(adx_val), 1) if adx_val is not None else None,
            "trend_strength": (
                "GÜÇLÜ TREND"
                if (adx_val or 0) >= 25
                else ("ORTA TREND" if (adx_val or 0) >= 18 else "YATAY")
            ),
            "cross_status": cross_status,
            "sma_50": round(sma50, 2),
            "sma_200": round(sma200, 2),
        },
        "pivot": {
            "r2": round(sr.resistance_2, 2) if sr else None,
            "r1": round(sr.resistance_1, 2) if sr else None,
            "pivot": round(sr.pivot, 2) if sr else None,
            "s1": round(sr.support_1, 2) if sr else None,
            "s2": round(sr.support_2, 2) if sr else None,
        },
        "risk_reward": {
            "ratio": rr_ratio,
            "label": rr_label,
            "upside_tl": upside_tl,
            "downside_tl": -abs(downside_tl),
        },
        "fibonacci": fib,
        "atr_exits": (
            {
                "atr_14": round(exits.atr, 2),
                "stop_loss": round(exits.stop_loss, 2),
                "stop_loss_pct": round(exits.stop_loss_pct, 1),
                "tp1": round(exits.take_profit_1, 2),
                "tp1_pct": round(exits.take_profit_1_pct, 1),
                "tp2": round(exits.take_profit_2, 2),
                "tp2_pct": round(exits.take_profit_2_pct, 1),
            }
            if exits
            else None
        ),
        "patterns": [
            {
                "name": p.name,
                "signal": p.label or p.direction,
                "description": p.description,
                "strength": getattr(p, "strength", "Orta"),
            }
            for p in detected_patterns
        ],
        "macro": macro_summary,
        "kelly": {
            "recommended_pct": round(float(kelly_rec.position_size) * 100.0, 1),
            "full_kelly_pct": round(float(kelly_rec.kelly_raw) * 100.0, 1),
            "risk_level": kelly_rec.risk_level,
            "rationale": kelly_rec.summary_note,
        },
    }


@router.get("/ticker/{ticker}/fundamental")
def get_fundamental(
    ticker: str,
    peer: str = Query(default="AKBNK"),
    growth_rate: float = Query(default=15.0, ge=0.0, le=50.0),
    discount_rate: float = Query(default=24.0, ge=8.0, le=60.0),
) -> dict[str, Any]:
    """Kantitatif Karne, Bilanço Özeti ve Eşler Arası (Peer) Rakip Kıyaslama."""
    norm = _normalize_ticker(ticker)
    peer_norm = _normalize_ticker(peer)
    quant = fundamental_rag.fetch_quant_metrics(
        norm, growth_rate_pct=growth_rate, discount_rate_pct=discount_rate, api_url=""
    )
    report = fundamental_rag.fetch_fundamental_report(norm, api_url="", enrich_live_metrics=False)
    peer_comp = fundamental_rag.fetch_peer_comparison(norm, peer_norm, api_url="")

    return {
        "ticker": norm,
        "peer": peer_norm,
        "quant": quant,
        "report": (
            {
                "company_name": report.company_name,
                "report_date": report.report_date,
                "badge": report.badge,
                "sentiment_score": report.sentiment_score,
                "summary": report.fundamental_summary,
                "pe_ratio": report.key_metrics.pe_ratio,
                "pb_ratio": report.key_metrics.pb_ratio,
                "net_profit_margin_trend": report.key_metrics.net_profit_margin_trend,
                "debt_to_equity": report.key_metrics.debt_to_equity,
                "catalysts": report.catalysts,
                "risk_factors": report.risk_factors,
            }
            if report is not None
            else None
        ),
        "peer_comparison": peer_comp,
    }


@router.get("/ticker/{ticker}/kap")
def get_kap_news(ticker: str) -> dict[str, Any]:
    """KAP bildirimleri ve hız sınırlayıcı korumalı duygu analizi (10 dk TTL önbellekli)."""
    global _LLM_TIMESTAMPS
    norm = _normalize_ticker(ticker)
    now_k = time.monotonic()
    cached_k = _KAP_CACHE.get(norm)
    if cached_k is not None and (now_k - cached_k[0]) < _KAP_CACHE_TTL_SEC:
        return cached_k[1]

    report = fundamental_rag.fetch_fundamental_report(norm, api_url="", enrich_live_metrics=False)
    disclosures = kap_news.fetch_latest_disclosures(norm, limit=6)
    has_signal = any(d.category != kap_news.EventCategory.NEUTRAL for d in disclosures)
    if (not disclosures or not has_signal) and report is not None and report.recent_disclosures:
        disclosures = fundamental_rag.convert_disclosures_to_kap(norm, report.recent_disclosures)

    rl = _LLM_LIMITER.check_and_consume(_LLM_TIMESTAMPS)
    _LLM_TIMESTAMPS = rl.updated_timestamps
    if rl.allowed:
        analysis = kap_llm.analyze_disclosures_with_llm(norm, disclosures)
    else:
        analysis = kap_llm.analyze_disclosures_with_llm(norm, disclosures, api_key="")

    payload = {
        "ticker": norm,
        "badge": analysis.badge,
        "impact_score": round(float(analysis.impact_score), 2),
        "provider": analysis.provider,
        "summary": analysis.summary,
        "bullets": list(analysis.bullets),
        "disclosures": [
            {
                "date": d.publish_date,
                "category": d.event_type,
                "badge": d.badge,
                "title": d.title,
            }
            for d in disclosures
        ],
    }
    if len(_KAP_CACHE) >= 100:
        _KAP_CACHE.clear()
    _KAP_CACHE[norm] = (now_k, payload)
    return payload


@router.post("/simulation/paper-trading")
def run_paper_trading(req: PaperTradingRequest) -> dict[str, Any]:
    """TL Bazlı Sanal Portföy Simülasyonu (Model vs. Al-Tut vs. PPF Alpha + Histerezis)."""
    norm = _normalize_ticker(req.ticker)
    raw_df, primary, ens, _ = _get_dataset_and_models()
    active_model = (
        ens if (req.use_ensemble and ens is not None and len(ens.models) >= 2) else primary
    )
    df_processed, _, _, _ = _extract_ticker_frames(raw_df, norm, live=False, tail_rows=520)

    window = backtest.recent_window(
        df_processed[["Date", "close"] + config.FEATURES], months=req.months
    )
    probs = active_model.predict_proba(features.align_model_features(active_model, window))[:, 1]
    exit_thr = round(max(0.40, req.threshold - 0.05), 2) if req.use_hysteresis else None
    res = simulator.simulate_investment(
        window,
        probs,
        threshold=req.threshold,
        initial_capital=req.initial_capital,
        cost=req.cost_pct / 100.0,
        ppf_annual_rate=req.ppf_annual_rate,
        exit_threshold=exit_thr,
    )
    if res is None:
        raise HTTPException(status_code=422, detail="Simülasyon için yeterli veri bulunamadı.")

    timeline = []
    for _, row in res.daily_timeline.iterrows():
        timeline.append(
            {
                "date": pd.to_datetime(row["Date"]).strftime("%Y-%m-%d"),
                "portfolio_value": round(_safe_float(row["portfolio_value"]), 2),
                "buy_hold_value": round(_safe_float(row["buy_hold_value"]), 2),
                "ppf_value": round(_safe_float(row["ppf_value"]), 2),
            }
        )

    return {
        "ticker": norm,
        "use_hysteresis": req.use_hysteresis,
        "exit_threshold": exit_thr,
        "initial_capital": res.initial_capital,
        "final_value": res.final_value,
        "net_profit_tl": res.net_profit_tl,
        "total_return_pct": res.total_return_pct,
        "buy_hold_final_value": res.buy_hold_final_value,
        "buy_hold_return_pct": res.buy_hold_return_pct,
        "alpha_tl": res.alpha_tl,
        "alpha_pct": round(res.total_return_pct - res.buy_hold_return_pct, 2),
        "ppf_final_value": res.ppf_final_value,
        "ppf_return_pct": res.ppf_return_pct,
        "ppf_alpha_tl": res.ppf_alpha_tl,
        "ppf_alpha_pct": res.ppf_alpha_pct,
        "total_commission_paid": res.total_commission_paid,
        "trades_count": res.trades_count,
        "win_rate_pct": round(res.win_rate * 100.0, 1),
        "max_drawdown_pct": res.max_drawdown_pct,
        "timeline": timeline,
    }


@router.post("/simulation/macro-shock")
def run_macro_shock(req: MacroShockRequest) -> dict[str, Any]:
    """Makroekonomik Şok & Tornado Duyarlılık Simülasyonu."""
    norm = _normalize_ticker(req.ticker)
    res = fundamental_rag.fetch_macro_stress_test(
        norm,
        usd_change_pct=req.usd_change_pct,
        rate_change_bps=req.rate_change_bps,
        oil_change_pct=req.oil_change_pct,
        api_url="",
    )
    sc = res["scenarios"]
    tornado = [
        {
            "factor": f"USD/TRY ({req.usd_change_pct:+.0f}%)",
            "impact_pct": sc["usd_try"]["impact_pct"],
            "driver": sc["usd_try"]["driver"],
        },
        {
            "factor": f"Politika Faizi ({req.rate_change_bps:+.0f} bps)",
            "impact_pct": sc["interest_rate"]["impact_pct"],
            "driver": sc["interest_rate"]["driver"],
        },
        {
            "factor": f"Brent Petrol ({req.oil_change_pct:+.0f}%)",
            "impact_pct": sc["brent_oil"]["impact_pct"],
            "driver": sc["brent_oil"]["driver"],
        },
    ]
    return {
        "ticker": norm,
        "sector": res["sector"],
        "total_impact_pct": res["total_impact_pct"],
        "resilience_badge": res["resilience_badge"],
        "verdict": res["verdict"],
        "tornado": tornado,
    }


@router.post("/simulation/walk-forward")
def run_walk_forward(req: WalkForwardRequest) -> dict[str, Any]:
    """BIST 100 Örneklem Dışı Walk-Forward Portföy Backtesti + Eşik/Kalibrasyon."""
    norm = _normalize_ticker(req.ticker)
    wf_key = (norm, round(float(req.threshold), 3), int(req.top_k), int(req.cost_bps))
    now_wf = time.monotonic()
    cached_wf = _WF_RESULT_CACHE.get(wf_key)
    if cached_wf is not None and (now_wf - cached_wf[0]) < _WF_RESULT_CACHE_TTL_SEC:
        return cached_wf[1]

    raw_df, primary, _, _ = _get_dataset_and_models()
    meta_info = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
    cutoff_str = meta_info.get("data_cutoff_date")
    oos_key = (len(raw_df), str(cutoff_str))
    if _OOS_CACHE["key"] == oos_key and _OOS_CACHE["oos_df"] is not None:
        oos_df = _OOS_CACHE["oos_df"]
        xu_ret = _OOS_CACHE["xu_ret"]
    else:
        dt_series = pd.to_datetime(raw_df["Date"])
        if cutoff_str:
            lookback_start = pd.to_datetime(cutoff_str) - pd.Timedelta(days=110)
            sliced_raw = raw_df[dt_series >= lookback_start].copy()
        else:
            lookback_start = dt_series.max() - pd.Timedelta(days=270)
            sliced_raw = raw_df[dt_series >= lookback_start].copy()
        macro_tbl = features.extract_macro_table(sliced_raw)
        proc_all = features.add_features(sliced_raw, drop_incomplete_target=False)
        oos_df = (
            proc_all[proc_all["Date"] >= pd.to_datetime(cutoff_str)].copy()
            if cutoff_str
            else backtest.recent_window(proc_all, months=6)
        )
        X_oos = features.align_model_features(primary, oos_df)
        oos_df["prob"] = primary.predict_proba(X_oos)[:, 1]
        xu_ret = (
            macro_tbl["xu100_ret"]
            if macro_tbl is not None and "xu100_ret" in macro_tbl.columns
            else None
        )
        _OOS_CACHE["key"] = oos_key
        _OOS_CACHE["oos_df"] = oos_df
        _OOS_CACHE["xu_ret"] = xu_ret

    port_res = backtest.run_portfolio_backtest(
        oos_df,
        prob_col="prob",
        threshold=req.threshold,
        top_k=req.top_k,
        cost=req.cost_bps / 10_000.0,
        xu100_returns=xu_ret,
    )
    curve = []
    for idx_dt in port_res.curve.index:
        pt = {
            "date": pd.to_datetime(idx_dt).strftime("%Y-%m-%d"),
            "strategy_pct": round(_safe_float(port_res.curve.loc[idx_dt, "strategy"]) * 100.0, 2),
            "equal_weight_pct": round(
                _safe_float(port_res.curve.loc[idx_dt, "equal_weight_bist100"]) * 100.0, 2
            ),
        }
        if "xu100" in port_res.curve.columns:
            pt["xu100_pct"] = round(_safe_float(port_res.curve.loc[idx_dt, "xu100"]) * 100.0, 2)
        curve.append(pt)

    # Tek hisse eşik taraması & kalibrasyon
    df_t, _, _, _ = _extract_ticker_frames(raw_df, norm, live=False, tail_rows=320)
    win = backtest.recent_window(df_t[["Date", "close"] + config.FEATURES], months=6)
    t_probs = primary.predict_proba(features.align_model_features(primary, win))[:, 1]
    sweep_df = backtest.sweep_confidence_thresholds(win, t_probs, cost=req.cost_bps / 10_000.0)

    # BIST 100 Örneklem Dışı (OOS) geniş örneklem üzerinde istatistiksel kalibrasyon
    cal_payload = None
    oos_cal = oos_df.sort_values(["ticker", "Date"]).copy()
    oos_cal["_next_close"] = oos_cal.groupby("ticker")["close"].shift(-1)
    valid = oos_cal["_next_close"].notna().to_numpy()
    if valid.sum() >= 50:
        y_real = (
            oos_cal.loc[valid, "_next_close"].to_numpy(dtype=float)
            > oos_cal.loc[valid, "close"].to_numpy(dtype=float)
        ).astype(int)
        p_real = oos_cal.loc[valid, "prob"].to_numpy(dtype=float)
        c_stats = calibration.evaluate_calibration(y_real, p_real)
        rel_df, _ = calibration.compute_reliability_curve(y_real, p_real, n_bins=8)
        cal_payload = {
            "brier": round(float(c_stats["raw_brier"]), 4),
            "ece": round(float(c_stats["raw_ece"]), 4),
            "sample_count": int(valid.sum()),
            "scope": "BIST 100 OOS",
            "curve": rel_df.to_dict(orient="records") if not rel_df.empty else [],
        }

    wf_payload = {
        "portfolio": {
            "strategy_return_pct": round(_safe_float(port_res.strategy["total_return"]) * 100.0, 2),
            "equal_weight_return_pct": round(
                _safe_float(port_res.equal_weight["total_return"]) * 100.0, 2
            ),
            "xu100_return_pct": (
                round(_safe_float(port_res.xu100["total_return"]) * 100.0, 2)
                if port_res.xu100
                else None
            ),
            "sharpe": round(_safe_float(port_res.strategy["sharpe"]), 2),
            "sortino": round(_safe_float(port_res.strategy["sortino"]), 2),
            "max_drawdown_pct": round(_safe_float(port_res.strategy["max_drawdown"]) * 100.0, 2),
            "avg_positions": round(float(port_res.avg_positions), 1),
            "curve": curve,
        },
        "threshold_sweep": sweep_df.to_dict(orient="records"),
        "calibration": cal_payload,
    }
    if len(_WF_RESULT_CACHE) >= 32:
        _WF_RESULT_CACHE.clear()
    _WF_RESULT_CACHE[wf_key] = (now_wf, wf_payload)
    return wf_payload


def _prewarm_heavy_caches() -> None:
    """Sunucu açılışında Fırsat Radarı ve Walk-Forward önbelleklerini arka planda ısıtır."""
    try:
        raw_df, _, _, _ = _get_dataset_and_models()
        _get_indexed_dataset(raw_df)
        get_market_scanner(refresh=False, capital=100_000.0, max_weight=0.35, live=False)
        run_walk_forward(WalkForwardRequest(ticker="THYAO"))
        logger.info("Arka plan önbellek ön-ısıtması tamamlandı (Scanner + Walk-Forward).")
    except Exception as exc:
        logger.debug("Arka plan ön-ısıtma atlandı: %s", exc)


@router.get("/mlops/overview")
def get_mlops_overview(
    ticker: str = Query(default="AEFES"),
    refresh_health: bool = Query(default=False),
) -> dict[str, Any]:
    """Model Doğrulama & MLOps çalışma alanı için sağlık, drift, audit ve deney özeti."""
    norm = _normalize_ticker(ticker)
    raw_df, _, _, _ = _get_dataset_and_models()
    df_t, full_t, _, _ = _extract_ticker_frames(raw_df, norm, live=False, tail_rows=260)

    snap_path = health_diagnostics.HEALTH_SNAPSHOT_PATH
    health_report = None
    if not refresh_health and os.path.exists(snap_path):
        try:
            with open(snap_path, encoding="utf-8") as fh:
                health_report = json.load(fh)
        except Exception:
            health_report = None
    if not health_report:
        health_report = health_diagnostics.collect_system_health(include_live_feed=False)

    drift_df, drift_summary = drift.compute_series_drift_by_split(
        df_t[config.FEATURES], recent_rows=60
    )
    audit_snap = tracker.get_ticker_audit_snapshot(norm, price_frame=full_t)

    now_m = time.monotonic()
    if (
        not refresh_health
        and _MLOPS_GLOBAL_CACHE["payload"] is not None
        and (now_m - float(_MLOPS_GLOBAL_CACHE["ts"])) < _MLOPS_GLOBAL_TTL_SEC
    ):
        cd_report, post_mortem, meta, ens_comparison, history = _MLOPS_GLOBAL_CACHE["payload"]
    else:
        preds = tracker.load_predictions()
        cd_report = drift.evaluate_concept_drift(preds, raw_df, window_days=14, min_samples=10)
        post_mortem = None
        try:
            pm = diagnosis.analyze_prediction_errors(preds, raw_df)
            if isinstance(pm, dict):
                post_mortem = pm
        except Exception:
            post_mortem = None

        meta = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
        ens_meta_path = os.path.join(os.path.dirname(config.MODEL_PATH), "ensemble_meta.json")
        ens_comparison = []
        if os.path.exists(ens_meta_path):
            try:
                with open(ens_meta_path, encoding="utf-8") as fh:
                    ens_raw = json.load(fh)
                if isinstance(ens_raw, dict) and isinstance(ens_raw.get("comparison"), list):
                    ens_comparison = ens_raw["comparison"]
            except Exception:
                pass
        history = mlflow_tracking.load_experiment_history()
        _MLOPS_GLOBAL_CACHE["ts"] = now_m
        _MLOPS_GLOBAL_CACHE["payload"] = (cd_report, post_mortem, meta, ens_comparison, history)

    return {
        "ticker": norm,
        "health": health_report,
        "drift": {
            "summary": drift_summary,
            "rows": drift_df[["Öznitelik", "Rozet", "PSI", "Öneri"]].to_dict(orient="records")
            if not drift_df.empty
            else [],
        },
        "concept_drift": cd_report,
        "audit_snapshot": audit_snap,
        "post_mortem": post_mortem,
        "model_meta": meta,
        "ensemble_comparison": ens_comparison,
        "experiment_history": history[-20:],
    }


@router.post("/analytics/event")
def post_analytics_event(req: AnalyticsEventRequest, request: Request) -> dict[str, Any]:
    """Kişisel veri saklamadan anonim sayfa görüntüleme kaydı oluşturur."""
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "")
    )
    ua = request.headers.get("user-agent", "")
    ref = req.referrer or request.headers.get("referer")
    host = request.headers.get("host")
    return visitor_analytics.record_visit(
        path=req.path,
        view=req.view,
        ip=client_ip,
        user_agent=ua,
        referrer=ref,
        headers=request.headers,
        host=host,
    )


@router.get("/analytics/summary")
def get_analytics_admin_summary(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> dict[str, Any]:
    """ADMIN_ANALYTICS_KEY ile korunan gizli #analytics yönetici özeti."""
    if not visitor_analytics.verify_admin_analytics_key(x_admin_key):
        raise HTTPException(
            status_code=403, detail="Geçersiz veya eksik yönetici analitik anahtarı."
        )
    return visitor_analytics.get_admin_summary()
