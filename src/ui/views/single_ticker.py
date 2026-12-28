"""Tek hisse senedi teknik tahmin görünümü ve modüler alt sayfa yönlendiricisi."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.core import config, session_calendar
from src.data import features, live_market
from src.mlops import tracker
from src.modeling import explain, multi_horizon
from src.quant import hybrid_decision, patterns, risk_guard, signals
from src.ui import palette
from src.ui.components import (
    LOCKED_PLOTLY_CONFIG,
    get_cached_live_market_quotes,
    get_cached_macro_data,
    get_prediction_data,
    load_ensemble_model,
    load_model,
)
from src.ui.views.fundamental_view import (
    get_cached_fundamental_report,
    render_fundamental_summary_section,
    render_kap_llm_section,
    render_macro_shock_section,
    render_peer_comparison_section,
    render_quant_and_peer_section,
)
from src.ui.views.mlops_view import (
    render_drift_section,
    render_forward_tracking_section,
    render_mlops_hub_section,
    render_system_health_matrix,
)
from src.ui.views.risk_desk_view import (
    BACKTEST_MONTHS,
    render_backtest,
    render_backtest_lab_section,
    render_financial_tools_section,
    render_paper_trading_simulator_section,
    render_patterns_and_sr_section,
    render_risk_desk_section,
    render_risk_shock_banner,
    render_risk_sizing_section,
    render_simulation_hub_section,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BACKTEST_MONTHS",
    "LOCKED_PLOTLY_CONFIG",
    "get_cached_fundamental_report",
    "get_cached_live_market_quotes",
    "render_backtest",
    "render_backtest_lab_section",
    "render_drift_section",
    "render_financial_tools_section",
    "render_forward_tracking_section",
    "render_fundamental_summary_section",
    "render_hybrid_decision_card",
    "render_kap_llm_section",
    "render_macro_shock_section",
    "render_mlops_hub_section",
    "render_multi_horizon_matrix",
    "render_paper_trading_simulator_section",
    "render_patterns_and_sr_section",
    "render_peer_comparison_section",
    "render_quant_and_peer_section",
    "render_risk_desk_section",
    "render_risk_shock_banner",
    "render_risk_sizing_section",
    "render_simulation_hub_section",
    "render_single_ticker_tab",
    "render_system_health_matrix",
]


def render_hybrid_decision_card(decision: hybrid_decision.HybridDecision) -> None:
    """Teknik ve temel analizi birleştiren hibrit karar rozetini ve özetini render eder."""
    verdict_colors = {
        "STRONG_BUY": {
            "border": palette.BULL_DEEP,
            "badge_bg": palette.BG_BULL_TINT,
            "text": palette.BULL_LIGHT,
        },
        "VALUE_DIP": {
            "border": palette.ACCENT_PEACOCK,
            "badge_bg": palette.BG_PEACOCK_TINT,
            "text": palette.ACCENT_PEACOCK_LIGHT,
        },
        "SPECULATIVE_MOMENTUM": {
            "border": palette.WARN_DEEP,
            "badge_bg": palette.BG_WARN_TINT,
            "text": palette.WARN_LIGHT,
        },
        "STRONG_SELL": {
            "border": palette.BEAR_DEEP,
            "badge_bg": palette.BG_BEAR_TINT,
            "text": palette.BEAR_LIGHT,
        },
        "TECHNICAL_UP": {
            "border": palette.BULL_DEEP,
            "badge_bg": palette.BG_BULL_TINT,
            "text": palette.BULL_LIGHT,
        },
        "TECHNICAL_DOWN": {
            "border": palette.BEAR_DEEP,
            "badge_bg": palette.BG_BEAR_TINT,
            "text": palette.BEAR_LIGHT,
        },
    }
    theme = verdict_colors.get(
        decision.verdict,
        {
            "border": palette.BORDER_SUBTLE,
            "badge_bg": palette.BG_NEUTRAL_TINT,
            "text": palette.TEXT_MUTED,
        },
    )

    fund_text = (
        f"{decision.fundamental_score:+.2f}"
        if decision.fundamental_score is not None
        else "Rapor Yok"
    )

    card_style = (
        f"background-color: {palette.BG_SURFACE}; border-left: 5px solid {theme['border']}; "
        "border-radius: 8px; padding: 14px 18px; margin: 14px 0 16px 0; "
        f"border-top: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-right: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-bottom: 1px solid {palette.BORDER_SUBTLE};"
    )
    badge_style = (
        f"background-color: {theme['badge_bg']}; color: {theme['text']}; "
        f"font-size: 0.78rem; font-weight: 700; padding: 3px 8px; border-radius: 4px; "
        f"border: 1px solid {theme['border']};"
    )
    meta_style = (
        f"font-size: 0.78rem; color: {palette.TEXT_MUTED}; "
        f"border-top: 1px solid {palette.BORDER_SUBTLE}; "
        "padding-top: 8px; display: flex; gap: 16px; flex-wrap: wrap;"
    )
    header_style = (
        "display: flex; justify-content: space-between; align-items: center; "
        "flex-wrap: wrap; gap: 8px; margin-bottom: 8px;"
    )

    card_html = f"""
    <div style="{card_style}">
        <div style="{header_style}">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.02rem; font-weight: 700; color: {palette.TEXT_PRIMARY};">
                    {decision.badge}
                </span>
                <span style="{badge_style}">
                    Kompozit Skor: {decision.composite_score:.1f} / 100
                </span>
            </div>
            <div style="font-size: 0.82rem; color: {palette.TEXT_MUTED};">
                Uyum Düzeyi:
                <strong style="color: {palette.TEXT_PRIMARY};">{decision.alignment}</strong>
            </div>
        </div>
        <p style="color: {palette.TEXT_SECONDARY}; font-size: 0.88rem;
                  line-height: 1.45; margin: 0 0 10px 0;">
            {decision.summary}
        </p>
        <div style="{meta_style}">
            <span><strong>Teknik Olasılık:</strong> %{decision.technical_prob * 100:.1f}</span>
            <span><strong>KAP Temel Duygu:</strong> {fund_text}</span>
            <span><strong>Ağırlık:</strong> %55 Teknik + %45 Temel</span>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def render_multi_horizon_matrix(
    selected_ticker: str,
    input_data: pd.DataFrame,
    full_df: pd.DataFrame,
    current_price: float,
    prob_low: float,
    prob_high: float,
) -> None:
    """1 Gün, 1 Hafta (5G) ve 1 Ay (20G) vadeli tahmin matrisi ve trend uyumunu render eder."""
    models = multi_horizon.load_multi_horizon_models()
    horizon_res = multi_horizon.predict_horizons(
        models,
        input_data,
        prob_low=prob_low,
        prob_high=prob_high,
    )

    if full_df is not None and len(full_df) >= 10:
        vol = float(full_df["close"].pct_change(fill_method=None).tail(20).std())
        if np.isnan(vol) or vol <= 0:
            vol = 0.02
    else:
        vol = 0.02
    corridors = multi_horizon.calculate_expected_price_corridor(current_price, vol)

    st.markdown("#### Çoklu Vade Trend Matrisi (1 Gün • 1 Hafta • 1 Ay)")

    m_col1, m_col2, m_col3 = st.columns(3)
    cards = [
        ("1d", "Yarınki Seans (1 Gün)", m_col1),
        ("5d", "Bu Hafta (5 Gün)", m_col2),
        ("20d", "Bu Ay (20 Gün)", m_col3),
    ]

    for key, title, col in cards:
        fc = horizon_res.forecasts.get(key)
        corr = corridors.get(
            key, {"min": current_price * 0.98, "max": current_price * 1.02, "pct": 2.0}
        )
        if fc is None:
            continue

        if fc.signal == 1:
            bg_badge = palette.BG_BULL_TINT
            border_color = palette.BULL_DEEP
            text_color = palette.BULL_LIGHT
        elif fc.signal == -1:
            bg_badge = palette.BG_BEAR_TINT
            border_color = palette.BEAR_DEEP
            text_color = palette.BEAR_LIGHT
        else:
            bg_badge = palette.BG_WARN_TINT
            border_color = palette.WARN_DEEP
            text_color = palette.WARN_LIGHT

        card_html = (
            f'<div style="background-color: {palette.BG_SURFACE}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; "
            f"border-radius: 10px; padding: 14px 16px; margin-bottom: 12px; "
            f'border-top: 3px solid {border_color}; box-shadow: 0 4px 12px rgba(0,0,0,0.22);">'
            f'<div style="font-size: 0.82rem; color: {palette.TEXT_MUTED}; font-weight: 600; '
            f'margin-bottom: 8px;">{title}</div>'
            f'<div style="display: flex; justify-content: space-between; '
            f'align-items: flex-end; margin-bottom: 10px;">'
            f'<div><div style="font-size: 0.70rem; color: {palette.TEXT_MUTED}; '
            f'text-transform: uppercase; font-weight: 600; letter-spacing: 0.5px;">'
            f"Yükseliş İhtimali</div>"
            f'<div style="font-size: 1.35rem; font-weight: 800; color: {palette.TEXT_PRIMARY}; '
            f'line-height: 1.1;">%{fc.probability * 100:.1f}</div></div>'
            f'<span style="background-color: {bg_badge}; color: {text_color}; '
            f"font-size: 0.78rem; font-weight: 700; padding: 4px 10px; "
            f'border-radius: 6px; border: 1px solid {border_color};">'
            f"{fc.label}</span></div>"
            f'<div style="border-top: 1px solid {palette.BORDER_SUBTLE}; '
            f'padding-top: 8px; margin-top: 4px;">'
            f'<div style="display: flex; justify-content: space-between; '
            f'align-items: center; margin-bottom: 4px;">'
            f'<span style="font-size: 0.82rem; color: {palette.TEXT_SECONDARY}; font-weight: 600;">'
            f"%95 Fiyat Koridoru</span>"
            f'<span style="font-size: 0.76rem; color: {palette.ACCENT_PEACOCK_LIGHT}; '
            f"font-weight: 700; background: {palette.BG_PEACOCK_TINT}; padding: 1px 7px; "
            f'border-radius: 4px; border: 1px solid {palette.ACCENT_PEACOCK};">'
            f"±%{corr['pct']:.1f}</span></div>"
            f'<div style="font-size: 0.95rem; font-weight: 700; color: {palette.TEXT_PRIMARY}; '
            f'letter-spacing: 0.3px;">{corr["min"]:.2f} TL '
            f'<span style="color: {palette.TEXT_MUTED}; font-weight: 400; font-size: 0.85rem;">'
            f"—</span> {corr['max']:.2f} TL</div></div></div>"
        )
        col.markdown(card_html, unsafe_allow_html=True)

    c_score = horizon_res.confluence_score
    c_color = (
        palette.BULL_MAIN
        if c_score > 0.2
        else (palette.BEAR_MAIN if c_score < -0.2 else palette.WARN_MAIN)
    )
    confluence_html = (
        f'<div style="background-color: {palette.BG_SURFACE}; '
        f"border: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-left: 4px solid {c_color}; border-radius: 8px; padding: 12px 16px; "
        f"margin-bottom: 12px; display: flex; justify-content: space-between; "
        f'align-items: center; flex-wrap: wrap; gap: 8px;">'
        f'<div><span style="font-size: 0.88rem; font-weight: 700; color: {palette.TEXT_PRIMARY};">'
        f'Vade Konsensüsü: <span style="color: {c_color};">'
        f"{horizon_res.confluence_label}</span></span>"
        f'<div style="font-size: 0.80rem; color: {palette.TEXT_MUTED}; margin-top: 3px;">'
        f"{horizon_res.summary}</div></div>"
        f'<div style="font-size: 0.82rem; font-weight: 700; color: {palette.TEXT_MUTED};">'
        f'Uyum Skoru: <span style="color: {palette.TEXT_PRIMARY};">'
        f"{c_score:+.2f}</span></div></div>"
    )
    st.markdown(confluence_html, unsafe_allow_html=True)

    with st.expander("💡 Çoklu Vade İhtimalleri ve Fiyat Koridoru Nasıl Okunmalı?", expanded=False):
        st.markdown(
            r"""
            * **Yükseliş İhtimali (%):** Modelin ilgili vade sonunda hissenin bugünkü fiyatının
              üzerinde kapatma **olasılığıdır** (getiri oranı değil, ihtimaldir).
              Örneğin **%61.6**, hissenin 20 gün sonra kârda kapatma ihtimalini belirtir.
            * **%95 Fiyat Koridoru:** Hissenin son 20 günlük oynaklığına (volatilite) ve
              istatistiksel Gauss dağılımına ($\pm 1.96\sigma$) dayalı olası fiyat aralığıdır.
              Piyasa şoku olmadıkça hissenin %95 ihtimalle bu iki sınır arasında kalması beklenir.
            * **Vade Konsensüsü:** 1 Günlük, 1 Haftalık ve 1 Aylık vadelerin ortak sinyal yönünü
              sentezler (örneğin hepsi pozitifse *Güçlü Boğa*, kısa vade düşüş uzun vade yükselişse
              *Dip Alım Fırsatı*).
            """
        )


def render_single_ticker_tab(
    selected_ticker: str,
    selected_ticker_full: str,
    prob_low: float,
    prob_high: float,
    cost: float = 0.0,
    active_view: str = "Teknik Tahmin & Grafikler",
    *args,
    **kwargs,
):
    """Tek hisse senedi detay analizi sekmesini ve alt analiz sayfalarını yönlendirir."""
    v = active_view.lower()
    is_risk_desk = "risk masası" in v or "teknik detay" in v
    is_sim_hub = (
        "simülasyon" in v
        or "strateji" in v
        or "laboratuvar" in v
        or "makro" in v
        or "şok" in v
        or "tornado" in v
        or "paper" in v
        or "sanal portföy" in v
    )
    is_quant = (
        "kantitatif" in v or "rakip" in v or "peer" in v or "kıyaslama" in v or "bilanço" in v
    )
    is_kap = "kap" in v
    is_mlops_hub = (
        "mlops" in v
        or "doğrulama" in v
        or "drift" in v
        or "sapma" in v
        or "psi" in v
        or "audit" in v
        or "forward" in v
        or "takip" in v
        or "başarı" in v
    )
    is_technical = not (is_risk_desk or is_sim_hub or is_quant or is_kap or is_mlops_hub)

    # OHLCV / model çıkarımı gerektirmeyen saf temel görünümü anında (lazy) aç
    if is_quant:
        render_quant_and_peer_section(selected_ticker)
        return

    model = load_model()
    with st.spinner(f"{selected_ticker} verileri analiz ediliyor..."):
        df_processed, full_df = get_prediction_data(selected_ticker_full)

        # Canlı kotasyon entegrasyonu (tek merkezli 15 sn TTL cache)
        live_quotes = get_cached_live_market_quotes()
        norm_sym = selected_ticker.replace(".IS", "")
        live_q = live_quotes.get(norm_sym) if live_market.is_live_frame_recent(full_df) else None
        if live_q is not None:
            df_processed, full_df = live_market.apply_live_quote_to_frames(
                df_processed,
                full_df,
                live_q,
                macro_data=get_cached_macro_data(),
            )

        input_data = df_processed.iloc[[-1]]
        X_pred = features.align_model_features(model, input_data)

        prob = float(model.predict_proba(X_pred)[0][1])
        signal = signals.classify_signal(prob, prob_low, prob_high)
        signal_int = 1 if signal == signals.UP else 0

        # Piyasa Şoku Koruma Kalkanı: Gerçek şokta alım sinyalini nakit korumasına çeker
        shock_assessment = risk_guard.detect_market_shock(df_macro=input_data, ticker_df=full_df)
        effective_prob = prob
        if shock_assessment.is_shock and signal == signals.UP:
            signal_int, effective_prob, _ = risk_guard.apply_risk_guard(1, prob, shock_assessment)
            signal_box, signal_label = st.warning, "**NAKİT / ŞOK KORUMASI**"
        else:
            signal_box, signal_label = {
                signals.UP: (st.success, "**YÜKSELİŞ BEKLENTİSİ**"),
                signals.NEUTRAL: (st.warning, "**NÖTR / BELİRSİZ PİYASA**"),
                signals.DOWN: (st.error, "**DÜŞÜŞ / ZAYIF TREND**"),
            }[signal]

        session_info = session_calendar.get_session_info(input_data["Date"].iloc[-1])

        if live_q is not None and live_q.last_price > 0:
            current_price = float(live_q.last_price)
            change_rate = float(live_q.change_pct)
        elif len(full_df) >= 2:
            current_price = full_df["close"].iloc[-1]
            prev_price = full_df["close"].iloc[-2]
            change_rate = ((current_price - prev_price) / prev_price) * 100
        else:
            current_price = full_df["close"].iloc[-1]
            change_rate = 0

        if is_technical:
            if session_info.weekend_notice:
                st.info(session_info.weekend_notice)
            st.caption(session_info.badge_text)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    label=f"{selected_ticker} Son Fiyat",
                    value=f"{current_price:.2f} TL",
                    delta=f"{change_rate:.2f}%",
                )
            with col2:
                st.write(f"**Modelin Seans Tahmini ({session_info.next_session_str}):**")
                signal_box(signal_label)
            with col3:
                st.write("**Güven Skoru:**")
                signal_box(f"%{effective_prob * 100:.1f} Olasılıkla Yükseliş")

            if live_q is not None:
                pct_color = palette.BULL_LIGHT if live_q.change_pct >= 0 else palette.BEAR_LIGHT
                pct_bg = palette.BG_BULL_TINT if live_q.change_pct >= 0 else palette.BG_BEAR_TINT
                pct_border = palette.BULL_DEEP if live_q.change_pct >= 0 else palette.BEAR_DEEP
                pill_style = (
                    f"background: {palette.BG_ELEVATED}; color: {palette.TEXT_PRIMARY}; "
                    f"border: 1px solid {palette.BORDER_SUBTLE}; border-radius: 5px; "
                    "padding: 2px 8px; font-weight: 700; font-family: monospace;"
                )
                bar_style = (
                    f"background: {palette.BG_SURFACE}; border: 1px solid {palette.BORDER_SUBTLE}; "
                    f"border-left: 3px solid {palette.ACCENT_PEACOCK}; border-radius: 8px; "
                    "padding: 9px 14px; margin: 6px 0 12px 0; display: flex; "
                    "flex-wrap: wrap; align-items: center; gap: 14px; "
                    f"font-size: 0.86rem; color: {palette.TEXT_SECONDARY};"
                )
                q_html = (
                    f'<div style="{bar_style}">'
                    f'<span><strong style="color: {palette.TEXT_PRIMARY};">'
                    f"Canlı Seans Fiyatı:</strong> "
                    f'<span style="{pill_style}">{live_q.last_price:.2f} TL</span> '
                    f'<span style="background: {pct_bg}; color: {pct_color}; '
                    f"border: 1px solid {pct_border}; border-radius: 5px; padding: 2px 7px; "
                    f'font-weight: 700; font-size: 0.82rem;">'
                    f"{live_q.change_pct:+.2f}%</span></span>"
                    f'<span style="color: {palette.BORDER_SUBTLE};">|</span>'
                    f'<span><strong style="color: {palette.TEXT_PRIMARY};">Gün İçi:</strong> '
                    f'<span style="{pill_style}">'
                    f"{live_q.low:.2f} — {live_q.high:.2f} TL</span></span>"
                    f'<span style="color: {palette.BORDER_SUBTLE};">|</span>'
                    f'<span><strong style="color: {palette.TEXT_PRIMARY};">Hacim:</strong> '
                    f'<span style="{pill_style}">{live_q.volume:,.0f}</span></span>'
                    f"</div>"
                )
                st.markdown(q_html, unsafe_allow_html=True)

            render_risk_shock_banner(input_data, full_df, prob=float(prob), signal_int=signal_int)
        else:
            # Alt sayfalarda büyük 3'lü kutu yerine tek satırlık kompakt hisse bağlam şeridi
            chg_color = palette.BULL_LIGHT if change_rate >= 0 else palette.BEAR_LIGHT
            clean_sig = signal_label.replace("*", "")
            st.markdown(
                f'<div style="background: {palette.BG_SURFACE}; '
                f"border: 1px solid {palette.BORDER_SUBTLE}; "
                f"border-left: 3px solid {palette.ACCENT_OCHRE}; border-radius: 8px; "
                f"padding: 8px 14px; margin-bottom: 14px; display: flex; "
                f'justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">'
                f'<span style="font-size: 0.88rem; color: {palette.TEXT_PRIMARY};">'
                f"<strong>{selected_ticker}</strong> &nbsp;·&nbsp; "
                f"<strong>{current_price:.2f} TL</strong> "
                f'<span style="color: {chg_color}; font-weight: 700;">'
                f"({change_rate:+.2f}%)</span></span>"
                f'<span style="font-size: 0.80rem; color: {palette.TEXT_MUTED};">'
                f"Model ({session_info.next_session_str}): "
                f'<strong style="color: {palette.TEXT_PRIMARY};">{clean_sig}</strong> '
                f"(%{effective_prob * 100:.1f})</span></div>",
                unsafe_allow_html=True,
            )

        report = (
            get_cached_fundamental_report(selected_ticker) if (is_technical or is_kap) else None
        )

        if is_technical:
            f_score = report.sentiment_score if report is not None else None
            decision = hybrid_decision.evaluate_hybrid_decision(
                ticker=selected_ticker,
                technical_prob=effective_prob,
                fundamental_score=f_score,
                prob_high=prob_high,
                prob_low=prob_low,
            )
            render_hybrid_decision_card(decision)

            ens_model = load_ensemble_model()
            meta_segments: list[str] = []
            if ens_model is not None and len(ens_model.models) >= 2:
                try:
                    votes = ens_model.predict_model_votes(input_data)
                    vote_parts = []
                    if "xgboost" in votes:
                        vote_parts.append(f"XGB %{votes['xgboost'] * 100:.1f}")
                    if "lightgbm" in votes:
                        vote_parts.append(f"LGBM %{votes['lightgbm'] * 100:.1f}")
                    if "catboost" in votes:
                        vote_parts.append(f"CB %{votes['catboost'] * 100:.1f}")
                    meta_segments.append(
                        f'<span><strong style="color: {palette.TEXT_PRIMARY};">'
                        f"3-Model Topluluk:</strong> {' · '.join(vote_parts)} → "
                        f'<strong style="color: {palette.ACCENT_OCHRE_LIGHT};">'
                        f"%{votes['ensemble'] * 100:.1f}</strong></span>"
                    )
                except Exception as exc:
                    logger.debug("Ensemble oylama detayı gösterilemedi: %s", exc)

            snap = tracker.get_ticker_audit_snapshot(selected_ticker, price_frame=full_df)
            if snap["completed_1d"] > 0 and snap["hit_rate_1d_pct"] is not None:
                ret_col = (
                    palette.BULL_LIGHT if snap["avg_return_1d_pct"] >= 0 else palette.BEAR_LIGHT
                )
                meta_segments.append(
                    f'<span><strong style="color: {palette.TEXT_PRIMARY};">'
                    f"1G Sicil ({snap['completed_1d']} seans):</strong> "
                    f'<strong style="color: {palette.ACCENT_PEACOCK_LIGHT};">'
                    f"%{snap['hit_rate_1d_pct']:.1f}</strong> · Ort. Getiri: "
                    f'<strong style="color: {ret_col};">'
                    f"%{snap['avg_return_1d_pct']:+.2f}</strong></span>"
                )

            if meta_segments:
                st.markdown(
                    f'<div style="background: {palette.BG_SURFACE}; '
                    f"border: 1px solid {palette.BORDER_SUBTLE}; border-radius: 8px; "
                    f"padding: 8px 14px; margin-bottom: 12px; display: flex; "
                    f"justify-content: space-between; align-items: center; flex-wrap: wrap; "
                    f'gap: 10px; font-size: 0.80rem; color: {palette.TEXT_SECONDARY};">'
                    + f'<span style="color: {palette.BORDER_SUBTLE};">|</span>'.join(meta_segments)
                    + "</div>",
                    unsafe_allow_html=True,
                )

            # Güven eşiği kontrolü: Hero KPI'ların altında, Çoklu Vade ve Backtest'in üstünde
            min_confidence = st.slider(
                "Minimum Güven Eşiği",
                min_value=0.51,
                max_value=0.70,
                value=float(prob_high),
                step=0.01,
                key="min_confidence_slider",
                help=(
                    "Olasılık bu eşiğin üzerinde (ya da 1 - eşik altında) değilse "
                    "sinyal nötr gösterilir; Çoklu Vade ve Backtest eşiği de buna göre güncellenir."
                ),
            )
            prob_low, prob_high = signals.symmetric_band(min_confidence)

        if is_risk_desk:
            render_risk_desk_section(
                selected_ticker=selected_ticker,
                input_data=input_data,
                full_df=full_df,
                current_price=current_price,
                prob=float(prob),
                signal_int=signal_int,
            )
        elif is_sim_hub:
            render_simulation_hub_section(
                selected_ticker=selected_ticker,
                model=model,
                df_processed=df_processed[["Date", "close", "next_close"] + config.FEATURES]
                if "next_close" in df_processed.columns
                else df_processed[["Date", "close"] + config.FEATURES],
                threshold=prob_high,
                cost=cost,
            )
        elif is_quant:
            render_quant_and_peer_section(selected_ticker)
        elif is_kap:
            render_kap_llm_section(selected_ticker, report=report)
        elif is_mlops_hub:
            render_mlops_hub_section(selected_ticker, full_df, df_processed[config.FEATURES])
        elif is_technical:
            render_multi_horizon_matrix(
                selected_ticker=selected_ticker,
                input_data=input_data,
                full_df=full_df,
                current_price=current_price,
                prob_low=prob_low,
                prob_high=prob_high,
            )

            st.subheader(f"{selected_ticker} - Fiyat Grafiği & Kırılım Seviyeleri", anchor=False)
            sr = patterns.calculate_support_resistance(full_df)
            fig = go.Figure(
                data=[
                    go.Candlestick(
                        x=full_df["Date"][-90:],
                        open=full_df["open"][-90:],
                        high=full_df["high"][-90:],
                        low=full_df["low"][-90:],
                        close=full_df["close"][-90:],
                        name="Fiyat",
                        increasing_line_color=palette.BULL_MAIN,
                        decreasing_line_color=palette.BEAR_MAIN,
                    )
                ]
            )
            if sr is not None and len(full_df) >= 2:
                x_dates = full_df["Date"][-90:]
                x_start = x_dates.iloc[0]
                x_end = x_dates.iloc[-1]
                fig.add_trace(
                    go.Scatter(
                        x=[x_start, x_end],
                        y=[sr.resistance_1, sr.resistance_1],
                        mode="lines",
                        line=dict(color=palette.BEAR_MAIN, width=1.5, dash="dash"),
                        name=f"Direnç (R1): {sr.resistance_1:.2f} TL",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[x_start, x_end],
                        y=[sr.pivot, sr.pivot],
                        mode="lines",
                        line=dict(color=palette.ACCENT_PEACOCK, width=1, dash="dot"),
                        name=f"Pivot: {sr.pivot:.2f} TL",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[x_start, x_end],
                        y=[sr.support_1, sr.support_1],
                        mode="lines",
                        line=dict(color=palette.BULL_MAIN, width=1.5, dash="dash"),
                        name=f"Destek (S1): {sr.support_1:.2f} TL",
                    )
                )

                exits = patterns.calculate_atr_exit_levels(full_df)
                if exits is not None:
                    fig.add_trace(
                        go.Scatter(
                            x=[x_start, x_end],
                            y=[exits.stop_loss, exits.stop_loss],
                            mode="lines",
                            line=dict(color=palette.BEAR_DEEP, width=1.5, dash="dot"),
                            name=(
                                f"Stop-Loss: {exits.stop_loss:.2f} TL (%{exits.stop_loss_pct:.1f})"
                            ),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[x_start, x_end],
                            y=[exits.take_profit_1, exits.take_profit_1],
                            mode="lines",
                            line=dict(color=palette.BULL_DEEP, width=1.5, dash="dot"),
                            name=(
                                f"Hedef 1: {exits.take_profit_1:.2f} TL "
                                f"(+%{exits.take_profit_1_pct:.1f})"
                            ),
                        )
                    )
            fig.update_layout(
                **palette.PLOTLY_LAYOUT_DEFAULTS,
                xaxis_rangeslider_visible=False,
                dragmode=False,
                xaxis=dict(fixedrange=True),
                yaxis=dict(fixedrange=True),
                hovermode="x unified",
            )
            st.plotly_chart(fig, width="stretch", config=LOCKED_PLOTLY_CONFIG)

            st.subheader("Model Neden Bu Kararı Verdi?", anchor=False)
            explanation, base_prob = explain.explain_prediction(model, X_pred)
            st.markdown(explain.summarize_drivers(explanation, selected_ticker))

            max_drivers = 8
            if len(explanation) > max_drivers:
                top_exp = explanation.iloc[:max_drivers]
                other_count = len(explanation) - max_drivers
                other_impact = float(explanation.iloc[max_drivers:]["impact"].sum() * 100.0)
                rel_labels = [explain.FEATURE_LABELS.get(f, f) for f in top_exp["feature"]] + [
                    f"Diğer {other_count} Gösterge"
                ]
                rel_impacts = (top_exp["impact"] * 100.0).tolist() + [other_impact]
            else:
                rel_labels = [explain.FEATURE_LABELS.get(f, f) for f in explanation["feature"]]
                rel_impacts = (explanation["impact"] * 100.0).tolist()

            levels = base_prob * 100.0 + pd.Series(rel_impacts).cumsum()
            fig_explain = go.Figure(
                go.Waterfall(
                    measure=["absolute"] + ["relative"] * len(rel_impacts) + ["total"],
                    x=["Ortalama"] + rel_labels + ["Tahmin"],
                    y=[base_prob * 100.0] + rel_impacts + [0.0],
                    text=[f"%{base_prob * 100.0:.1f}"]
                    + [f"{i:+.1f}" for i in rel_impacts]
                    + [f"%{prob * 100.0:.1f}"],
                    increasing={"marker": {"color": palette.BULL_MAIN}},
                    decreasing={"marker": {"color": palette.BEAR_MAIN}},
                    totals={"marker": {"color": palette.ACCENT_OCHRE}},
                )
            )
            low = min(float(levels.min()), base_prob * 100.0)
            high = max(float(levels.max()), base_prob * 100.0)
            fig_explain.update_layout(
                **palette.PLOTLY_LAYOUT_DEFAULTS,
                yaxis_title="Yükseliş Olasılığı (%)",
                yaxis_range=[low - 2, high + 2],
                showlegend=False,
                dragmode=False,
                xaxis=dict(fixedrange=True),
                yaxis=dict(fixedrange=True),
            )
            st.plotly_chart(fig_explain, width="stretch", config=LOCKED_PLOTLY_CONFIG)
            st.caption(
                "Ortalama: modelin hiçbir göstergeyi bilmeden verdiği olasılık. "
                "En etkili 8 gösterge ayrı, kalan göstergeler toplu olarak gösterilir; "
                "yeşil çubuklar olasılığı artıran, kırmızı çubuklar azaltan etkilerdir."
            )

            st.markdown("##### Son Seans Teknik Göstergeleri")
            st.dataframe(
                input_data[["rsi", "macd", "sma_10", "sma_50", "volatility"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "rsi": st.column_config.NumberColumn("RSI (14)", format="%.2f"),
                    "macd": st.column_config.NumberColumn("MACD", format="%.2f"),
                    "sma_10": st.column_config.NumberColumn("SMA 10 (TL)", format="%.2f"),
                    "sma_50": st.column_config.NumberColumn("SMA 50 (TL)", format="%.2f"),
                    "volatility": st.column_config.NumberColumn("Volatilite", format="%.2f"),
                },
            )

            render_backtest(
                model,
                df_processed[["Date", "close"] + config.FEATURES],
                threshold=prob_high,
                cost=cost,
            )
