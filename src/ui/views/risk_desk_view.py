"""Risk Masası, Backtest, Strateji Laboratuvarı ve Paper Trading görünümleri."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.core import config
from src.data import features
from src.modeling import calibration, multi_horizon
from src.modeling import metadata as model_metadata
from src.quant import backtest, patterns, risk_guard, risk_sizing, simulator
from src.ui import palette
from src.ui.components import (
    LOCKED_PLOTLY_CONFIG,
    get_cached_historical_dataset,
    render_kpi_card,
)
from src.ui.views.fundamental_view import render_macro_shock_section

BACKTEST_MONTHS = 6


def render_risk_shock_banner(
    input_data: pd.DataFrame,
    full_df: pd.DataFrame,
    prob: float,
    signal_int: int,
) -> risk_guard.ShockAssessment:
    """Piyasa şoku (endeks çöküşü, kur şoku, hisse taban riski) varsa koruma bandı gösterir."""
    assessment = risk_guard.detect_market_shock(df_macro=input_data, ticker_df=full_df)
    if assessment.is_shock:
        _, _, guard_note = risk_guard.apply_risk_guard(signal_int, float(prob), assessment)
        border = palette.BEAR_MAIN if assessment.severity == "Kritik Şok" else palette.WARN_MAIN
        bg = palette.BG_BEAR_TINT if assessment.severity == "Kritik Şok" else palette.BG_WARN_TINT
        fg = palette.BEAR_LIGHT if assessment.severity == "Kritik Şok" else palette.WARN_LIGHT
        reasons_txt = " · ".join(assessment.reasons)
        st.markdown(
            f'<div style="background: {bg}; border: 1px solid {border}; '
            f"border-left: 4px solid {border}; border-radius: 9px; "
            f'padding: 12px 15px; margin: 10px 0 14px 0;">'
            f'<div style="font-size: 0.84rem; font-weight: 800; color: {fg}; '
            f'letter-spacing: 0.3px; margin-bottom: 4px;">'
            f"Piyasa Şoku Koruma Kalkanı ({assessment.severity})</div>"
            f'<div style="font-size: 0.82rem; color: {palette.TEXT_PRIMARY}; '
            f'line-height: 1.45;">{guard_note}</div>'
            f'<div style="font-size: 0.75rem; color: {palette.TEXT_MUTED}; margin-top: 4px;">'
            f"Tetikleyiciler: {reasons_txt}</div></div>",
            unsafe_allow_html=True,
        )
    return assessment


def render_backtest(model, df_processed, threshold=config.PROB_THRESHOLD_HIGH, cost=0.0):
    """Modelin yükseliş sinyallerini izleyen al/nakit stratejisini al-tut ile kıyaslar."""
    st.subheader(f"Geçmiş Strateji Getirisi (Backtest, Son {BACKTEST_MONTHS} Ay)", anchor=False)
    bt_c1, bt_c2 = st.columns([5, 5], vertical_alignment="center")
    with bt_c1:
        use_kelly = st.checkbox(
            "Dinamik Kelly Boyutlandırmalı Backtest Göster",
            value=False,
            help=("Sermayeyi sabit %100 yerine güven skoru ve oynaklığa göre dinamik tahsis eder."),
        )
    with bt_c2:
        commission_rate = st.slider(
            "Komisyon & Kayma Oranı (%)",
            min_value=0.0,
            max_value=0.50,
            value=round(float(cost) * 100.0, 2),
            step=0.01,
            key="commission_rate_slider",
            help=(
                "Pozisyon değişimlerinde (alım veya satım) düşülecek işlem maliyeti "
                "(BIST ortalaması ~%0.10)."
            ),
        )
        cost = commission_rate / 100.0
    window = backtest.recent_window(df_processed, months=BACKTEST_MONTHS)
    probs = model.predict_proba(features.align_model_features(model, window))[:, 1]
    result = backtest.run_backtest(window, probs, threshold=threshold, cost=cost)

    fig = go.Figure()
    for column, name, color in (
        ("strategy", "Model Stratejisi", palette.ACCENT_PEACOCK),
        ("buy_hold", "Al ve Tut", palette.NEUTRAL_LINE),
    ):
        fig.add_trace(
            go.Scatter(
                x=result.curve.index,
                y=result.curve[column] * 100,
                mode="lines",
                name=name,
                line={"color": color},
            )
        )

    result_kelly = None
    if use_kelly:
        result_kelly = backtest.run_backtest(
            window, probs, threshold=threshold, cost=cost, sizing="kelly"
        )
        fig.add_trace(
            go.Scatter(
                x=result_kelly.curve.index,
                y=result_kelly.curve["strategy"] * 100,
                mode="lines",
                name="Model (Kelly Dinamik)",
                line={"color": palette.BULL_MAIN, "dash": "dot"},
            )
        )

    # Eğitim kesim tarihi (In-Sample | Out-of-Sample) ayrım çizgisi
    meta_bt = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
    cutoff_raw = meta_bt.get("data_cutoff_date")
    if cutoff_raw and len(result.curve.index) > 0:
        cutoff_dt = pd.to_datetime(cutoff_raw, errors="coerce")
        idx_dt = pd.to_datetime(result.curve.index, errors="coerce")
        if pd.notna(cutoff_dt) and idx_dt.min() < cutoff_dt < idx_dt.max():
            fig.add_vline(
                x=cutoff_dt,
                line_width=1.5,
                line_dash="dash",
                line_color=palette.ACCENT_OCHRE,
            )
            fig.add_annotation(
                x=cutoff_dt,
                y=1.0,
                yref="paper",
                text="Eğitim Kesimi (OOS Başlangıcı)",
                showarrow=False,
                xanchor="left",
                font=dict(size=10, color=palette.ACCENT_OCHRE_LIGHT),
            )

    fig.update_layout(
        **palette.PLOTLY_LAYOUT_DEFAULTS,
        yaxis_title="Kümülatif Getiri (%)",
        hovermode="x unified",
        dragmode=False,
        xaxis=dict(fixedrange=True),
        yaxis=dict(fixedrange=True),
    )
    st.plotly_chart(fig, width="stretch", config=LOCKED_PLOTLY_CONFIG)

    if use_kelly and result_kelly is not None:
        summary_rows = [result.strategy, result_kelly.strategy, result.buy_hold]
        indices = ["Model Stratejisi (Sabit)", "Model (Kelly Dinamik)", "Al ve Tut"]
    else:
        summary_rows = [result.strategy, result.buy_hold]
        indices = ["Model Stratejisi", "Al ve Tut"]

    summary = pd.DataFrame(summary_rows, index=indices)
    table = pd.DataFrame(
        {
            "Toplam Getiri (%)": summary["total_return"] * 100,
            "Sharpe Oranı": summary["sharpe"],
            "Maks. Değer Kaybı (%)": summary["max_drawdown"] * 100,
            "Kazanma Oranı (%)": summary["win_rate"] * 100,
            "Kâr Faktörü": summary["profit_factor"],
        }
    )
    st.dataframe(
        table,
        column_config={
            "Toplam Getiri (%)": st.column_config.NumberColumn(format="%.2f"),
            "Sharpe Oranı": st.column_config.NumberColumn(format="%.2f"),
            "Maks. Değer Kaybı (%)": st.column_config.NumberColumn(format="%.2f"),
            "Kazanma Oranı (%)": st.column_config.NumberColumn(format="%.1f"),
            "Kâr Faktörü": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    cost_text = (
        f"İşlem başına %{cost * 100:.2f} komisyon ve kayma maliyeti yansıtılmıştır · "
        if cost > 0
        else "Komisyon ve vergiler dahil değildir · "
    )
    st.caption(
        f"Strateji, yükseliş olasılığı %{threshold * 100:.0f} ve üzerindeyken hissede kalır, "
        "aksi halde nakde geçer (getiri %0). "
        f"Hissede kalınan gün oranı: %{result.exposure * 100:.0f} · "
        f"Pozisyon değişikliği: {result.trades} · "
        f"{cost_text}"
        "Geçmiş performans gelecekteki sonuçları garanti etmez."
    )

    s_m = result.strategy
    bh_m = result.buy_hold
    sortino_txt = f"{s_m['sortino']:.2f}" if np.isfinite(s_m["sortino"]) else "-"
    bh_sort_txt = f"{bh_m['sortino']:.2f}" if np.isfinite(bh_m["sortino"]) else "-"
    calmar_txt = f"{s_m['calmar']:.2f}" if np.isfinite(s_m["calmar"]) else "-"
    bh_calm_txt = f"{bh_m['calmar']:.2f}" if np.isfinite(bh_m["calmar"]) else "-"
    st.markdown(
        f"**Kurumsal Risk Özeti:** "
        f"CAGR `%{s_m['cagr'] * 100:+.1f}` *(Al-Tut: %{bh_m['cagr'] * 100:+.1f})* · "
        f"Sortino `{sortino_txt}` *(Al-Tut: {bh_sort_txt})* · "
        f"Calmar `{calmar_txt}` *(Al-Tut: {bh_calm_txt})*"
    )

    st.markdown(
        f'<div style="background: {palette.BG_SURFACE}; border: 1px solid {palette.BORDER_SUBTLE}; '
        f"border-left: 3px solid {palette.ACCENT_PEACOCK}; border-radius: 8px; "
        f'padding: 10px 14px; margin-top: 8px;">'
        f'<div style="font-size: 0.80rem; font-weight: 700; color: {palette.TEXT_PRIMARY}; '
        f'margin-bottom: 6px;">Bu Kıyaslama Grafiği Nasıl Okunmalı?</div>'
        f'<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); '
        f'gap: 10px; font-size: 0.77rem; color: {palette.TEXT_SECONDARY}; line-height: 1.4;">'
        f'<div><strong style="color: {palette.NEUTRAL_LINE};">Al ve Tut:</strong> '
        f"Hissenin 6 aylık saf piyasa getirisi (referans benchmark).</div>"
        f'<div><strong style="color: {palette.ACCENT_PEACOCK_LIGHT};">Model Stratejisi:</strong> '
        f"Yükseliş öngörüsünde hissede kalır, düşüş/belirsizde nakde geçer.</div>"
        f'<div><strong style="color: {palette.BULL_LIGHT};">Kelly Dinamik:</strong> '
        f"Pozisyon büyüklüğünü güven skoru ve oynaklığa göre otomatik ölçekler.</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )


def _render_threshold_and_calibration_panel(
    model,
    df_processed: pd.DataFrame,
    cost: float = 0.001,
) -> None:
    """Güven eşiği taraması ve olasılık kalibrasyonu paneli."""
    window = backtest.recent_window(df_processed, months=BACKTEST_MONTHS)
    probs = model.predict_proba(features.align_model_features(model, window))[:, 1]

    st.markdown("#### Güven Eşiği Hassasiyet Taraması (Threshold Sweep) & Olasılık Kalibrasyonu")
    lab_cost_pct = st.slider(
        "Tarama Komisyon & Kayma Oranı (%)",
        min_value=0.0,
        max_value=0.50,
        value=round(float(cost) * 100.0, 2),
        step=0.01,
        key="lab_sweep_cost_slider",
    )
    sweep_df = backtest.sweep_confidence_thresholds(window, probs, cost=lab_cost_pct / 100.0)
    st.dataframe(sweep_df, width="stretch", hide_index=True)

    if "next_close" in window.columns and window["next_close"].notna().sum() >= 10:
        valid_mask = window["next_close"].notna().to_numpy()
        y_real = (
            window.loc[valid_mask, "next_close"].to_numpy(dtype=float)
            > window.loc[valid_mask, "close"].to_numpy(dtype=float)
        ).astype(int)
        p_real = np.asarray(probs, dtype=float)[valid_mask]
        cal_stats = calibration.evaluate_calibration(y_real, p_real)
        rel_df, _ = calibration.compute_reliability_curve(y_real, p_real, n_bins=6)
        st.markdown(
            f"**Olasılık Kalibrasyonu:** Brier Skoru `{cal_stats['raw_brier']:.4f}` "
            f"*(< 0.25 yazı-turadan iyi)* · "
            f"Beklenen Kalibrasyon Hatası (ECE) `{cal_stats['raw_ece']:.4f}`"
        )
        if not rel_df.empty:
            fig_rel = go.Figure()
            fig_rel.add_trace(
                go.Scatter(
                    x=[0.35, 0.65],
                    y=[0.35, 0.65],
                    mode="lines",
                    name="Mükemmel Kalibrasyon (y=x)",
                    line={"color": palette.NEUTRAL_LINE, "dash": "dash"},
                )
            )
            fig_rel.add_trace(
                go.Scatter(
                    x=rel_df["mean_predicted"],
                    y=rel_df["observed_rate"],
                    mode="lines+markers",
                    name="Model Kalibrasyonu",
                    line={"color": palette.ACCENT_PEACOCK, "width": 2.5},
                    text=[f"n={c}" for c in rel_df["count"]],
                )
            )
            fig_rel.update_layout(
                **palette.PLOTLY_LAYOUT_DEFAULTS,
                height=260,
                margin=dict(l=10, r=10, t=25, b=10),
                xaxis_title="Tahmin Edilen Olasılık",
                yaxis_title="Gerçekleşen Yükseliş Oranı",
                dragmode=False,
                xaxis=dict(fixedrange=True),
                yaxis=dict(fixedrange=True),
            )
            st.plotly_chart(fig_rel, width="stretch", config=LOCKED_PLOTLY_CONFIG)


def _render_walk_forward_portfolio_panel(
    model,
    threshold: float = config.PROB_THRESHOLD_HIGH,
    cost: float = 0.001,
) -> None:
    """BIST 100 örneklem dışı Walk-Forward Top-K portföy backtesti paneli."""
    st.markdown("#### BIST 100 Örneklem Dışı Walk-Forward Portföy Backtesti (Top-K vs. XU100)")
    st.caption(
        "Yalnızca modelin eğitim kesiminden sonraki örneklem dışı (out-of-sample) günlerde, "
        "her gün güven eşiğini geçen en yüksek olasılıklı ilk K BIST 100 hissesine maliyetli "
        "(komisyon + kayma) yatırım simülasyonu yürütür."
    )
    pk1, pk2, pk3 = st.columns(3)
    lab_thr = pk1.slider(
        "Portföy Giriş Güven Eşiği", 0.50, 0.65, float(threshold), 0.01, key="wf_port_thr"
    )
    top_k = pk2.slider("Günlük Maks. Hisse Sayısı (Top-K)", 1, 10, 5, key="wf_port_top_k")
    port_cost = (
        pk3.slider(
            "Portföy İşlem Maliyeti (bps / binde)",
            0,
            30,
            max(10, int(round(cost * 10000))),
            key="wf_port_cost_bps",
        )
        / 10000.0
    )
    if st.button("BIST 100 Portföy Backtestini Çalıştır", key="run_wf_port_btn"):
        raw_all = get_cached_historical_dataset()
        if raw_all.empty:
            st.warning("Tarihsel BIST 100 veri seti bulunamadı.")
        else:
            with st.spinner("Örneklem dışı BIST 100 portföy backtesti hesaplanıyor..."):
                macro_tbl = features.extract_macro_table(raw_all)
                proc_all = features.add_features(raw_all, drop_incomplete_target=False)
                meta_info = model_metadata.load_metadata(config.MODEL_META_PATH) or {}
                cutoff_str = meta_info.get("data_cutoff_date")
                if cutoff_str:
                    oos_df = proc_all[proc_all["Date"] >= pd.to_datetime(cutoff_str)].copy()
                else:
                    oos_df = backtest.recent_window(proc_all, months=6)

                if len(oos_df) < 30:
                    st.info("Örneklem dışı portföy testi için yeterli veri yok.")
                else:
                    X_oos = features.align_model_features(model, oos_df)
                    oos_df["prob"] = model.predict_proba(X_oos)[:, 1]
                    xu_ret = (
                        macro_tbl["xu100_ret"]
                        if macro_tbl is not None and "xu100_ret" in macro_tbl.columns
                        else None
                    )
                    port_res = backtest.run_portfolio_backtest(
                        oos_df,
                        prob_col="prob",
                        threshold=lab_thr,
                        top_k=top_k,
                        cost=port_cost,
                        xu100_returns=xu_ret,
                    )
                    fig_p = go.Figure()
                    fig_p.add_trace(
                        go.Scatter(
                            x=port_res.curve.index,
                            y=port_res.curve["strategy"] * 100,
                            mode="lines",
                            name=f"AI Top-{top_k} Portföyü (Net)",
                            line={"color": palette.BULL_MAIN, "width": 2.5},
                        )
                    )
                    fig_p.add_trace(
                        go.Scatter(
                            x=port_res.curve.index,
                            y=port_res.curve["equal_weight_bist100"] * 100,
                            mode="lines",
                            name="BIST 100 Eşit Ağırlık",
                            line={"color": palette.NEUTRAL_LINE, "dash": "dot"},
                        )
                    )
                    if "xu100" in port_res.curve.columns:
                        fig_p.add_trace(
                            go.Scatter(
                                x=port_res.curve.index,
                                y=port_res.curve["xu100"] * 100,
                                mode="lines",
                                name="XU100 Al-Tut",
                                line={"color": palette.ACCENT_OCHRE, "dash": "dash"},
                            )
                        )
                    fig_p.update_layout(
                        **palette.PLOTLY_LAYOUT_DEFAULTS,
                        height=320,
                        yaxis_title="Kümülatif Net Getiri (%)",
                        hovermode="x unified",
                        dragmode=False,
                        xaxis=dict(fixedrange=True),
                        yaxis=dict(fixedrange=True),
                    )
                    st.plotly_chart(fig_p, width="stretch", config=LOCKED_PLOTLY_CONFIG)

                    pm1, pm2, pm3, pm4 = st.columns(4)
                    ew_ret = port_res.equal_weight["total_return"] * 100
                    pm1.metric(
                        "Portföy Net Getiri",
                        f"%{port_res.strategy['total_return'] * 100:+.2f}",
                        delta=f"BIST 100 EA: %{ew_ret:+.2f}",
                    )
                    ps_s = port_res.strategy["sharpe"]
                    pm2.metric("Portföy Sharpe", f"{ps_s:.2f}" if np.isfinite(ps_s) else "-")
                    ps_so = port_res.strategy["sortino"]
                    pm3.metric("Portföy Sortino", f"{ps_so:.2f}" if np.isfinite(ps_so) else "-")
                    pm4.metric(
                        "Maks. Düşüş",
                        f"%{port_res.strategy['max_drawdown'] * 100:.2f}",
                        delta=f"Ort. Hisse: {port_res.avg_positions:.1f}",
                    )


def render_backtest_lab_section(
    model,
    df_processed: pd.DataFrame,
    threshold: float = config.PROB_THRESHOLD_HIGH,
    cost: float = 0.001,
) -> None:
    """Güven eşiği taraması, olasılık kalibrasyonu ve BIST 100 Walk-Forward portföy laboratuvarı."""
    st.subheader("Strateji & Portföy Laboratuvarı", anchor=False)
    _render_threshold_and_calibration_panel(model, df_processed, cost=cost)
    st.markdown("---")
    _render_walk_forward_portfolio_panel(model, threshold=threshold, cost=cost)


def render_simulation_hub_section(
    selected_ticker: str,
    model,
    df_processed: pd.DataFrame,
    threshold: float = config.PROB_THRESHOLD_HIGH,
    cost: float = 0.001,
) -> None:
    """Sanal Portföy, Makro Şok, Walk-Forward ve Kalibrasyonu birleştiren 4 sekmeli merkez."""
    st.subheader("Simülasyon & Strateji Merkezi", anchor=False)
    tab_paper, tab_macro, tab_wf, tab_cal = st.tabs(
        [
            "Sanal Portföy (TL)",
            "Makro Şok (Tornado)",
            "BIST 100 Walk-Forward",
            "Eşik & Kalibrasyon",
        ]
    )
    with tab_paper:
        render_paper_trading_simulator_section(
            selected_ticker=selected_ticker,
            full_df=df_processed,
            model=model,
            cost=cost,
        )
    with tab_macro:
        render_macro_shock_section(selected_ticker, show_header=False)
    with tab_wf:
        _render_walk_forward_portfolio_panel(model, threshold=threshold, cost=cost)
    with tab_cal:
        _render_threshold_and_calibration_panel(model, df_processed, cost=cost)


def render_risk_sizing_section(selected_ticker: str, prob: float, volatility: float) -> None:
    """Kelly Kriteri ve volatiliteye duyarlı pozisyon boyutlandırma bölümü."""
    st.markdown("#### Sermaye Tahsisi & Pozisyon Boyutlandırma (Kelly)")
    rec = risk_sizing.recommend_position_size(
        selected_ticker,
        prob=prob,
        volatility=volatility,
        min_threshold=config.PROB_THRESHOLD_HIGH,
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        render_kpi_card(
            "Önerilen Hisse Payı",
            f"%{rec.position_size * 100:.1f}",
            f"Ham Kelly: %{rec.kelly_raw * 100:.1f}",
            palette.BULL_MAIN,
            palette.BULL_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        render_kpi_card(
            "Önerilen Nakit Payı",
            f"%{rec.cash_size * 100:.1f}",
            f"Volatilite Çarpanı: {rec.vol_multiplier:.2f}x",
            palette.ACCENT_PEACOCK,
            palette.ACCENT_PEACOCK_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        render_kpi_card(
            "Risk Seviyesi",
            str(rec.risk_level),
            f"Hisse Oynaklığı: %{volatility * 100:.1f} (Hedef %25)",
            palette.ACCENT_OCHRE,
            palette.TEXT_PRIMARY,
        ),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    st.info(rec.summary_note)


def _build_kv_group_card(
    title: str,
    rows: list[tuple[str, str, str]],
    accent_color: str,
) -> str:
    """Sanzo Wada stilinde anahtar-değer satırlarından oluşan gruplanmış kart HTML'i üretir."""
    row_blocks: list[str] = []
    for idx, (label, value, value_color) in enumerate(rows):
        top_border = f"border-top: 1px solid {palette.BORDER_SUBTLE};" if idx > 0 else ""
        row_blocks.append(
            f'<div style="display: flex; justify-content: space-between; align-items: baseline; '
            f'gap: 10px; padding: 7px 0; {top_border}">'
            f'<span style="font-size: 0.80rem; color: {palette.TEXT_MUTED}; font-weight: 500;">'
            f"{label}</span>"
            f'<span style="font-size: 0.86rem; color: {value_color}; font-weight: 700; '
            f'text-align: right;">{value}</span>'
            f"</div>"
        )
    rows_html = "".join(row_blocks)
    return (
        f'<div style="background-color: {palette.BG_SURFACE}; '
        f"border: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-top: 3px solid {accent_color}; border-radius: 10px; "
        f"padding: 14px 16px; margin-bottom: 12px; min-height: 168px; "
        f'box-shadow: 0 4px 12px rgba(0,0,0,0.20);">'
        f'<div style="font-size: 0.82rem; font-weight: 700; color: {palette.TEXT_PRIMARY}; '
        f"letter-spacing: 0.2px; padding-bottom: 8px; margin-bottom: 4px; "
        f'border-bottom: 1px solid {palette.BORDER_SUBTLE};">{title}</div>'
        f"{rows_html}"
        f"</div>"
    )


def render_financial_tools_section(
    selected_ticker: str,
    full_df: pd.DataFrame,
    current_price: float,
) -> None:
    """ADX trend gücü, Golden Cross, Pivot ve Risk/Ödül analizini gruplanmış kartlarla sunar."""
    pivots = multi_horizon.calculate_pivot_levels(full_df)
    trend = multi_horizon.calculate_trend_strength(full_df)
    s1 = pivots.get("s1", current_price * 0.97)
    r1 = pivots.get("r1", current_price * 1.03)
    rr = multi_horizon.calculate_risk_reward(current_price, s1, r1)

    st.markdown("#### Profesyonel Finansal Göstergeler & Risk Masası")

    if trend["golden_cross"]:
        cross_label = "Golden Cross"
        cross_val = "Aktif (SMA 50 > SMA 200)"
        cross_color = palette.BULL_LIGHT
        trend_accent = palette.BULL_MAIN
    elif trend["death_cross"]:
        cross_label = "Death Cross"
        cross_val = "Aktif (SMA 50 < SMA 200)"
        cross_color = palette.BEAR_LIGHT
        trend_accent = palette.BEAR_MAIN
    else:
        cross_label = "Trend Kesişimi"
        cross_val = "Nötr / Yeterli veri yok"
        cross_color = palette.TEXT_MUTED
        trend_accent = palette.ACCENT_PEACOCK

    trend_card = _build_kv_group_card(
        title="Trend Gücü & İvme",
        rows=[
            ("ADX (14)", f"{trend['adx']} ({trend['trend_strength']})", palette.TEXT_PRIMARY),
            (cross_label, cross_val, cross_color),
        ],
        accent_color=trend_accent,
    )

    p_val = pivots.get("pivot", current_price)
    r2_val = pivots.get("r2", current_price * 1.05)
    s2_val = pivots.get("s2", current_price * 0.95)
    sr_card = _build_kv_group_card(
        title="Destek & Direnç Seviyeleri (TL)",
        rows=[
            ("Direnç 2 (R2) / R1", f"{r2_val:.2f} | {r1:.2f} TL", palette.BEAR_LIGHT),
            ("Pivot (P)", f"{p_val:.2f} TL", palette.ACCENT_OCHRE_LIGHT),
            ("Destek 1 (S1) / S2", f"{s1:.2f} | {s2_val:.2f} TL", palette.BULL_LIGHT),
        ],
        accent_color=palette.ACCENT_OCHRE,
    )

    rr_label = str(rr["label"])
    rr_upper = rr_label.upper()
    if "CAZ" in rr_upper or "GÜÇ" in rr_upper or "İYİ" in rr_upper:
        rr_color = palette.BULL_LIGHT
        rr_accent = palette.BULL_MAIN
    elif "ZAYIF" in rr_upper or "RİSK" in rr_upper or "DÜŞÜK" in rr_upper:
        rr_color = palette.BEAR_LIGHT
        rr_accent = palette.BEAR_MAIN
    else:
        rr_color = palette.WARN_LIGHT
        rr_accent = palette.WARN_MAIN

    rr_card = _build_kv_group_card(
        title="Risk / Ödül Oranı (R:R)",
        rows=[
            ("R:R Oranı", rr_label, rr_color),
            ("Potansiyel Kâr (R1)", f"+{rr['potential_gain_tl']:.2f} TL", palette.BULL_LIGHT),
            ("Potansiyel Risk (S1)", f"-{rr['potential_risk_tl']:.2f} TL", palette.BEAR_LIGHT),
        ],
        accent_color=rr_accent,
    )

    c1, c2, c3 = st.columns(3)
    c1.markdown(trend_card, unsafe_allow_html=True)
    c2.markdown(sr_card, unsafe_allow_html=True)
    c3.markdown(rr_card, unsafe_allow_html=True)

    fib_382 = pivots.get("fib_382")
    fib_500 = pivots.get("fib_500")
    fib_618 = pivots.get("fib_618")
    if fib_382 and fib_500 and fib_618:
        fib_html = (
            f'<div style="background-color: {palette.BG_SURFACE}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; "
            f"border-left: 3px solid {palette.ACCENT_PEACOCK}; border-radius: 10px; "
            f'padding: 12px 16px; margin-bottom: 12px;">'
            f'<div style="font-size: 0.78rem; font-weight: 700; color: {palette.TEXT_MUTED}; '
            f'text-transform: uppercase; letter-spacing: 0.4px; margin-bottom: 8px;">'
            f"Fibonacci Seviyeleri</div>"
            f'<div style="display: grid; '
            f'grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px;">'
            f'<div style="background-color: {palette.BG_ELEVATED}; '
            f'border: 1px solid {palette.BORDER_SUBTLE}; border-radius: 8px; padding: 8px 12px;">'
            f'<div style="font-size: 0.75rem; color: {palette.TEXT_MUTED};">%38.2 Düzeltme</div>'
            f'<div style="font-size: 0.96rem; font-weight: 700; color: {palette.TEXT_PRIMARY};">'
            f"{fib_382:.2f} TL</div></div>"
            f'<div style="background-color: {palette.BG_ELEVATED}; '
            f'border: 1px solid {palette.BORDER_SUBTLE}; border-radius: 8px; padding: 8px 12px;">'
            f'<div style="font-size: 0.75rem; color: {palette.TEXT_MUTED};">%50.0 (Denge)</div>'
            f'<div style="font-size: 0.96rem; font-weight: 700; '
            f'color: {palette.ACCENT_OCHRE_LIGHT};">{fib_500:.2f} TL</div></div>'
            f'<div style="background-color: {palette.BG_ELEVATED}; '
            f'border: 1px solid {palette.BORDER_SUBTLE}; border-radius: 8px; padding: 8px 12px;">'
            f'<div style="font-size: 0.75rem; color: {palette.TEXT_MUTED};">'
            f"%61.8 (Altın Oran)</div>"
            f'<div style="font-size: 0.96rem; font-weight: 700; '
            f'color: {palette.ACCENT_PEACOCK_LIGHT};">{fib_618:.2f} TL</div></div>'
            f"</div></div>"
        )
        st.markdown(fib_html, unsafe_allow_html=True)

    exits = patterns.calculate_atr_exit_levels(full_df)
    if exits is not None:
        atr_html = (
            f'<div style="background-color: {palette.BG_SURFACE}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; "
            f"border-top: 3px solid {palette.ACCENT_OCHRE}; border-radius: 10px; "
            f"padding: 14px 16px; margin-bottom: 12px; "
            f'box-shadow: 0 4px 12px rgba(0,0,0,0.20);">'
            f'<div style="font-size: 0.84rem; font-weight: 700; color: {palette.TEXT_PRIMARY}; '
            f"padding-bottom: 8px; margin-bottom: 12px; "
            f'border-bottom: 1px solid {palette.BORDER_SUBTLE};">'
            f"Dinamik ATR Tabanlı Çıkış ve Hedef Seviyeleri (14G ATR)</div>"
            f'<div style="display: grid; '
            f'grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px;">'
            f'<div style="background-color: {palette.BG_ELEVATED}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; "
            f'border-left: 3px solid {palette.BEAR_MAIN}; border-radius: 8px; padding: 10px 12px;">'
            f'<div style="font-size: 0.78rem; color: {palette.TEXT_SECONDARY}; font-weight: 600;">'
            f"Zarar Kes (Stop-Loss)</div>"
            f'<div style="font-size: 1.05rem; font-weight: 800; color: {palette.TEXT_PRIMARY}; '
            f'margin: 4px 0 2px 0;">{exits.stop_loss:.2f} TL '
            f'<span style="font-size: 0.84rem; color: {palette.BEAR_LIGHT};">'
            f"(%{exits.stop_loss_pct:.1f})</span></div>"
            f'<div style="font-size: 0.74rem; color: {palette.TEXT_MUTED};">'
            f"1.5 × ATR Koruma Seviyesi</div></div>"
            f'<div style="background-color: {palette.BG_ELEVATED}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; "
            f'border-left: 3px solid {palette.BULL_MAIN}; border-radius: 8px; padding: 10px 12px;">'
            f'<div style="font-size: 0.78rem; color: {palette.TEXT_SECONDARY}; font-weight: 600;">'
            f"Kâr Al 1 (Hedef 1)</div>"
            f'<div style="font-size: 1.05rem; font-weight: 800; color: {palette.TEXT_PRIMARY}; '
            f'margin: 4px 0 2px 0;">{exits.take_profit_1:.2f} TL '
            f'<span style="font-size: 0.84rem; color: {palette.BULL_MAIN};">'
            f"(+%{exits.take_profit_1_pct:.1f})</span></div>"
            f'<div style="font-size: 0.74rem; color: {palette.TEXT_MUTED};">'
            f"2.0 × ATR İlk Kâr Realizasyonu</div></div>"
            f'<div style="background-color: {palette.BG_ELEVATED}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; "
            f"border-left: 3px solid {palette.BULL_LIGHT}; "
            f'border-radius: 8px; padding: 10px 12px;">'
            f'<div style="font-size: 0.78rem; color: {palette.TEXT_SECONDARY}; font-weight: 600;">'
            f"Kâr Al 2 (Hedef 2)</div>"
            f'<div style="font-size: 1.05rem; font-weight: 800; color: {palette.TEXT_PRIMARY}; '
            f'margin: 4px 0 2px 0;">{exits.take_profit_2:.2f} TL '
            f'<span style="font-size: 0.84rem; color: {palette.BULL_LIGHT};">'
            f"(+%{exits.take_profit_2_pct:.1f})</span></div>"
            f'<div style="font-size: 0.74rem; color: {palette.TEXT_MUTED};">'
            f"3.0 × ATR Trend Sürme Hedefi</div></div>"
            f"</div></div>"
        )
        st.markdown(atr_html, unsafe_allow_html=True)


def render_patterns_and_sr_section(
    selected_ticker: str,
    full_df: pd.DataFrame,
) -> None:
    """Klasik Japon mum formasyonları ve dinamik kırılım analizini render eder."""
    sr = patterns.calculate_support_resistance(full_df)
    c_patterns = patterns.detect_candlestick_patterns(full_df, lookback=5)

    st.markdown("---")
    st.markdown("#### Mum Formasyonları & Destek / Direnç Kırılım Radarı")
    if sr is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            render_kpi_card(
                "Kırılım / Durum",
                str(sr.status_label),
                "Anlık destek/direnç konumu",
                palette.ACCENT_OCHRE,
                palette.TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )
        c2.markdown(
            render_kpi_card(
                "Direnç (R1)",
                f"{sr.resistance_1:.2f} TL",
                f"Uzaklık: {sr.distance_to_resistance_pct:+.1f}%",
                palette.BEAR_MAIN,
                palette.BEAR_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        c3.markdown(
            render_kpi_card(
                "Pivot Seviyesi",
                f"{sr.pivot:.2f} TL",
                "Günlük denge noktası",
                palette.ACCENT_PEACOCK,
                palette.ACCENT_PEACOCK_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        c4.markdown(
            render_kpi_card(
                "Destek (S1)",
                f"{sr.support_1:.2f} TL",
                f"Uzaklık: -{sr.distance_to_support_pct:.1f}%",
                palette.BULL_MAIN,
                palette.BULL_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    if c_patterns:
        st.markdown("##### Son Günlerde Tespit Edilen Mum Formasyonları:")
        for p in c_patterns[-4:]:
            st.markdown(
                f"* **{p.label}** ({p.date}): {p.description} "
                f"*(Sinyal Gücü: %{p.strength * 100:.0f})*"
            )
    else:
        st.caption(
            "Son 5 işlem gününde belirgin bir dönüş formasyonu "
            "(Çekiç, Boğa/Ayı Yutan vb.) tespit edilmedi; fiyat konsolidasyon bandında."
        )


def render_paper_trading_simulator_section(
    selected_ticker: str,
    full_df: pd.DataFrame,
    model,
    cost: float = 0.001,
) -> None:
    """TL bazlı sanal portföy ve kâğıt üzerinde alım-satım simülatörü."""
    st.subheader(
        "Sanal Portföy & Kâğıt Üzerinde İşlem Simülatörü (Paper Trading)",
        anchor=False,
    )
    st.markdown(
        f"**{selected_ticker}** için belirleyeceğiniz sanal sermaye ile yapay zeka modelinin "
        f"ürettiği olasılık sinyalleri doğrultusunda işlem yapılsaydı portföyünüzün nasıl "
        f"büyüyeceğini ve 'Al ve Tut' stratejisine göre ne kadar **Alfa (Ekstra Getiri)** "
        f"sağlandığını simüle edin."
    )

    c_cap, c_thr, c_cost = st.columns(3)
    with c_cap:
        init_cap = st.number_input(
            "Başlangıç Sermayesi (TL)",
            min_value=10_000,
            max_value=5_000_000,
            value=100_000,
            step=10_000,
            key=f"sim_cap_input_{selected_ticker}",
            help="Sanal portföy başlangıç nakit bakiyesi.",
        )
    with c_thr:
        sim_thr = st.slider(
            "İşleme Giriş Olasılığı Eşiği",
            min_value=0.50,
            max_value=0.70,
            value=0.53,
            step=0.01,
            key=f"sim_thresh_slider_{selected_ticker}",
            help="Model güveni bu değerin üzerine çıktığında AL, altına düştüğünde NAKDE GEÇ.",
        )
    with c_cost:
        sim_comm = st.slider(
            "Komisyon & Kayma Oranı (%)",
            min_value=0.0,
            max_value=0.50,
            value=round(float(cost) * 100.0, 2),
            step=0.01,
            key=f"sim_cost_slider_{selected_ticker}",
            help="Alım/satım işlemlerinde düşülecek maliyet (BIST ortalaması ~%0.10).",
        )
        cost = sim_comm / 100.0

    window = backtest.recent_window(full_df, months=BACKTEST_MONTHS)
    if len(window) < 10:
        st.caption("Yeterli geçmiş veri bulunamadığı için simülasyon hesaplanamadı.")
        return

    probs = model.predict_proba(features.align_model_features(model, window))[:, 1]
    sim_res = simulator.simulate_investment(
        frame=window[["Date", "close"]],
        probs=probs,
        threshold=sim_thr,
        initial_capital=float(init_cap),
        cost=cost,
    )

    if sim_res is None:
        st.warning("Simülasyon hesaplanamadı.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        render_kpi_card(
            "Son Portföy Değeri",
            f"{sim_res.final_value:,.2f} TL",
            f"Toplam Getiri: %{sim_res.total_return_pct:+.1f}",
            palette.BULL_MAIN if sim_res.total_return_pct >= 0 else palette.BEAR_MAIN,
            palette.BULL_LIGHT if sim_res.total_return_pct >= 0 else palette.BEAR_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    m2.markdown(
        render_kpi_card(
            "Net Kâr / Zarar",
            f"{sim_res.net_profit_tl:+,.2f} TL",
            f"Komisyon: {sim_res.total_commission_paid:,.2f} TL",
            palette.ACCENT_OCHRE,
            palette.BULL_LIGHT if sim_res.net_profit_tl >= 0 else palette.BEAR_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    m3.markdown(
        render_kpi_card(
            "Al ve Tut (Benchmark)",
            f"{sim_res.buy_hold_final_value:,.2f} TL",
            f"Alfa: {sim_res.alpha_tl:+,.2f} TL",
            palette.ACCENT_PEACOCK,
            palette.ACCENT_PEACOCK_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    m4.markdown(
        render_kpi_card(
            "Kazanma Oranı",
            f"%{sim_res.win_rate * 100:.1f}",
            (
                f"{sim_res.winning_trades}/{sim_res.trades_count} İşlem · "
                f"Max DD: -%{sim_res.max_drawdown_pct:.1f}"
            ),
            palette.BULL_DEEP,
            palette.TEXT_PRIMARY,
        ),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    if not sim_res.daily_timeline.empty:
        fig_sim = go.Figure()
        fig_sim.add_trace(
            go.Scatter(
                x=sim_res.daily_timeline["Date"],
                y=sim_res.daily_timeline["portfolio_value"],
                mode="lines",
                name="Yapay Zeka Portföyü",
                line=dict(color=palette.BULL_MAIN, width=2.5),
            )
        )
        fig_sim.add_trace(
            go.Scatter(
                x=sim_res.daily_timeline["Date"],
                y=sim_res.daily_timeline["buy_hold_value"],
                mode="lines",
                name="Al ve Tut (Buy & Hold)",
                line=dict(color=palette.NEUTRAL_LINE, width=1.5, dash="dash"),
            )
        )
        fig_sim.update_layout(
            **palette.PLOTLY_LAYOUT_DEFAULTS,
            height=380,
            yaxis_title="Portföy Değeri (TL)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=30, b=20),
            dragmode=False,
            xaxis=dict(fixedrange=True),
            yaxis=dict(fixedrange=True),
            hovermode="x unified",
        )
        st.plotly_chart(fig_sim, width="stretch", config=LOCKED_PLOTLY_CONFIG)


def render_risk_desk_section(
    selected_ticker: str,
    input_data: pd.DataFrame,
    full_df: pd.DataFrame,
    current_price: float,
    prob: float,
    signal_int: int = 1,
) -> None:
    """Profesyonel göstergeler, piyasa şoku kalkanı, mum formasyonları, makro ve Kelly masası."""
    st.subheader("Risk Masası & Teknik Detaylar", anchor=False)
    render_risk_shock_banner(input_data, full_df, prob=prob, signal_int=signal_int)
    render_financial_tools_section(
        selected_ticker=selected_ticker,
        full_df=full_df,
        current_price=current_price,
    )
    render_patterns_and_sr_section(selected_ticker, full_df)

    macro_cols = ["xu100_ret", "rel_strength_bist", "usdtry_change"]
    if all(col in input_data.columns for col in macro_cols):
        st.markdown("---")
        st.markdown("#### Makro Piyasa Göstergeleri (BIST 100 & USD/TRY)")
        m1, m2, m3 = st.columns(3)
        xu_pct = float(input_data["xu100_ret"].iloc[-1] * 100)
        rel_pct = float(input_data["rel_strength_bist"].iloc[-1] * 100)
        fx_pct = float(input_data["usdtry_change"].iloc[-1] * 100)
        m1.markdown(
            render_kpi_card(
                "BIST 100 Getirisi",
                f"%{xu_pct:+.2f}",
                "Endeks günlük yönü",
                palette.BULL_MAIN if xu_pct >= 0 else palette.BEAR_MAIN,
                palette.BULL_LIGHT if xu_pct >= 0 else palette.BEAR_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        m2.markdown(
            render_kpi_card(
                "BIST 100 Rölatif Güç",
                f"%{rel_pct:+.2f}",
                f"{selected_ticker} endeks farkı",
                palette.ACCENT_PEACOCK,
                palette.BULL_LIGHT if rel_pct >= 0 else palette.BEAR_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(
            render_kpi_card(
                "USD/TRY Değişimi",
                f"%{fx_pct:+.2f}",
                "Günlük kur hareketi",
                palette.ACCENT_OCHRE,
                palette.TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if len(full_df) >= 10:
        d_vol = float(full_df["close"].pct_change(fill_method=None).tail(20).std())
        if np.isnan(d_vol) or d_vol <= 0:
            d_vol = 0.02
    else:
        d_vol = 0.02
    annual_vol = float(np.clip(d_vol * np.sqrt(252.0), 0.10, 0.80))
    render_risk_sizing_section(selected_ticker, prob, annual_vol)
