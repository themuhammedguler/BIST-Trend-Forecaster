"""Temel Analiz, KAP LLM Yorumu, Kantitatif Karne, Makro Şok ve Rakip Kıyaslama görünümleri."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.core import config, rate_limiter
from src.fundamental import fundamental_rag, kap_llm, kap_news
from src.ui import palette
from src.ui.components import (
    LOCKED_PLOTLY_CONFIG,
    render_kpi_card,
    render_lazy_ticker_header,
)

_LLM_LIMITER = rate_limiter.SlidingWindowRateLimiter(max_per_minute=4, max_per_hour=20)
_LLM_TS_STATE_KEY = "llm_request_timestamps"


def _consume_llm_quota() -> rate_limiter.RateLimitResult:
    """Oturum bazlı LLM sorgu kotasını kontrol eder ve izinliyse tüketir."""
    prev = st.session_state.get(_LLM_TS_STATE_KEY, [])
    result = _LLM_LIMITER.check_and_consume(prev)
    st.session_state[_LLM_TS_STATE_KEY] = result.updated_timestamps
    return result


@st.cache_data(ttl=900, show_spinner=False)
def get_cached_fundamental_report(ticker: str) -> fundamental_rag.FundamentalReport | None:
    """Tekil hisse için temel analiz raporunu 15 dakika boyunca önbellekte tutar."""
    return fundamental_rag.fetch_fundamental_report(ticker)


def render_kap_llm_section(
    selected_ticker: str,
    report: fundamental_rag.FundamentalReport | None = None,
) -> None:
    """KAP bildirimlerini ve hız sınırlayıcı korumalı LLM temel analiz özetini gösterir."""
    st.subheader("Yapay Zeka Temel Analiz & KAP Yorumu", anchor=False)
    disclosures = kap_news.fetch_latest_disclosures(selected_ticker, limit=5)
    is_rag_source = False
    has_signal = any(d.category != kap_news.EventCategory.NEUTRAL for d in disclosures)
    if (not disclosures or not has_signal) and report is not None and report.recent_disclosures:
        disclosures = fundamental_rag.convert_disclosures_to_kap(
            selected_ticker, report.recent_disclosures
        )
        is_rag_source = True

    # Aynı hisse + bildirim kümesi için oturum içi önbellek ve hız sınırlayıcı koruması
    disc_sig = "|".join(f"{d.publish_date}:{d.title[:40]}" for d in disclosures)
    cache_key = f"kap_llm_cache::{selected_ticker}::{disc_sig}"
    cached_analysis = st.session_state.get(cache_key)
    quota_warning: str | None = None

    if cached_analysis is not None:
        analysis = cached_analysis
    else:
        has_live_key = bool(kap_llm._get_api_key()) if hasattr(kap_llm, "_get_api_key") else False
        if has_live_key and disclosures:
            rl = _consume_llm_quota()
            if rl.allowed:
                analysis = kap_llm.analyze_disclosures_with_llm(selected_ticker, disclosures)
            else:
                quota_warning = rl.message
                analysis = kap_llm.analyze_disclosures_with_llm(
                    selected_ticker, disclosures, api_key=""
                )
        else:
            analysis = kap_llm.analyze_disclosures_with_llm(selected_ticker, disclosures)
        st.session_state[cache_key] = analysis

    if quota_warning:
        st.warning(quota_warning)

    if is_rag_source:
        if analysis.provider == "gemini":
            provider_badge = "Yapay Zeka (Gemini)"
        else:
            provider_badge = "Kurumsal KAP Arşivi"
    else:
        provider_badge = (
            "Yapay Zeka (Gemini)"
            if analysis.provider == "gemini"
            else "Otomatik Haber Sınıflandırıcı"
            if analysis.provider == "rule_based"
            else "Bildirim Yok"
        )
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        render_kpi_card(
            "KAP Etki Rozeti",
            str(analysis.badge),
            "Haber akışı yön değerlendirmesi",
            palette.ACCENT_OCHRE,
            palette.TEXT_PRIMARY,
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        render_kpi_card(
            "Etki Skoru",
            f"{analysis.impact_score:+.2f}",
            "-1.0 (Negatif) ile +1.0 (Pozitif) arası",
            palette.BULL_MAIN if analysis.impact_score >= 0 else palette.BEAR_MAIN,
            palette.BULL_LIGHT if analysis.impact_score >= 0 else palette.BEAR_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        render_kpi_card(
            "Analiz Motoru",
            provider_badge,
            "Aktif temel analiz kaynağı",
            palette.ACCENT_PEACOCK,
            palette.ACCENT_PEACOCK_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    if analysis.summary:
        st.markdown(f"**Özet Değerlendirme:** {analysis.summary}")

    st.markdown("**Finansal Öne Çıkanlar (Temel Göstergeler):**")
    for bullet in analysis.bullets:
        st.markdown(f"- {bullet}")

    if not disclosures and report is not None and report.fundamental_summary:
        pe_val = f"{report.key_metrics.pe_ratio:.2f}" if report.key_metrics.pe_ratio else "—"
        pb_val = f"{report.key_metrics.pb_ratio:.2f}" if report.key_metrics.pb_ratio else "—"
        st.info(
            f"**Kurumsal Bilanço Köprüsü:** Son günlerde olağanüstü anlık bir KAP bildirimi "
            f"(ihale, SPK tedbiri, geri alım vb.) bulunmamaktadır. Şirketin güncel dönem "
            f"**Bilanço Görünümü: {report.badge}** (F/K: `{pe_val}`, PD/DD: `{pb_val}`).\n\n"
            f"Dönemsel kârlılık, büyüme katalizörleri ve risk faktörleri için sol menüdeki "
            f"**'Kantitatif Karne & Rakip Analizi'** sekmesini inceleyebilirsiniz."
        )

    if analysis.error_message:
        st.caption(f"Not: {analysis.error_message}")

    if is_rag_source and report is not None and report.recent_disclosures:
        st.markdown("---")
        st.markdown("**Son KAP & Finansal Bildirimleri (Kurumsal Arşiv):**")
        formatted_rows = []
        for item in report.recent_disclosures:
            etki_val = str(item.get("Etki", item.get("impact", "Nötr")))
            if any(pos in etki_val.lower() for pos in ["pozitif", "olumlu", "positive"]):
                etki_badge = "Pozitif"
            elif any(neg in etki_val.lower() for neg in ["negatif", "olumsuz", "negative"]):
                etki_badge = "Negatif"
            else:
                etki_badge = "Nötr"
            formatted_rows.append(
                {
                    "Tarih": item.get("Tarih", item.get("date", "—")),
                    "Kategori": item.get("Kategori", item.get("category", "KAP")),
                    "Başlık": item.get("Başlık", item.get("title", "—")),
                    "Etki": etki_badge,
                }
            )
        st.dataframe(pd.DataFrame(formatted_rows), hide_index=True, width="stretch")
    elif disclosures:
        st.markdown("---")
        st.markdown("**Son KAP Bildirimleri & Şirket Haberleri:**")
        disc_table = pd.DataFrame(
            [
                {
                    "Tarih": d.publish_date,
                    "Kategori": d.badge,
                    "Başlık": d.title,
                }
                for d in disclosures
            ]
        )
        st.dataframe(disc_table, width="stretch")


def render_fundamental_summary_section(
    selected_ticker: str,
    report: fundamental_rag.FundamentalReport | None = None,
) -> None:
    """Bilanço özeti, temel değerleme çarpanları, katalizörler ve risk faktörlerini gösterir."""
    st.subheader("Bilanço & Temel Görünüm Özeti", anchor=False)
    if report is None:
        report = get_cached_fundamental_report(selected_ticker)

    if report is None:
        st.caption(
            f"{selected_ticker} için önceden üretilmiş statik bilanço özeti bulunamadı. "
            "Sol menünün altındaki Chatbot bağlantısından canlı RAG analizini başlatabilirsiniz."
        )
        return

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Temel Görünüm:** {report.badge}")
    c2.markdown(f"**Rapor Tarihi:** `{report.report_date or 'Güncel'}`")
    source_badge = "Canlı Finansal API" if report.source == "api" else "Kurumsal Bilanço Arşivi"
    c3.markdown(f"**Veri Kaynağı:** `{source_badge}`")

    if report.fundamental_summary:
        st.markdown(f"**Bilanço & Faaliyet Özeti:**\n\n{report.fundamental_summary}")

    km = report.key_metrics
    r_col1, r_col2, r_col3, r_col4 = st.columns(4)
    pe_str = f"{km.pe_ratio:.2f}" if km.pe_ratio is not None else "—"
    pb_str = f"{km.pb_ratio:.2f}" if km.pb_ratio is not None else "—"
    r_col1.markdown(
        render_kpi_card("F/K Oranı", pe_str, "Fiyat / Kazanç", palette.ACCENT_OCHRE),
        unsafe_allow_html=True,
    )
    r_col2.markdown(
        render_kpi_card("PD/DD Oranı", pb_str, "Piyasa / Defter Değeri", palette.ACCENT_PEACOCK),
        unsafe_allow_html=True,
    )
    r_col3.markdown(
        render_kpi_card(
            "Net Kâr Trendi",
            str(km.net_profit_margin_trend),
            "Dönemsel marj yönü",
            palette.BULL_MAIN,
        ),
        unsafe_allow_html=True,
    )
    r_col4.markdown(
        render_kpi_card(
            "Borçluluk", str(km.debt_to_equity), "Finansal kaldıraç profili", palette.WARN_MAIN
        ),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    if report.catalysts or report.risk_factors:
        cat_col, risk_col = st.columns(2)
        with cat_col:
            if report.catalysts:
                st.markdown("**Yukarı Yönlü Katalizörler & Büyüme Faktörleri:**")
                for cat in report.catalysts:
                    st.markdown(f"- {cat}")
        with risk_col:
            if report.risk_factors:
                st.markdown("**Temel ve Finansal Risk Faktörleri:**")
                for risk in report.risk_factors:
                    st.markdown(f"- {risk}")


def render_quant_and_peer_section(selected_ticker: str) -> None:
    """Derin Kantitatif Karne, Bilanço Özeti ve Eşler Arası (Peer) Rakip Kıyaslama görünümü."""
    render_lazy_ticker_header(selected_ticker)
    tab_quant, tab_peer = st.tabs(["Kantitatif Karne & Bilanço", "Rakip Kıyaslama Matrisi"])

    with tab_quant:
        st.subheader(
            "Derin Kantitatif Karne (DuPont ROE • Altman Z • DCF • Temettü)",
            anchor=False,
        )
        quant_data = fundamental_rag.fetch_quant_metrics(selected_ticker)
        q_src = (
            "Canlı Finansal API"
            if quant_data.get("source") == "api_v2"
            else "Finansal Referans Motoru"
        )
        st.caption(f"Veri Kaynağı: **{q_src}**")
        dup = quant_data.get("dupont", {})
        alt = quant_data.get("altman_z", {})
        dcf = quant_data.get("dcf_valuation", {})
        div = quant_data.get("dividend_safety", {})

        q_col1, q_col2, q_col3, q_col4 = st.columns(4)
        q_col1.markdown(
            render_kpi_card(
                "Özkaynak Kârlılığı (ROE)",
                f"%{dup.get('roe_pct', 0.0):.1f}",
                f"Ana güç: {dup.get('driver', '—')}",
                palette.BULL_MAIN,
                palette.BULL_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        q_col2.markdown(
            render_kpi_card(
                "Net Kâr Marjı",
                f"%{dup.get('net_profit_margin_pct', 0.0):.1f}",
                "Operasyonel kârlılık",
                palette.ACCENT_PEACOCK,
                palette.ACCENT_PEACOCK_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        q_col3.markdown(
            render_kpi_card(
                "Aktif Devir / Kaldıraç",
                f"{dup.get('asset_turnover', 0.0):.2f}x / {dup.get('equity_multiplier', 1.0):.2f}x",
                "DuPont verimlilik dengesi",
                palette.ACCENT_OCHRE,
                palette.TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )
        q_col4.markdown(
            render_kpi_card(
                "Altman Z-Skoru",
                f"{alt.get('z_score', 0.0):.2f}",
                str(alt.get("zone", "—")),
                palette.BULL_DEEP,
                palette.TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        fair_val = dcf.get("estimated_fair_value_million_tl", 0.0)
        d_col1, d_col2, d_col3, d_col4 = st.columns(4)
        d_col1.markdown(
            render_kpi_card(
                "DCF Adil Değer",
                f"{fair_val:,.0f} M TL",
                "İndirgenmiş nakit akışı",
                palette.ACCENT_OCHRE,
                palette.ACCENT_OCHRE_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        d_col2.markdown(
            render_kpi_card(
                "Temettü Güvenliği",
                f"{div.get('dividend_safety_score', 0.0):.0f} / 100",
                str(div.get("category", "—")),
                palette.BULL_MAIN,
                palette.BULL_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        d_col3.markdown(
            render_kpi_card(
                "Temettü Verimi / Dağıtım",
                f"%{div.get('yield_pct', 0.0):.1f} / %{div.get('payout_pct', 0.0):.1f}",
                "Yıllık temettü profili",
                palette.ACCENT_PEACOCK,
                palette.TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )
        d_col4.markdown(
            render_kpi_card(
                "Serbest Nakit (FCF) Marjı",
                f"%{div.get('fcf_margin_pct', 0.0):.1f}",
                "Nakit yaratma kapasitesi",
                palette.WARN_MAIN,
                palette.TEXT_PRIMARY,
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            f"**Finansal Dayanıklılık:** {alt.get('interpretation', '')} · "
            f"**Temettü Değerlendirmesi:** {div.get('takeaway', '')}"
        )

        st.markdown("---")
        render_fundamental_summary_section(selected_ticker)

    with tab_peer:
        render_peer_comparison_section(selected_ticker)


def render_macro_shock_section(selected_ticker: str, show_header: bool = True) -> None:
    """Makroekonomik Şok (Kur, Faiz, Petrol) & Tornado Duyarlılık Simülatörü."""
    if show_header:
        render_lazy_ticker_header(selected_ticker)
    st.subheader("Makroekonomik Şok & Tornado Duyarlılık Simülatörü", anchor=False)
    st.caption(
        f"**{selected_ticker}** için USD/TRY kuru, TCMB politika faizi ve Brent petrol "
        "şoklarının tahmini net kâr üzerindeki duyarlılık simülasyonu."
    )
    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        usd_shock = st.slider(
            "USD/TRY Kur Şoku (%)",
            min_value=-20.0,
            max_value=40.0,
            value=10.0,
            step=2.5,
            key=f"macro_usd_{selected_ticker}",
        )
    with s_col2:
        rate_shock = st.slider(
            "TCMB Politika Faizi Şoku (Baz Puan)",
            min_value=-500.0,
            max_value=1000.0,
            value=250.0,
            step=50.0,
            key=f"macro_rate_{selected_ticker}",
        )
    with s_col3:
        oil_shock = st.slider(
            "Brent Petrol Şoku (%)",
            min_value=-30.0,
            max_value=50.0,
            value=15.0,
            step=5.0,
            key=f"macro_oil_{selected_ticker}",
        )

    stress = fundamental_rag.fetch_macro_stress_test(
        selected_ticker,
        usd_change_pct=float(usd_shock),
        rate_change_bps=float(rate_shock),
        oil_change_pct=float(oil_shock),
    )
    scenarios = stress.get("scenarios", {})
    fx_imp = scenarios.get("usd_try", {}).get("impact_pct", 0.0)
    rt_imp = scenarios.get("interest_rate", {}).get("impact_pct", 0.0)
    oil_imp = scenarios.get("brent_oil", {}).get("impact_pct", 0.0)
    tot_imp = stress.get("total_impact_pct", 0.0)

    st.markdown(
        f"**Bileşik Net Kâr Etkisi:** `{tot_imp:+.2f}%` &nbsp;|&nbsp; "
        f"**Dayanıklılık Sınıfı:** `{stress.get('resilience_badge', '—')}`  \n"
        f"{stress.get('verdict', '')}"
    )

    tornado_fig = go.Figure(
        go.Bar(
            y=["Brent Petrol", "Politika Faizi", "USD/TRY Kuru"],
            x=[oil_imp, rt_imp, fx_imp],
            orientation="h",
            marker_color=[
                palette.BULL_MAIN if v >= 0 else palette.BEAR_MAIN
                for v in (oil_imp, rt_imp, fx_imp)
            ],
            text=[f"{v:+.2f}%" for v in (oil_imp, rt_imp, fx_imp)],
            textposition="auto",
        )
    )
    tornado_fig.update_layout(
        **palette.PLOTLY_LAYOUT_DEFAULTS,
        xaxis_title="Tahmini Net Kâr Etkisi (%)",
        height=230,
        margin=dict(l=20, r=20, t=20, b=20),
        dragmode=False,
        xaxis=dict(fixedrange=True),
        yaxis=dict(fixedrange=True),
    )
    st.plotly_chart(tornado_fig, width="stretch", config=LOCKED_PLOTLY_CONFIG)


def render_peer_comparison_section(selected_ticker: str) -> None:
    """Seçili hisse ile rakip bir BIST 100 hissesinin DuPont ve Altman Z kıyaslamasını gösterir."""
    st.subheader("Eşler Arası (Peer) Rakip Kıyaslama Matrisi", anchor=False)
    peer_candidates = [
        t.replace(".IS", "") for t in config.TICKERS if t.replace(".IS", "") != selected_ticker
    ]
    default_peer = (
        "PGSUS"
        if selected_ticker == "THYAO" and "PGSUS" in peer_candidates
        else (
            "GARAN"
            if selected_ticker == "AKBNK" and "GARAN" in peer_candidates
            else peer_candidates[0]
        )
    )
    peer_ticker = st.selectbox(
        "Kıyaslanacak Rakip BIST Hissesini Seçin:",
        peer_candidates,
        index=peer_candidates.index(default_peer) if default_peer in peer_candidates else 0,
        key=f"peer_select_{selected_ticker}",
    )
    peer_res = fundamental_rag.fetch_peer_comparison(selected_ticker, peer_ticker)
    p_src = (
        "Canlı Finansal API" if peer_res.get("source") == "api_v2" else "Finansal Referans Motoru"
    )
    st.caption(f"Veri Kaynağı: **{p_src}**")
    comp_a = peer_res.get("company_a", {})
    comp_b = peer_res.get("company_b", {})
    st.markdown(
        f"**Kalite Lideri:** `{peer_res.get('quality_leader', '—')}` — "
        f"{peer_res.get('analyst_rationale', '')}"
    )
    peer_df = pd.DataFrame(
        [
            {
                "Hisse": comp_a.get("ticker", selected_ticker),
                "ROE (%)": comp_a.get("roe_pct", 0.0),
                "Net Kâr Marjı (%)": comp_a.get("net_margin_pct", 0.0),
                "Aktif Devir (x)": comp_a.get("asset_turnover", 0.0),
                "Finansal Kaldıraç (x)": comp_a.get("equity_multiplier", 1.0),
                "Altman Z-Skoru": comp_a.get("z_score", 0.0),
                "Risk Bölgesi": comp_a.get("zone", "—"),
            },
            {
                "Hisse": comp_b.get("ticker", peer_ticker),
                "ROE (%)": comp_b.get("roe_pct", 0.0),
                "Net Kâr Marjı (%)": comp_b.get("net_margin_pct", 0.0),
                "Aktif Devir (x)": comp_b.get("asset_turnover", 0.0),
                "Finansal Kaldıraç (x)": comp_b.get("equity_multiplier", 1.0),
                "Altman Z-Skoru": comp_b.get("z_score", 0.0),
                "Risk Bölgesi": comp_b.get("zone", "—"),
            },
        ]
    )
    st.dataframe(
        peer_df,
        width="stretch",
        hide_index=True,
        column_config={
            "ROE (%)": st.column_config.NumberColumn(format="%.2f"),
            "Net Kâr Marjı (%)": st.column_config.NumberColumn(format="%.2f"),
            "Aktif Devir (x)": st.column_config.NumberColumn(format="%.2f"),
            "Finansal Kaldıraç (x)": st.column_config.NumberColumn(format="%.2f"),
            "Altman Z-Skoru": st.column_config.NumberColumn(format="%.2f"),
        },
    )
