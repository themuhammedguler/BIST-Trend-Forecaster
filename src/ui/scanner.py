"""BIST 30 Piyasa Fırsat Radarı ve sektör tarayıcı arayüz modülü."""

from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src import (
    config,
    daily_updater,
    email_alerts,
    live_market,
    portfolio_optimizer,
    risk_sizing,
    scanner,
)
from src.ui import palette
from src.ui.components import SCAN_COLUMN_CONFIG, get_cached_market_scan

LOCKED_PLOTLY_CONFIG: dict[str, object] = {
    "scrollZoom": False,
    "displayModeBar": False,
    "doubleClick": False,
    "responsive": True,
    "displaylogo": False,
}


@st.cache_data(ttl=15, show_spinner=False)
def get_cached_live_market_quotes() -> dict[str, live_market.LiveQuote]:
    """BIST 30 hisselerinin canlı kotasyonlarını 15 saniyede bir tazeler."""
    return live_market.fetch_live_quotes()


def _render_kpi_card(
    label: str,
    value: str,
    subtext: str,
    accent: str,
    value_color: str = palette.TEXT_PRIMARY,
) -> str:
    """Sanzo Wada stilinde tek bir KPI özet kartı HTML'i döndürür."""
    return (
        f'<div style="background: {palette.BG_SURFACE}; '
        f"border: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-top: 3px solid {accent}; border-radius: 10px; "
        f"padding: 13px 15px; min-height: 98px; "
        f'box-shadow: 0 3px 10px rgba(0,0,0,0.20);">'
        f'<div style="font-size: 0.72rem; font-weight: 700; color: {palette.TEXT_MUTED}; '
        f'text-transform: uppercase; letter-spacing: 0.45px; margin-bottom: 5px;">{label}</div>'
        f'<div style="font-size: 1.28rem; font-weight: 800; color: {value_color}; '
        f'line-height: 1.15; margin-bottom: 4px;">{value}</div>'
        f'<div style="font-size: 0.76rem; color: {palette.TEXT_SECONDARY};">{subtext}</div>'
        f"</div>"
    )


def _render_section_banner(title: str, subtitle: str, accent: str) -> None:
    """Tablo veya alt modül üstünde ince sol şeritli editoryal başlık çubuğu."""
    st.markdown(
        f'<div style="border-left: 3px solid {accent}; padding: 2px 0 2px 11px; '
        f'margin: 6px 0 10px 0;">'
        f'<div style="font-size: 0.98rem; font-weight: 700; color: {palette.TEXT_PRIMARY};">'
        f"{title}</div>"
        f'<div style="font-size: 0.78rem; color: {palette.TEXT_MUTED};">{subtitle}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_live_pulse_bar(quotes: dict[str, live_market.LiveQuote]) -> None:
    """Canlı BIST 30 seans nabzını 2 sütunlu temiz Sanzo Wada kartları olarak çizer."""
    if not quotes:
        return

    sorted_quotes = sorted(quotes.values(), key=lambda q: q.change_pct, reverse=True)
    gainers = sorted_quotes[:4]
    losers = list(reversed(sorted_quotes[-4:]))

    def _chips(items: list[live_market.LiveQuote], is_gain: bool) -> str:
        tint = palette.BG_BULL_TINT if is_gain else palette.BG_BEAR_TINT
        border = palette.BULL_DEEP if is_gain else palette.BEAR_DEEP
        fg = palette.BULL_LIGHT if is_gain else palette.BEAR_LIGHT
        parts = []
        for q in items:
            parts.append(
                f'<div style="display: flex; justify-content: space-between; align-items: center; '
                f"background: {palette.BG_ELEVATED}; border: 1px solid {palette.BORDER_SUBTLE}; "
                f'border-radius: 7px; padding: 6px 10px;">'
                f'<span style="font-weight: 700; color: {palette.TEXT_PRIMARY}; '
                f'font-size: 0.84rem;">{q.ticker}</span>'
                f'<span style="display: flex; align-items: center; gap: 8px;">'
                f'<span style="font-size: 0.80rem; color: {palette.TEXT_SECONDARY};">'
                f"{q.last_price:.2f} TL</span>"
                f'<span style="background: {tint}; color: {fg}; border: 1px solid {border}; '
                f'border-radius: 5px; padding: 1px 7px; font-size: 0.76rem; font-weight: 700;">'
                f"{q.change_pct:+.2f}%</span>"
                f"</span></div>"
            )
        return "".join(parts)

    pulse_html = (
        f'<div style="background: {palette.BG_SURFACE}; border: 1px solid {palette.BORDER_SUBTLE}; '
        f"border-top: 3px solid {palette.ACCENT_OCHRE}; border-radius: 10px; "
        f'padding: 14px 16px; margin-bottom: 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.20);">'
        f'<div style="display: flex; justify-content: space-between; align-items: baseline; '
        f'margin-bottom: 10px; flex-wrap: wrap; gap: 6px;">'
        f'<span style="font-size: 0.82rem; font-weight: 700; color: {palette.ACCENT_OCHRE_LIGHT}; '
        f'letter-spacing: 0.5px; text-transform: uppercase;">BIST 30 Canlı Piyasa Nabzı</span>'
        f'<span style="font-size: 0.76rem; color: {palette.TEXT_MUTED};">'
        f"Anlık Son Fiyat & Günlük Değişim</span></div>"
        f'<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); '
        f'gap: 14px;">'
        f'<div><div style="font-size: 0.75rem; font-weight: 700; color: {palette.BULL_LIGHT}; '
        f'margin-bottom: 6px; letter-spacing: 0.3px;">GÜNÜN LİDERLERİ</div>'
        f'<div style="display: flex; flex-direction: column; gap: 6px;">'
        f"{_chips(gainers, True)}</div></div>"
        f'<div><div style="font-size: 0.75rem; font-weight: 700; color: {palette.BEAR_LIGHT}; '
        f'margin-bottom: 6px; letter-spacing: 0.3px;">EN ÇOK GERİLEYENLER</div>'
        f'<div style="display: flex; flex-direction: column; gap: 6px;">'
        f"{_chips(losers, False)}</div></div>"
        f"</div></div>"
    )
    st.markdown(pulse_html, unsafe_allow_html=True)


def _render_pre_scan_overview() -> None:
    """Tarama başlatılmadan önce modülün sunduğu 4 temel çıktıyı özetleyen boş durum kartları."""
    cards = [
        (
            "Yükseliş & Risk Sıralaması",
            "30 hissenin tamamı 3-model ensemble ile puanlanır; Top 5 fırsat ve risk ayrıştırılır.",
            palette.BULL_MAIN,
        ),
        (
            "Sektörel Isı Haritası",
            "Bankacılık, sanayi, havacılık ve enerji sektörlerinin toplu yön eğilimi tek ekranda.",
            palette.ACCENT_PEACOCK,
        ),
        (
            "Portföy Sermaye Dağılımı",
            "Markowitz Maksimum Sharpe ve Kelly Kriteri ile otomatik hisse ağırlıklandırması.",
            palette.ACCENT_OCHRE,
        ),
        (
            "Kişisel İzleme Sepeti",
            "URL bağlantısına kalıcı işlenen kişisel BIST 30 takip listesi ve günlük bülten.",
            palette.WARN_MAIN,
        ),
    ]
    tiles = []
    for title, desc, accent in cards:
        tiles.append(
            f'<div style="background: {palette.BG_SURFACE}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; border-left: 3px solid {accent}; "
            f'border-radius: 9px; padding: 12px 14px;">'
            f'<div style="font-size: 0.86rem; font-weight: 700; color: {palette.TEXT_PRIMARY}; '
            f'margin-bottom: 4px;">{title}</div>'
            f'<div style="font-size: 0.78rem; color: {palette.TEXT_MUTED}; line-height: 1.45;">'
            f"{desc}</div></div>"
        )
    st.markdown(
        f'<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); '
        f'gap: 12px; margin-top: 10px;">{"".join(tiles)}</div>',
        unsafe_allow_html=True,
    )


def render_market_scanner_tab():
    """BIST 30 piyasa tarama bölümünü ve liderlik tablolarını render eder."""
    st.subheader("BIST 30 Piyasa Fırsat Radarı", anchor=False)
    st.caption(
        "BIST 30 endeksindeki tüm hisseleri yapay zeka topluluk modeliyle tarayarak "
        "yükseliş potansiyeli, sektörel güç ve portföy dağılımını tek ekranda özetler."
    )

    # Canlı BIST 30 Seans Nabzı
    quotes = get_cached_live_market_quotes()
    _render_live_pulse_bar(quotes)

    # Birincil Aksiyon Çubuğu
    scan_done = st.session_state.get("market_scan_done", False)
    c_btn1, c_btn2, _ = st.columns([3, 2, 5])
    with c_btn1:
        if st.button(
            "BIST 30 Taramasını Başlat",
            key="btn_start_scan",
            type="primary",
            width="stretch",
        ):
            st.session_state["market_scan_done"] = True
            scan_done = True
    with c_btn2:
        if scan_done:
            if st.button(
                "Taramayı Yenile",
                key="btn_refresh_scan",
                type="secondary",
                width="stretch",
            ):
                get_cached_market_scan.clear()
                st.rerun()

    if not scan_done:
        _render_pre_scan_overview()
        return

    with st.spinner("BIST 30 hisseleri taranıyor ve analiz ediliyor..."):
        scan_df, failed_tickers = get_cached_market_scan(tuple(config.TICKERS))

    if failed_tickers:
        st.warning(
            f"{len(failed_tickers)} hisse için veri alınamadı ve taramaya dahil edilmedi: "
            + ", ".join(t.replace(".IS", "") for t in failed_tickers)
        )

    if scan_df is None or scan_df.empty:
        st.warning("Piyasa verileri taranırken veri alınamadı.")
        return

    # Filtre Çubuğu (Sektör + Sinyal Yönü)
    sectors = sorted(scan_df["Sektör"].dropna().unique())
    f_col1, f_col2 = st.columns([6, 4])
    with f_col1:
        selected_sectors = st.multiselect(
            "Sektöre Göre Filtrele",
            options=sectors,
            default=[],
            placeholder="Tüm sektörler (filtrelemek için seçin)",
            help="Belirli bir veya birden fazla sektördeki hisseleri listelemek için seçin.",
        )
    with f_col2:
        signal_filter = st.selectbox(
            "Sinyal Yönü Filtresi",
            options=["Tümü", "Yükseliş", "Nötr", "Düşüş"],
            index=0,
            key="scanner_signal_filter",
            help="Yalnızca seçili model sinyal yönüne sahip hisseleri gösterir.",
        )

    filtered_scan_df = (
        scan_df[scan_df["Sektör"].isin(selected_sectors)] if selected_sectors else scan_df
    )
    if signal_filter != "Tümü" and "Tahmin" in filtered_scan_df.columns:
        filtered_scan_df = filtered_scan_df[
            filtered_scan_df["Tahmin"].astype(str).str.contains(signal_filter, case=False, na=False)
        ]

    if filtered_scan_df.empty:
        st.info("Seçili sektör ve sinyal filtresine uyan hisse bulunamadı.")
        return

    # Yönetici KPI Özet Şeridi (4 Eşit Sanzo Wada Kartı)
    total_cnt = len(filtered_scan_df)
    probs = filtered_scan_df["Yükseliş Olasılığı (%)"]
    bull_cnt = int((probs >= 52.0).sum())
    bear_cnt = int((probs <= 48.0).sum())
    avg_prob = float(probs.mean())
    top_row = filtered_scan_df.sort_values("Yükseliş Olasılığı (%)", ascending=False).iloc[0]
    sec_avg = (
        filtered_scan_df.groupby("Sektör")["Yükseliş Olasılığı (%)"]
        .mean()
        .sort_values(ascending=False)
    )
    lead_sec = str(sec_avg.index[0]) if not sec_avg.empty else "—"
    lead_sec_val = float(sec_avg.iloc[0]) if not sec_avg.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        _render_kpi_card(
            label="Piyasa Genişliği",
            value=f"{bull_cnt} Alım / {bear_cnt} Risk",
            subtext=f"Toplam {total_cnt} hisse taranıyor",
            accent=palette.BULL_MAIN if bull_cnt >= bear_cnt else palette.BEAR_MAIN,
            value_color=palette.BULL_LIGHT if bull_cnt >= bear_cnt else palette.BEAR_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        _render_kpi_card(
            label="Ortalama Model Güveni",
            value=f"%{avg_prob:.1f}",
            subtext="Filtrelenen hisseler ortalaması",
            accent=palette.ACCENT_PEACOCK,
            value_color=palette.ACCENT_PEACOCK_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        _render_kpi_card(
            label="En Güçlü Sinyal",
            value=f"{top_row['Hisse']} (%{top_row['Yükseliş Olasılığı (%)']:.1f})",
            subtext=f"{top_row['Sektör']} · {top_row['Son Fiyat (TL)']:.2f} TL",
            accent=palette.ACCENT_OCHRE,
            value_color=palette.ACCENT_OCHRE_LIGHT,
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        _render_kpi_card(
            label="Lider Sektör",
            value=lead_sec,
            subtext=f"Sektör ortalaması: %{lead_sec_val:.1f}",
            accent=palette.BULL_DEEP,
            value_color=palette.TEXT_PRIMARY,
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Top 5 Yükseliş ve Top 5 Düşüş Riski Tabloları
    top_bull, top_bear = scanner.top_and_bottom(filtered_scan_df, n=5)
    top_cols = [
        "Hisse",
        "Sektör",
        "Son Fiyat (TL)",
        "Günlük Değişim (%)",
        "Yükseliş Olasılığı (%)",
    ]

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _render_section_banner(
            "En Yüksek Yükseliş Potansiyeli (Top 5)",
            "Model güven skoru en yüksek 5 hisse",
            palette.BULL_MAIN,
        )
        st.dataframe(
            top_bull[top_cols],
            hide_index=True,
            width="stretch",
            column_config=SCAN_COLUMN_CONFIG,
        )
    with c2:
        _render_section_banner(
            "Düşüş Riski En Yüksek (Top 5)",
            "Yükseliş olasılığı en düşük 5 hisse",
            palette.BEAR_MAIN,
        )
        st.dataframe(
            top_bear[top_cols],
            hide_index=True,
            width="stretch",
            column_config=SCAN_COLUMN_CONFIG,
        )

    # Alt Modüller: Temiz Yatay Sekmeler (Emojisiz)
    st.markdown("---")
    tab_treemap, tab_alloc, tab_watchlist, tab_ops = st.tabs(
        [
            "Sektörel Isı Haritası",
            "Portföy Dağılımı",
            "İzleme Sepetim",
            "Model & E-Posta Bülteni",
        ]
    )

    with tab_treemap:
        st.markdown("#### BIST 30 Sektörel Görünüm & Isı Haritası (Treemap)")
        st.caption(
            "Sektörlerin ve hisselerin yapay zeka modeline göre toplu görünümü "
            "(Yeşil: Yükseliş Beklentisi · Kırmızı: Zayıf veya Düşüş Beklentisi)."
        )
        if not sec_avg.empty:
            st.info(
                f"**Günün En Güçlü Sektörü: {lead_sec}** "
                f"(Ortalama Model Güveni: **%{lead_sec_val:.1f}** · "
                f"Taranan Sektör Sayısı: **{len(sec_avg)}**)"
            )

        c_t1, _ = st.columns([6, 4])
        with c_t1:
            color_mode = st.radio(
                "Isı Haritası Renklendirme Ölçütü:",
                options=[
                    "Yapay Zeka Yükseliş Olasılığı (%)",
                    "Günlük Fiyat Değişimi (%)",
                ],
                horizontal=True,
                key="treemap_color_mode",
            )
        color_key = "daily_change" if "Günlük" in color_mode else "ai_prob"
        fig_treemap = portfolio_optimizer.build_sector_treemap_figure(
            filtered_scan_df, color_by=color_key
        )
        st.plotly_chart(fig_treemap, width="stretch", config=LOCKED_PLOTLY_CONFIG)

    with tab_alloc:
        st.markdown("#### Önerilen Portföy Sermaye Dağılımı (Markowitz MPT & Kelly)")
        st.caption(
            "Yükseliş potansiyeli en yüksek hisseler arasında modern portföy teorisi "
            "ve dinamik sermaye bütçelemesine göre optimize edilmiş dağılım."
        )
        tab_markowitz, tab_kelly = st.tabs(["Markowitz (Maksimum Sharpe)", "Kelly Kriteri"])

        with tab_markowitz:
            c_m1, c_m2 = st.columns(2)
            with c_m1:
                target_capital = st.number_input(
                    "Yatırım Sermayesi (TL)",
                    min_value=1_000.0,
                    max_value=10_000_000.0,
                    value=100_000.0,
                    step=10_000.0,
                    key="mpt_capital",
                )
            with c_m2:
                max_w = st.slider(
                    "Hisse Başına Azami Ağırlık (%)",
                    min_value=20,
                    max_value=50,
                    value=35,
                    step=5,
                    key="mpt_max_w",
                )

            mpt_res = portfolio_optimizer.compute_markowitz_allocation(
                filtered_scan_df,
                max_tickers=5,
                total_capital=float(target_capital),
                max_weight=float(max_w) / 100.0,
            )

            if not mpt_res.allocation_table.empty:
                exp_pct = mpt_res.expected_annual_return * 100.0
                vol_pct = mpt_res.annual_volatility * 100.0
                m1, m2, m3 = st.columns(3)
                m1.markdown(
                    _render_kpi_card(
                        "Beklenen Yıllık Getiri",
                        f"%{exp_pct:.1f}",
                        "Optimize edilmiş portföy tahmini",
                        palette.BULL_MAIN,
                        palette.BULL_LIGHT,
                    ),
                    unsafe_allow_html=True,
                )
                m2.markdown(
                    _render_kpi_card(
                        "Yıllık Volatilite",
                        f"%{vol_pct:.1f}",
                        "Yıllıklandırılmış risk bandı",
                        palette.WARN_MAIN,
                        palette.WARN_LIGHT,
                    ),
                    unsafe_allow_html=True,
                )
                m3.markdown(
                    _render_kpi_card(
                        "Sharpe Oranı",
                        f"{mpt_res.sharpe_ratio:.2f}",
                        "Risk başına düzeltilmiş getiri",
                        palette.ACCENT_PEACOCK,
                        palette.ACCENT_PEACOCK_LIGHT,
                    ),
                    unsafe_allow_html=True,
                )
                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                c_chart, c_table = st.columns([4, 6])
                with c_chart:
                    fig_donut = portfolio_optimizer.build_portfolio_allocation_figure(
                        mpt_res.allocation_table
                    )
                    st.plotly_chart(fig_donut, width="stretch", config=LOCKED_PLOTLY_CONFIG)
                with c_table:
                    st.markdown(
                        portfolio_optimizer.format_markowitz_as_markdown(mpt_res.allocation_table)
                    )
            else:
                st.caption("Yeterli yükseliş sinyali veren hisse bulunamadı.")

        with tab_kelly:
            alloc_df = risk_sizing.calculate_portfolio_allocation(filtered_scan_df, max_tickers=5)
            if not alloc_df.empty:
                md_table = risk_sizing.format_allocation_as_markdown(alloc_df)
                st.markdown(md_table)
            else:
                st.caption("Eşik üzeri yükseliş sinyali veren hisse bulunamadı.")

    with tab_watchlist:
        render_custom_watchlist_section(filtered_scan_df)

    with tab_ops:
        render_model_diagnostics_section()
        st.markdown("---")
        render_email_alert_section(filtered_scan_df)

    # Tüm BIST 30 Liderlik Tablosu
    st.markdown("---")
    c_head1, c_head2 = st.columns([7, 3], vertical_alignment="center")
    with c_head1:
        _render_section_banner(
            "Tüm BIST 30 Liderlik Tablosu",
            f"Gösterilen hisse: {total_cnt} · Sütun başlıklarına tıklayarak sıralayabilirsiniz",
            palette.ACCENT_OCHRE,
        )
    with c_head2:
        csv_bytes = filtered_scan_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="CSV / Excel Olarak İndir",
            data=csv_bytes,
            file_name=f"BIST30_Firsat_Radari_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="btn_download_scan_csv",
            width="stretch",
            help="Tüm piyasa tarama tablosunu Excel uyumlu CSV formatında indirir.",
        )

    st.dataframe(
        filtered_scan_df[
            [
                "Hisse",
                "Sektör",
                "Son Fiyat (TL)",
                "Günlük Değişim (%)",
                "Yükseliş Olasılığı (%)",
                "Tahmin",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config=SCAN_COLUMN_CONFIG,
    )


def render_custom_watchlist_section(scan_df: pd.DataFrame) -> None:
    """Kullanıcının seçtiği hisselerden oluşan ve URL ile kalıcılaştırılan kişisel izleme sepeti."""
    st.markdown("#### Kişisel İzleme Listesi & Portföy Sepetim")
    st.caption(
        "Seçiminiz tarayıcı adresine (URL parametresi) işlenir; sayfa yenilense (F5) "
        "veya yer imlerine eklense dahi kaybolmaz."
    )

    all_tickers = sorted(scan_df["Hisse"].unique()) if "Hisse" in scan_df.columns else []

    raw_param = st.query_params.get("watchlist", "")
    url_defaults = [
        t.strip().upper() for t in raw_param.split(",") if t.strip().upper() in all_tickers
    ]

    selected_watchlist = st.multiselect(
        "Sepete Hisse Ekle / Çıkar:",
        options=all_tickers,
        default=url_defaults,
        key="ms_custom_watchlist",
        placeholder="İzleme sepetinize BIST 30 hissesi seçin",
        help="İzleme sepetinize dahil etmek istediğiniz BIST 30 hisselerini seçin.",
    )

    if selected_watchlist:
        st.query_params["watchlist"] = ",".join(selected_watchlist)
    elif "watchlist" in st.query_params:
        del st.query_params["watchlist"]

    if selected_watchlist:
        wl_df = scan_df[scan_df["Hisse"].isin(selected_watchlist)].copy()
        avg_prob = float(wl_df["Yükseliş Olasılığı (%)"].mean())
        avg_chg = float(wl_df["Günlük Değişim (%)"].mean())
        badge = "Güçlü Alım" if avg_prob >= 55.0 else ("Nötr" if avg_prob >= 48.0 else "Temkinli")
        badge_color = (
            palette.BULL_LIGHT
            if avg_prob >= 55.0
            else (palette.WARN_LIGHT if avg_prob >= 48.0 else palette.BEAR_LIGHT)
        )

        w1, w2, w3 = st.columns(3)
        w1.markdown(
            _render_kpi_card(
                "Ortalama Model Güveni",
                f"%{avg_prob:.1f}",
                f"{len(wl_df)} hisselik kişisel sepet",
                palette.BULL_MAIN,
                palette.BULL_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        w2.markdown(
            _render_kpi_card(
                "Günün Ortalama Getirisi",
                f"%{avg_chg:+.2f}",
                "Eşit ağırlıklı günlük performans",
                palette.ACCENT_PEACOCK,
                palette.BULL_LIGHT if avg_chg >= 0 else palette.BEAR_LIGHT,
            ),
            unsafe_allow_html=True,
        )
        w3.markdown(
            _render_kpi_card(
                "Sepet Görünümü",
                badge,
                "Model konsensüs değerlendirmesi",
                palette.ACCENT_OCHRE,
                badge_color,
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        st.table(
            wl_df[
                [
                    "Hisse",
                    "Sektör",
                    "Son Fiyat (TL)",
                    "Günlük Değişim (%)",
                    "Yükseliş Olasılığı (%)",
                    "Tahmin",
                ]
            ]
        )
    else:
        st.caption("Henüz hisse seçilmedi. Yukarıdan hisse seçerek sepetinizi oluşturabilirsiniz.")


def render_model_diagnostics_section() -> None:
    """Yapay Zeka model mimarisi, doğruluk metrikleri ve denetim defteri özetini render eder."""
    st.markdown("#### Yapay Zeka Model Mimarisi & Performans İncelemesi")
    st.caption(
        "Çoklu makine öğrenimi modellerinin ağırlıklı birleşimi olan v4.0-ensemble "
        "(XGBoost, LightGBM, CatBoost) test metrikleri ve günlük denetim defteri özeti."
    )

    c_meta1, c_meta2 = st.columns([6, 4], gap="medium")
    with c_meta1:
        st.markdown("##### Model Topluluğu Başarı Kıyaslaması (Test Seti)")
        meta_path = "models/ensemble_meta.json"
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta_data = json.load(f)
                df_meta = pd.DataFrame(meta_data)
                st.table(df_meta)
            except Exception:
                st.caption("Model metaveri dosyası okunamadı.")
        else:
            st.caption("ensemble_meta.json bulunamadı.")

    with c_meta2:
        st.markdown("##### Otonom Tahmin Defteri (Audit Ledger)")
        audit_path = "data/prediction_audit.json"
        if os.path.exists(audit_path):
            try:
                with open(audit_path, "r", encoding="utf-8") as f:
                    audit_data = json.load(f)
                total_records = len(audit_data)
                bull_count = sum(
                    1
                    for r in audit_data
                    if r.get("signal") == 1 or "YÜKSELİŞ" in r.get("direction", "")
                )
                bear_count = total_records - bull_count
                last_record = audit_data[-1] if audit_data else {}
                last_date = last_record.get("date", "—")

                ledger_html = (
                    f'<div style="background: {palette.BG_SURFACE}; '
                    f"border: 1px solid {palette.BORDER_SUBTLE}; "
                    f"border-top: 3px solid {palette.ACCENT_PEACOCK}; "
                    f'border-radius: 10px; padding: 14px 16px;">'
                    f'<div style="display: flex; justify-content: space-between; '
                    f'padding: 6px 0; border-bottom: 1px solid {palette.BORDER_SUBTLE};">'
                    f'<span style="color: {palette.TEXT_MUTED}; font-size: 0.82rem;">'
                    f"Toplam Denetlenen Tahmin</span>"
                    f'<span style="color: {palette.TEXT_PRIMARY}; font-weight: 700;">'
                    f"{total_records} Adet</span></div>"
                    f'<div style="display: flex; justify-content: space-between; '
                    f'padding: 6px 0; border-bottom: 1px solid {palette.BORDER_SUBTLE};">'
                    f'<span style="color: {palette.TEXT_MUTED}; font-size: 0.82rem;">'
                    f"Son Güncelleme</span>"
                    f'<span style="color: {palette.ACCENT_OCHRE_LIGHT}; font-weight: 700;">'
                    f"{last_date}</span></div>"
                    f'<div style="display: flex; justify-content: space-between; padding: 6px 0;">'
                    f'<span style="color: {palette.TEXT_MUTED}; font-size: 0.82rem;">'
                    f"Sinyal Dağılımı</span>"
                    f'<span style="color: {palette.TEXT_PRIMARY}; font-weight: 700;">'
                    f"{bull_count} Alım · {bear_count} Satış/Nötr</span></div>"
                    f"</div>"
                )
                st.markdown(ledger_html, unsafe_allow_html=True)
            except Exception:
                st.caption("Denetim defteri okunamadı.")
        else:
            st.caption("prediction_audit.json bulunamadı.")

    st.info(
        "**Otonom Model Yeniden Eğitimi (Retrain):** Sistem, GitHub Actions "
        "(`retrain.yml`) iş akışı üzerinden her hafta sonu yeni gelen seans verilerini "
        "otomatik olarak veri tabanına işler ve Champion/Challenger kapısıyla "
        "model ağırlıklarını günceller."
    )


def render_email_alert_section(filtered_scan_df: pd.DataFrame) -> None:
    """Otonom seans kapanış e-posta bülteni test ve önizleme bileşeni."""
    st.markdown("#### Otonom Seans Kapanış E-Posta Alarm Robotu")
    st.caption(
        "Her iş günü BIST seansı kapandıktan sonra (18:30 TRT / 15:30 UTC) çoklu vade taraması, "
        "%95 fiyat koridoru ve Kelly sermaye payı özetini e-posta bülteni olarak iletir."
    )

    c_prev, c_send = st.columns([1, 1], gap="medium")

    with c_prev:
        st.markdown("##### Canlı Bülten Önizleme")
        st.caption("Bugünün piyasa tarama verileriyle hazırlanan e-posta bülteninin tam görünümü:")
        if st.button("Bugünün Bültenini Önizle", key="btn_preview_newsletter", width="stretch"):
            st.session_state["show_newsletter_preview"] = True

    with c_send:
        st.markdown("##### Test E-Postası Gönder")
        recipient_input = st.text_input(
            "Alıcı E-Posta Adresi",
            value=os.getenv("ALERT_RECIPIENT_EMAIL", ""),
            placeholder="ornek@alanadi.com",
            key="input_alert_email",
            help="Bültenin ulaştırılacağı e-posta adresini girin.",
        )
        if st.button("Test Gönderimi Yap", key="btn_send_test_email", width="stretch"):
            if not recipient_input:
                st.warning("Lütfen geçerli bir alıcı e-posta adresi giriniz.")
            else:
                html_content, picks = daily_updater.build_daily_newsletter(filtered_scan_df)
                if not picks:
                    st.warning("Bültene eklenebilecek yükseliş sinyalli hisse bulunamadı.")
                else:
                    with st.spinner("E-posta gönderiliyor..."):
                        success = email_alerts.send_email_alert(
                            subject="[TEST] BIST 30 Seans Kapanış ve Çoklu Vade Bülteni",
                            html_content=html_content,
                            recipient_email=recipient_input,
                        )
                    if success:
                        st.success(f"Test e-postası başarıyla iletildi: {recipient_input}")
                    else:
                        st.error("E-posta gönderilemedi! Sunucu veya SMTP yapılandırması eksik.")
                        st.markdown(
                            """
                            **2 Dakikada Kolay SMTP Kurulum Rehberi (Resend / Gmail):**
                            GitHub deponuzda **Settings -> Secrets and variables -> Actions**
                            altına `SMTP_SERVER`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` ve
                            `ALERT_RECIPIENT_EMAIL` değerlerini eklemeniz yeterlidir.
                            """
                        )

    if st.session_state.get("show_newsletter_preview", False):
        html_preview, _ = daily_updater.build_daily_newsletter(filtered_scan_df)
        st.markdown("---")
        st.markdown("##### Bülten Önizleme Penceresi (HTML Responsive):")
        components.html(html_preview, height=620, scrolling=True)
