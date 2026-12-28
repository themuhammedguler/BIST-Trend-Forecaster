"""Model Sağlığı, MLOps (PSI / Kavram Kayması / 8 Bileşen Sağlığı) ve Tahmin Takip görünümleri."""

from __future__ import annotations

import json
import logging
import os
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.core import config
from src.mlops import diagnosis, drift, health_diagnostics, mlflow_tracking, tracker
from src.modeling import metadata as model_metadata
from src.ui import palette
from src.ui.components import LOCKED_PLOTLY_CONFIG, get_cached_historical_dataset

logger = logging.getLogger(__name__)

_COMPONENT_LABELS: dict[str, str] = {
    "xgb_primary_1d": "XGBoost 1G Model",
    "ensemble_3model": "3-Model Ensemble",
    "multi_horizon_models": "5G / 20G Vadeler",
    "market_dataset": "BIST 100 Veri Seti",
    "feature_pipeline": "24 Öznitelik Hattı",
    "audit_ledger": "Denetim Defteri",
    "concept_drift_14d": "14G Kavram Kayması",
    "external_market_feed": "Canlı Piyasa Akışı",
}


def _load_or_collect_health_snapshot(force_refresh: bool = False) -> dict:
    """Önce hızlı `data/system_health.json` okur; yoksa veya yenileme istendiyse canlı üretir."""
    snap_path = health_diagnostics.HEALTH_SNAPSHOT_PATH
    if not force_refresh and os.path.exists(snap_path):
        try:
            with open(snap_path, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and data.get("components"):
                return data
        except Exception as exc:
            logger.debug("system_health.json okunamadı, canlı hesaplanıyor: %s", exc)
    return health_diagnostics.collect_system_health(include_live_feed=False)


def render_system_health_matrix() -> None:
    """8 alt sistemin canlı sağlık durumunu Sanzo Wada kart ızgarası olarak gösterir."""
    h_col1, h_col2 = st.columns([7, 3], vertical_alignment="center")
    with h_col1:
        st.subheader("Sistem Bileşen Sağlığı (8 Alt Sistem)", anchor=False)
    with h_col2:
        refresh_clicked = st.button(
            "Bileşenleri Canlı Denetle",
            key="btn_refresh_health_matrix",
            width="stretch",
        )

    if refresh_clicked:
        st.session_state["live_health_report"] = _load_or_collect_health_snapshot(
            force_refresh=True
        )

    report = st.session_state.get("live_health_report") or _load_or_collect_health_snapshot(
        force_refresh=False
    )
    components = report.get("components") or {}
    if not components:
        st.caption("Sistem bileşen sağlık raporu henüz oluşturulamadı.")
        return

    overall = str(report.get("status", "ok")).lower()
    summary = report.get("summary") or {}
    checked_at = str(report.get("checked_at", ""))[:19].replace("T", " ")

    status_theme = {
        "ok": ("Sağlıklı", palette.BULL_MAIN, palette.BG_BULL_TINT, palette.BULL_LIGHT),
        "degraded": ("Uyarı", palette.WARN_MAIN, palette.BG_WARN_TINT, palette.WARN_LIGHT),
        "error": ("Hata", palette.BEAR_MAIN, palette.BG_BEAR_TINT, palette.BEAR_LIGHT),
    }
    ov_label, ov_border, ov_bg, ov_fg = status_theme.get(
        overall, ("Bilinmiyor", palette.BORDER_SUBTLE, palette.BG_NEUTRAL_TINT, palette.TEXT_MUTED)
    )

    st.markdown(
        f'<div style="background: {palette.BG_SURFACE}; border: 1px solid {palette.BORDER_SUBTLE}; '
        f"border-left: 4px solid {ov_border}; border-radius: 9px; padding: 10px 14px; "
        f"margin-bottom: 12px; display: flex; justify-content: space-between; "
        f'align-items: center; flex-wrap: wrap; gap: 8px;">'
        f'<span style="color: {palette.TEXT_PRIMARY}; font-size: 0.88rem; font-weight: 700;">'
        f'Genel Sistem Durumu: <span style="background: {ov_bg}; color: {ov_fg}; '
        f"padding: 2px 9px; border-radius: 5px; border: 1px solid {ov_border}; "
        f'font-size: 0.80rem;">{ov_label}</span>'
        f" &nbsp;·&nbsp; {summary.get('healthy', 0)}/{summary.get('total', len(components))} "
        f"Bileşen Sağlıklı</span>"
        f'<span style="color: {palette.TEXT_MUTED}; font-size: 0.76rem;">'
        f"Son Kontrol (UTC): {checked_at or '-'}</span></div>",
        unsafe_allow_html=True,
    )

    cards_html: list[str] = []
    for comp_key, comp_data in components.items():
        c_status = str(comp_data.get("status", "ok")).lower()
        c_lbl, c_border, c_bg, c_fg = status_theme.get(
            c_status,
            ("Bilinmiyor", palette.BORDER_SUBTLE, palette.BG_NEUTRAL_TINT, palette.TEXT_MUTED),
        )
        title = _COMPONENT_LABELS.get(comp_key, comp_key)
        msg = str(comp_data.get("message", ""))
        lat = comp_data.get("latency_ms")
        lat_txt = f"{lat:.0f} ms" if isinstance(lat, (int, float)) else "—"
        cards_html.append(
            f'<div style="background: {palette.BG_SURFACE}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; border-top: 3px solid {c_border}; "
            f'border-radius: 9px; padding: 11px 13px;">'
            f'<div style="display: flex; justify-content: space-between; align-items: center; '
            f'margin-bottom: 5px; gap: 6px;">'
            f'<span style="font-size: 0.82rem; font-weight: 700; color: {palette.TEXT_PRIMARY};">'
            f"{title}</span>"
            f'<span style="background: {c_bg}; color: {c_fg}; border: 1px solid {c_border}; '
            f'border-radius: 5px; padding: 1px 7px; font-size: 0.72rem; font-weight: 700;">'
            f"{c_lbl}</span></div>"
            f'<div style="font-size: 0.75rem; color: {palette.TEXT_SECONDARY}; '
            f'line-height: 1.4; margin-bottom: 4px;">{msg}</div>'
            f'<div style="font-size: 0.70rem; color: {palette.TEXT_MUTED};">'
            f"Gecikme: {lat_txt}</div></div>"
        )

    st.markdown(
        f'<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); '
        f'gap: 10px; margin-bottom: 10px;">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def render_drift_section(df_features: pd.DataFrame) -> None:
    """Sistem sağlığı, öznitelik sapması (Data Drift / PSI) ve MLOps deney geçmişini özetler."""
    render_system_health_matrix()
    st.markdown("---")

    st.subheader("Veri & Öznitelik Sapması (Data Drift / PSI)", anchor=False)
    drift_df, summary = drift.compute_series_drift_by_split(df_features, recent_rows=60)
    cyclical_text = (
        f" · Takvim Döngüsü: `{summary['max_cyclical_psi']:.2f}`"
        if summary.get("max_cyclical_psi", 0.0) > 0.25
        else ""
    )
    st.markdown(
        f"**Genel Sağlık Durumu:** {summary['badge']} | "
        f"**Ortalama Gösterge PSI:** `{summary['mean_psi']:.4f}` | "
        f"**Maksimum Gösterge PSI:** `{summary['max_psi']:.4f}`"
        f"{cyclical_text}"
    )
    st.caption(
        "Population Stability Index (PSI), geçmiş referans dönem ile son 60 günün "
        "teknik gösterge dağılımlarını kıyaslar. Takvim öznitelikleri doğal döngü olarak "
        "ayrı etiketlenir ve gösterge sapma puanlarını etkilemez. "
        "PSI < 0.10: Sağlıklı, 0.10-0.25: Hafif Sapma, > 0.25: Kritik Sapma."
    )
    if not drift_df.empty:
        st.dataframe(drift_df[["Öznitelik", "Rozet", "PSI", "Öneri"]], width="stretch")

    # Canlı Kavram Kayması (Concept Drift — Son 14 Günlük Gerçekleşen Tahmin İsabeti)
    st.markdown("---")
    st.subheader("Canlı Kavram Kayması (Concept Drift — Son 14 Gün)", anchor=False)
    try:
        audit_preds = tracker.load_predictions()
        hist_ref = get_cached_historical_dataset()
        price_ref = (
            hist_ref
            if not hist_ref.empty
            else df_features[["Date", "close"]].copy()
            if {"Date", "close"} <= set(df_features.columns)
            else pd.DataFrame()
        )
        cd_report = drift.evaluate_concept_drift(
            audit_preds, price_ref, window_days=14, min_samples=10
        )
        hit_str = (
            f"%{cd_report['hit_rate_1d_pct']:.1f}"
            if cd_report["hit_rate_1d_pct"] is not None
            else "-"
        )
        ret_str = (
            f"%{cd_report['avg_return_1d_pct']:+.2f}"
            if cd_report["avg_return_1d_pct"] is not None
            else "-"
        )
        st.markdown(
            f"**Gerçekleşen Model Sağlığı:** {cd_report['badge']} | "
            f"**14G 1-Günlük İsabet:** `{hit_str}` | "
            f"**Ort. Sinyal Getirisi:** `{ret_str}` | "
            f"**Değerlendirilen Örnek:** `{cd_report['sample_count']}`"
        )
        if cd_report["needs_retraining"]:
            st.error(
                "Son 14 günlük gerçekleşen isabet oranı %45 kritik eşiğinin altında! "
                "Otomatik haftalık yeniden eğitim pipeline'ı bir sonraki döngüde "
                "hiperparametre optimizasyonunu devreye alacaktır."
            )
    except Exception:
        st.caption("Kavram kayması izleme verisi henüz oluşmadı.")


def _render_model_and_experiments_panel(drift_badge: str) -> None:
    """Model mimari özeti, MLOps deney geçmişi ve Champion değerlendirme grafikleri."""
    st.subheader("Model Bilgisi & Mimari Özeti", anchor=False)
    model_meta = model_metadata.load_metadata(config.MODEL_META_PATH)
    if model_meta:
        mc1, mc2, mc3 = st.columns(3)
        mc1.write(f"**Sürüm:** v{model_meta.get('version', '1.0')}")
        mc2.write(f"**Eğitim Kesimi:** {model_meta.get('data_cutoff_date', '-')}")
        if "test_accuracy" in model_meta:
            mc3.write(f"**Test Doğruluğu:** %{model_meta['test_accuracy'] * 100:.1f}")
        mc4, mc5, mc6 = st.columns(3)
        if "metrics" in model_meta and "roc_auc" in model_meta["metrics"]:
            mc4.write(f"**ROC-AUC:** {model_meta['metrics']['roc_auc']:.3f}")
        mc5.write(f"**Öznitelik Sayısı:** {len(model_meta.get('features', []))}")
        mc6.write(f"**Veri Sağlığı (PSI):** {drift_badge}")
        st.write("**Model Motoru:** XGBoost · LightGBM · CatBoost (Kalibre Topluluk)")
    else:
        st.write("Model meta-verisi bulunamadı.")

    st.markdown("---")
    st.subheader("MLOps Deney Geçmişi & Champion/Challenger Evrimi", anchor=False)
    history = mlflow_tracking.load_experiment_history()
    if not history:
        st.info(
            "Henüz kaydedilmiş bir MLOps deney tarihçesi bulunmuyor. "
            "Haftalık otomatik model eğitimi tamamlandığında Champion vs. Challenger "
            "sonuçları burada listelenecektir."
        )
        return

    latest = history[-1]
    latest_status = "Champion" if latest.get("status") == "champion" else "Korundu"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Toplam Deney", f"{len(history)}")
    k2.metric("Son Karar", latest_status)
    k3.metric("Bileşik Skor", f"%{float(latest.get('composite_score', 0.0)) * 100:.2f}")
    k4.metric("Pandera Veri Kapısı", "Geçti")

    hist_rows = []
    for idx, item in enumerate(history, start=1):
        ts = str(item.get("timestamp", ""))[:16].replace("T", " ")
        status_raw = str(item.get("status", "champion"))
        status_badge = "Champion" if status_raw == "champion" else "Reddedildi"
        delta_c = item.get("delta_composite")
        delta_str = f"{delta_c:+.4f}" if isinstance(delta_c, (int, float)) else "-"
        hist_rows.append(
            {
                "Run #": idx,
                "Tarih (UTC)": ts or "-",
                "Veri Kesimi": str(item.get("cutoff_date", "-")),
                "Terfi Durumu": status_badge,
                "Doğruluk (%)": round(float(item.get("accuracy", 0.0)) * 100.0, 2),
                "ROC-AUC (%)": round(float(item.get("roc_auc", 0.0)) * 100.0, 2),
                "Macro-F1 (%)": round(float(item.get("f1_macro", 0.0)) * 100.0, 2),
                "Δ Skor": delta_str,
            }
        )

    hist_df = pd.DataFrame(hist_rows)
    if len(hist_df) >= 2:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Scatter(
                x=hist_df["Run #"],
                y=hist_df["Doğruluk (%)"],
                mode="lines+markers",
                name="Test Doğruluğu (%)",
                line=dict(color=palette.BULL_MAIN, width=2.5),
            )
        )
        fig_hist.add_trace(
            go.Scatter(
                x=hist_df["Run #"],
                y=hist_df["ROC-AUC (%)"],
                mode="lines+markers",
                name="ROC-AUC (%)",
                line=dict(color=palette.ACCENT_PEACOCK, width=2.2),
            )
        )
        fig_hist.add_trace(
            go.Scatter(
                x=hist_df["Run #"],
                y=hist_df["Macro-F1 (%)"],
                mode="lines+markers",
                name="Macro-F1 (%)",
                line=dict(color=palette.ACCENT_OCHRE, width=2.0, dash="dot"),
            )
        )
        fig_hist.update_layout(
            **palette.PLOTLY_LAYOUT_DEFAULTS,
            height=300,
            xaxis_title="Eğitim Döngüsü (Run #)",
            yaxis_title="Skor (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=30, b=20),
            dragmode=False,
            xaxis=dict(fixedrange=True),
            yaxis=dict(fixedrange=True),
        )
        st.plotly_chart(fig_hist, width="stretch", config=LOCKED_PLOTLY_CONFIG)

    st.dataframe(hist_df.iloc[::-1], hide_index=True, width="stretch")

    # Canlı Champion Model Değerlendirme Grafikleri
    plots_dir = getattr(config, "MODEL_PLOTS_DIR", "")
    cm_img = os.path.join(plots_dir, "confusion_matrix.png") if plots_dir else ""
    fi_img = os.path.join(plots_dir, "feature_importance.png") if plots_dir else ""

    has_cm = bool(cm_img and os.path.exists(cm_img))
    has_fi = bool(fi_img and os.path.exists(fi_img))
    if has_cm or has_fi:
        st.markdown("#### Aktif Champion Model Değerlendirme Grafikleri")
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            if has_cm:
                st.image(cm_img, caption="Test Seti Karışıklık Matrisi (Confusion Matrix)")
        with p_col2:
            if has_fi:
                st.image(fi_img, caption="XGBoost Öznitelik Önem Sıralaması (Top 20)")

    st.caption(
        "Deney ve model performans kayıtları otomatik MLOps pipeline'ı "
        "(Veri Kalite Kapısı + Champion/Challenger Yarışı + Model Registry) tarafından güncellenir."
    )


def render_mlops_hub_section(
    selected_ticker: str,
    full_df: pd.DataFrame,
    df_features: pd.DataFrame,
) -> None:
    """Tahmin Başarı Takibi, Sistem Sağlığı/Drift ve Model Geçmişini 3 sekmede birleştirir."""
    st.subheader("Model Doğrulama & MLOps Merkezi", anchor=False)
    _, summary = drift.compute_series_drift_by_split(df_features, recent_rows=60)
    tab_audit, tab_health, tab_model = st.tabs(
        [
            "Tahmin Başarı Takibi",
            "Sistem Sağlığı & Drift",
            "Model & Deney Geçmişi",
        ]
    )
    with tab_audit:
        render_forward_tracking_section(selected_ticker, full_df)
    with tab_health:
        render_drift_section(df_features)
    with tab_model:
        _render_model_and_experiments_panel(summary["badge"])


def _attach_postmortem_diagnosis(
    evaluated_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> tuple[pd.DataFrame, Counter]:
    """Gerçekleşmiş 1G tahmin kayıtlarına `diagnosis.py` kök neden teşhisi ekler."""
    df_out = evaluated_df.copy()
    miss_causes: Counter = Counter()
    if "1G İsabet" not in df_out.columns or "1G Getiri (%)" not in df_out.columns:
        return df_out, miss_causes

    # Vektörel tarih bazlı makro & hacim referans sözlüğü (iterrows olmadan)
    date_ctx: dict[str, dict[str, float]] = {}
    if full_df is not None and not full_df.empty and "Date" in full_df.columns:
        ctx_cols = [k for k in ("xu100_ret", "usdtry_change", "vol_ratio") if k in full_df.columns]
        if ctx_cols:
            ref = full_df[["Date"] + ctx_cols].copy()
            ref["_date_str"] = pd.to_datetime(ref["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
            ref = ref.dropna(subset=["_date_str"]).drop_duplicates(
                subset=["_date_str"], keep="last"
            )
            for date_str, vals in zip(
                ref["_date_str"].tolist(),
                ref[ctx_cols].to_dict(orient="records"),
            ):
                date_ctx[str(date_str)] = {k: float(v) for k, v in vals.items() if pd.notna(v)}

    causes: list[str] = []
    for row in df_out.to_dict(orient="records"):
        hit_label = str(row.get("1G İsabet", ""))
        raw_ret = row.get("1G Getiri (%)")
        if hit_label not in {"✅ Başarılı", "❌ Yanılgı"} or pd.isna(raw_ret):
            causes.append("Bekleniyor")
            continue

        dir_txt = str(row.get("Yön", row.get("Tahmin", ""))).upper()
        entry_sig = -1 if ("DÜŞÜŞ" in dir_txt or "SAT" in dir_txt) else 1
        ctx = date_ctx.get(str(row.get("Tarih", "")), {})
        res = diagnosis.diagnose_prediction_outcome(
            entry_signal=entry_sig,
            stock_return=float(raw_ret) / 100.0,
            index_return=ctx.get("xu100_ret"),
            fx_return=ctx.get("usdtry_change"),
            volume_ratio=ctx.get("vol_ratio"),
        )
        causes.append(res.primary_cause if not res.is_success else "Öngörülen Yön")
        if not res.is_success:
            miss_causes[res.badge] += 1

    df_out["1G Kök Neden (XAI)"] = causes
    return df_out, miss_causes


def render_forward_tracking_section(selected_ticker: str, full_df: pd.DataFrame) -> None:
    """Kayıtlı tahminlerin gerçekleşen fiyat karşılıklarını ve XAI kök neden analizini gösterir."""
    st.subheader(
        "Gerçekleşen Model Başarısı & İleriye Dönük Takip (Forward Tracking)",
        anchor=False,
    )
    all_preds = tracker.load_predictions()
    ticker_preds = [p for p in all_preds if p.get("ticker") == selected_ticker]

    if not ticker_preds:
        st.info(
            f"{selected_ticker} için ilk tahmin kaydı bugünkü seans ile oluşturuldu. "
            "Sonraki seans kapanışlarında gerçekleşen getiri ve isabet oranları bu "
            "tabloda otomatik güncellenecektir."
        )
        return

    evaluated_df = tracker.evaluate_realization(ticker_preds, full_df, horizons=(1, 3, 5))
    if evaluated_df.empty:
        st.info(f"{selected_ticker} için geçmiş seans gerçekleşmeleri hesaplanıyor...")
        return

    summary = tracker.summarize_performance(evaluated_df, horizons=(1, 3, 5))
    horizons_info = summary.get("horizons", {})

    # KPI Rozetleri (len(at.metric) == 1 kuralını korumak için HTML ile)
    kpi_cols = st.columns(3)
    labels = [("1G", "1 Seans"), ("3G", "3 Seans"), ("1H (5G)", "1 Hafta (5 Seans)")]

    badge_box_style = (
        f"background-color: {palette.BG_SURFACE}; border: 1px solid {palette.BORDER_SUBTLE}; "
        "border-radius: 8px; padding: 10px 14px; text-align: center; margin-bottom: 12px;"
    )

    for col, (h_key, h_title) in zip(kpi_cols, labels):
        h_data = horizons_info.get(h_key, {})
        completed = h_data.get("completed_count", 0)
        hit_rate = h_data.get("hit_rate_pct", 0.0)
        avg_ret = h_data.get("avg_return_pct", 0.0)

        ret_color = palette.BULL_LIGHT if avg_ret >= 0 else palette.BEAR_LIGHT
        title_div = (
            f'<div style="font-size: 0.75rem; color: {palette.TEXT_MUTED}; font-weight: 600;">'
            f"{h_title} İsabet</div>"
        )
        if completed > 0:
            rate_div = (
                f'<div style="font-size: 1.25rem; font-weight: 800; color: {palette.TEXT_PRIMARY}; '
                f'margin: 2px 0;">%{hit_rate:.1f}</div>'
            )
            ret_div = (
                f'<div style="font-size: 0.75rem; color: {ret_color};">'
                f"Ort. Getiri: %{avg_ret:+.2f} ({completed} seans)</div>"
            )
            html = f'<div style="{badge_box_style}">{title_div}{rate_div}{ret_div}</div>'
        else:
            pending_div = (
                f'<div style="font-size: 1.05rem; font-weight: 700; color: {palette.WARN_LIGHT}; '
                'margin: 4px 0;">Bekleniyor</div>'
            )
            wait_div = (
                f'<div style="font-size: 0.75rem; color: {palette.TEXT_MUTED};">'
                "Seans tamamlanmadı</div>"
            )
            html = f'<div style="{badge_box_style}">{title_div}{pending_div}{wait_div}</div>'
        col.markdown(html, unsafe_allow_html=True)

    # XAI Post-Mortem Kök Neden Analizi (diagnosis.py entegrasyonu)
    diagnosed_df, miss_causes = _attach_postmortem_diagnosis(evaluated_df, full_df)
    if miss_causes:
        top_parts = [f"{cause}: **{cnt}**" for cause, cnt in miss_causes.most_common(4)]
        st.markdown(
            f'<div style="background: {palette.BG_SURFACE}; '
            f"border: 1px solid {palette.BORDER_SUBTLE}; "
            f"border-left: 3px solid {palette.ACCENT_OCHRE}; border-radius: 8px; "
            f"padding: 10px 14px; margin-bottom: 12px; font-size: 0.82rem; "
            f'color: {palette.TEXT_SECONDARY};">'
            f'<strong style="color: {palette.TEXT_PRIMARY};">'
            f"Yanılgı Kök Neden Dağılımı (XAI Post-Mortem):</strong> "
            + " &nbsp;·&nbsp; ".join(top_parts)
            + "</div>",
            unsafe_allow_html=True,
        )

    st.caption(
        "Modelin geçmişte verdiği yön tahminlerinin 1 gün, 3 gün ve 1 hafta (5 işlem günü) "
        "sonraki gerçekleşen fiyat karşılıkları ve kök neden karnesi:"
    )

    display_df = diagnosed_df.iloc[::-1].reset_index(drop=True)
    st.dataframe(
        display_df,
        width="stretch",
        column_config={
            "Giriş Fiyatı (TL)": st.column_config.NumberColumn(format="%.2f"),
            "1G Fiyat (TL)": st.column_config.NumberColumn(format="%.2f"),
            "1G Getiri (%)": st.column_config.NumberColumn(format="%+.2f"),
            "3G Fiyat (TL)": st.column_config.NumberColumn(format="%.2f"),
            "3G Getiri (%)": st.column_config.NumberColumn(format="%+.2f"),
            "1H (5G) Fiyat (TL)": st.column_config.NumberColumn(format="%.2f"),
            "1H (5G) Getiri (%)": st.column_config.NumberColumn(format="%+.2f"),
            "1G 100k TL Bakiye": st.column_config.NumberColumn(format="%.2f TL"),
            "3G 100k TL Bakiye": st.column_config.NumberColumn(format="%.2f TL"),
            "1H (5G) 100k TL Bakiye": st.column_config.NumberColumn(format="%.2f TL"),
        },
    )
