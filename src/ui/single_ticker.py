"""Tek hisse senedi detay analizi, SHAP açıklamaları, grafikler ve backtest sekmesi."""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import (
    backtest,
    calibration,
    config,
    drift,
    explain,
    features,
    fundamental_rag,
    hybrid_decision,
    kap_llm,
    kap_news,
    live_market,
    mlflow_tracking,
    model_metadata,
    multi_horizon,
    patterns,
    risk_sizing,
    session_calendar,
    signals,
    simulator,
    tracker,
)
from src.ui import palette
from src.ui.components import (
    get_cached_macro_data,
    get_prediction_data,
    load_ensemble_model,
    load_model,
)

BACKTEST_MONTHS = 6

PLOTLY_CONFIG: dict[str, object] = {
    "scrollZoom": True,
    "displayModeBar": "hover",
    "doubleClick": "reset+autosize",
    "responsive": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

LOCKED_PLOTLY_CONFIG: dict[str, object] = {
    "scrollZoom": False,
    "displayModeBar": False,
    "doubleClick": False,
    "responsive": True,
    "displaylogo": False,
}


def render_backtest(model, df_processed, threshold=config.PROB_THRESHOLD_HIGH, cost=0.0):
    """Modelin yükseliş sinyallerini izleyen al/nakit stratejisini al-tut ile kıyaslar."""
    st.subheader(f"Geçmiş Strateji Getirisi (Backtest, Son {BACKTEST_MONTHS} Ay)", anchor=False)
    bt_c1, bt_c2 = st.columns([5, 5], vertical_alignment="center")
    with bt_c1:
        use_kelly = st.checkbox(
            "🎯 Dinamik Kelly Boyutlandırmalı Backtest Göster",
            value=False,
            help=(
                "Sermayeyi sabit %100 yerine güven skoru ve oynaklığa göre "
                "dinamik tahsis eder (#71)."
            ),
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

    fig.update_layout(
        yaxis_title="Kümülatif Getiri (%)",
        hovermode="x unified",
        dragmode="pan",
    )
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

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

    # Kurumsal Risk Metrikleri Şeridi (CAGR / Sortino / Calmar)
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

    st.markdown("##### Bu Kıyaslama Grafiği Nasıl Okunmalı?")
    st.markdown(
        """
        * **Al ve Tut (Gri Çizgi - Benchmark):** Hissenin **kendi saf piyasa getirisi ve
          doğal fiyat grafiğidir**. 6 ay önce hisseyi alıp aradaki hiçbir düşüş veya yükselişe
          dokunmadan bugüne kadar öylece tutsaydınız portföyün nasıl değişeceğini gösterir.
        * **Model Stratejisi (Turkuaz Çizgi):** Yapay zekanın yönettiği **alım-satım
          portföyüdür**. Model *Yükseliş* öngördüğünde hissede kalarak kârı hedefler; *Düşüş*
          veya *Belirsiz* öngördüğünde ise hisseyi satıp **TL Nakde** geçer.
        * **Model (Kelly Dinamik - Yeşil Kesikli Çizgi):** Pozisyon boyutunu sabit %100
          yapmak yerine güven skoru ve oynaklığa (volatilite) göre dinamik ayarlayan
          risk kontrollü sermaye dağılımıdır.
        * **Özet Kuralı:** Strateji çizgisi gri çizginin üzerinde kaldığı sürece; model düşüş
          günlerinde nakde geçerek hisseye göre **daha az kaybetmiş veya daha çok kazanmış**
          demektir.
        """
    )


def render_backtest_lab_section(
    model,
    df_processed: pd.DataFrame,
    threshold: float = config.PROB_THRESHOLD_HIGH,
    cost: float = 0.001,
) -> None:
    """Güven eşiği taraması, olasılık kalibrasyonu ve BIST 30 Walk-Forward portföy laboratuvarı."""
    st.subheader("Strateji & Portföy Laboratuvarı", anchor=False)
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
                height=260,
                margin=dict(l=10, r=10, t=25, b=10),
                xaxis_title="Tahmin Edilen Olasılık",
                yaxis_title="Gerçekleşen Yükseliş Oranı",
                dragmode=False,
                xaxis=dict(fixedrange=True),
                yaxis=dict(fixedrange=True),
            )
            st.plotly_chart(fig_rel, width="stretch", config=LOCKED_PLOTLY_CONFIG)

    st.markdown("---")
    st.markdown("#### BIST 30 Örneklem Dışı Walk-Forward Portföy Backtesti (Top-K vs. XU100)")
    st.caption(
        "Yalnızca modelin eğitim kesiminden sonraki örneklem dışı (out-of-sample) günlerde, "
        "her gün güven eşiğini geçen en yüksek olasılıklı ilk K BIST 30 hissesine maliyetli "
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
    if st.button("BIST 30 Portföy Backtestini Çalıştır", key="run_wf_port_btn"):
        if not os.path.exists(config.DATA_PATH):
            st.warning("Tarihsel BIST 30 veri seti bulunamadı.")
        else:
            with st.spinner("Örneklem dışı BIST 30 portföy backtesti hesaplanıyor..."):
                raw_all = pd.read_csv(config.DATA_PATH)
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
                            y=port_res.curve["equal_weight_bist30"] * 100,
                            mode="lines",
                            name="BIST 30 Eşit Ağırlık",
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
                        delta=f"BIST 30 EA: %{ew_ret:+.2f}",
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


def render_risk_sizing_section(selected_ticker: str, prob: float, volatility: float):
    """Kelly Kriteri ve volatiliteye duyarlı pozisyon boyutlandırma bölümü (#71)."""
    st.markdown("#### Sermaye Tahsisi & Pozisyon Boyutlandırma (Kelly)")
    rec = risk_sizing.recommend_position_size(
        selected_ticker,
        prob=prob,
        volatility=volatility,
        min_threshold=config.PROB_THRESHOLD_HIGH,
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Önerilen Hisse Payı:** `%{rec.position_size * 100:.1f}`")
    c2.markdown(f"**Önerilen Nakit Payı:** `%{rec.cash_size * 100:.1f}`")
    c3.markdown(f"**Risk Seviyesi:** {rec.risk_level}")

    st.caption(
        f"Hesaplama: Ham Kelly: `%{rec.kelly_raw * 100:.1f}` · "
        f"Volatilite Çarpanı: `{rec.vol_multiplier:.2f}` "
        f"(Hedef: %25.0, Hisse: %{volatility * 100:.1f})"
    )
    st.info(rec.summary_note)


def render_drift_section(df_features):
    """Öznitelik sapmasını (Data Drift / PSI) ve model bilgisini özetler (#13, #45, #69)."""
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
        st.dataframe(drift_df[["Öznitelik", "Rozet", "PSI", "Öneri"]])

    # Canlı Kavram Kayması (Concept Drift — Son 14 Günlük Gerçekleşen Tahmin İsabeti)
    st.markdown("---")
    st.subheader("🎯 Canlı Kavram Kayması (Concept Drift — Son 14 Gün)", anchor=False)
    try:
        audit_preds = tracker.load_predictions()
        price_ref = (
            pd.read_csv(config.DATA_PATH)
            if os.path.exists(config.DATA_PATH)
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
                "🚨 Son 14 günlük gerçekleşen isabet oranı %45 kritik eşiğinin altında! "
                "Kapalı döngü MLOps otomasyonu (`retrain.yml`) bir sonraki çalışmada "
                "otomatik Optuna hiperparametre optimizasyonunu (`--tune`) tetikleyecektir."
            )
    except Exception:
        st.caption("Kavram kayması izleme verisi henüz oluşmadı.")

    st.markdown("---")
    st.subheader("ℹ️ Model Bilgisi & Mimari Özeti", anchor=False)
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
        mc6.write(f"**Veri Sağlığı (PSI):** {summary['badge']}")
        st.write("**Model Motoru:** 🌲 XGBoost · ⚡ LightGBM · 🐱 CatBoost")
    else:
        st.write("Model meta-verisi bulunamadı.")

    st.markdown("---")
    st.subheader("🧪 MLOps Deney Geçmişi & Champion/Challenger Evrimi", anchor=False)
    history = mlflow_tracking.load_experiment_history()
    if not history:
        st.info(
            "Henüz kaydedilmiş bir MLOps deney tarihçesi bulunmuyor. "
            "Haftalık `retrain.yml` veya yerel `src/model_train.py` çalıştırıldığında "
            "Champion vs. Challenger sonuçları burada listelenecektir."
        )
        return

    latest = history[-1]
    latest_status = "🏆 Champion" if latest.get("status") == "champion" else "🛡️ Korundu"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Toplam Deney", f"{len(history)}")
    k2.metric("Son Karar", latest_status)
    k3.metric("Bileşik Skor", f"%{float(latest.get('composite_score', 0.0)) * 100:.2f}")
    k4.metric("Pandera Veri Kapısı", "✅ Geçti")

    hist_rows = []
    for idx, item in enumerate(history, start=1):
        ts = str(item.get("timestamp", ""))[:16].replace("T", " ")
        status_raw = str(item.get("status", "champion"))
        status_badge = "🏆 Champion" if status_raw == "champion" else "🛡️ Reddedildi"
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
            height=300,
            xaxis_title="Eğitim Döngüsü (Run #)",
            yaxis_title="Skor (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_hist, use_container_width=True, config=PLOTLY_CONFIG)

    st.dataframe(hist_df.iloc[::-1], hide_index=True, use_container_width=True)

    # Canlı Champion Model Değerlendirme Grafikleri (Confusion Matrix & Feature Importance)
    plots_dir = getattr(config, "MODEL_PLOTS_DIR", "")
    cm_img = os.path.join(plots_dir, "confusion_matrix.png") if plots_dir else ""
    fi_img = os.path.join(plots_dir, "feature_importance.png") if plots_dir else ""

    has_cm = bool(cm_img and os.path.exists(cm_img))
    has_fi = bool(fi_img and os.path.exists(fi_img))
    if has_cm or has_fi:
        st.markdown("#### 📊 Aktif Champion Model Değerlendirme Grafikleri")
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            if has_cm:
                st.image(cm_img, caption="Test Seti Karışıklık Matrisi (Confusion Matrix)")
        with p_col2:
            if has_fi:
                st.image(fi_img, caption="XGBoost Öznitelik Önem Sıralaması (Top 20)")

    st.caption(
        "Veri kaynağı: `models/experiment_history.json` & `models/plots/` "
        "(Pandera Şema Kapısı + Champion/Challenger Head-to-Head + MLflow Model Registry)."
    )


@st.cache_data(ttl=900, show_spinner=False)
def get_cached_fundamental_report(ticker: str) -> fundamental_rag.FundamentalReport | None:
    """Tekil hisse için temel analiz raporunu 15 dakika boyunca önbellekte tutar."""
    return fundamental_rag.fetch_fundamental_report(ticker)


@st.cache_data(ttl=15, show_spinner=False)
def get_cached_live_market_quotes() -> dict[str, live_market.LiveQuote]:
    """BIST hisselerinin 0 gecikmeli canlı kotasyonlarını 15 saniyede bir tazeler."""
    return live_market.fetch_live_quotes()


def render_kap_llm_section(
    selected_ticker: str,
    report: fundamental_rag.FundamentalReport | None = None,
):
    """KAP bildirimlerini ve LLM destekli temel analiz özetini gösterir (#70)."""
    st.subheader("📑 Yapay Zeka Temel Analiz & KAP Yorumu", anchor=False)
    disclosures = kap_news.fetch_latest_disclosures(selected_ticker, limit=5)
    is_rag_source = False
    has_signal = any(d.category != kap_news.EventCategory.NEUTRAL for d in disclosures)
    if (not disclosures or not has_signal) and report is not None and report.recent_disclosures:
        disclosures = fundamental_rag.convert_disclosures_to_kap(
            selected_ticker, report.recent_disclosures
        )
        is_rag_source = True

    analysis = kap_llm.analyze_disclosures_with_llm(selected_ticker, disclosures)

    if is_rag_source:
        if analysis.provider == "gemini":
            provider_badge = "✨ Gemini LLM (RAG KAP)"
        else:
            provider_badge = "🏢 RAG Chatbot KAP Verisi"
    else:
        provider_badge = (
            "✨ Gemini LLM"
            if analysis.provider == "gemini"
            else "⚙️ Kural Tabanlı (Yedek Mod)"
            if analysis.provider == "rule_based"
            else "⚪ Bildirim Yok"
        )
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**KAP Etki Rozeti:** {analysis.badge}")
    c2.markdown(f"**Etki Skoru:** `{analysis.impact_score:+.2f}`")
    c3.markdown(f"**Analiz Kaynağı:** `{provider_badge}`")

    if analysis.summary:
        st.markdown(f"**Özet Değerlendirme:** {analysis.summary}")

    st.markdown("**Finansal Öne Çıkanlar (Temel Göstergeler):**")
    for bullet in analysis.bullets:
        st.markdown(f"- {bullet}")

    if not disclosures and report is not None and report.fundamental_summary:
        pe_val = f"{report.key_metrics.pe_ratio:.2f}" if report.key_metrics.pe_ratio else "—"
        pb_val = f"{report.key_metrics.pb_ratio:.2f}" if report.key_metrics.pb_ratio else "—"
        st.info(
            f"💡 **Kurumsal Bilanço Köprüsü:** Son günlerde olağanüstü anlık bir KAP bildirimi "
            f"(ihale, SPK tedbiri, geri alım vb.) bulunmamaktadır. Şirketin güncel dönem "
            f"**Bilanço Görünümü: {report.badge}** (F/K: `{pe_val}`, PD/DD: `{pb_val}`).\n\n"
            f"Dönemsel kârlılık, büyüme katalizörleri ve risk faktörleri için sol menüdeki "
            f"**'Temel Analiz & Bilanço Asistanı'** sekmesini inceleyebilirsiniz."
        )

    if analysis.error_message:
        st.caption(f"ℹ️ Not: {analysis.error_message}")

    if is_rag_source and report is not None and report.recent_disclosures:
        st.markdown("---")
        st.markdown("**Son KAP & Finansal Bildirimleri (RAG Chatbot Veri Deposu):**")
        formatted_rows = []
        for item in report.recent_disclosures:
            etki_val = str(item.get("Etki", item.get("impact", "Nötr")))
            if any(pos in etki_val.lower() for pos in ["pozitif", "olumlu", "positive"]):
                etki_badge = "🟢 Pozitif"
            elif any(neg in etki_val.lower() for neg in ["negatif", "olumsuz", "negative"]):
                etki_badge = "🔴 Negatif"
            else:
                etki_badge = "⚪ Nötr"
            formatted_rows.append(
                {
                    "Tarih": item.get("Tarih", item.get("date", "—")),
                    "Kategori": item.get("Kategori", item.get("category", "KAP")),
                    "Başlık": item.get("Başlık", item.get("title", "—")),
                    "Etki": etki_badge,
                }
            )
        st.table(pd.DataFrame(formatted_rows))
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
        st.dataframe(disc_table)


def render_fundamental_rag_section(
    selected_ticker: str,
    report: fundamental_rag.FundamentalReport | None = None,
):
    """Financial Analyst ChatBot Project temel analiz ve bilanço özetini gösterir."""
    st.subheader("🏢 Kurumsal Temel Analiz & Bilanço Chatbot'u (RAG)", anchor=False)
    if report is None:
        report = get_cached_fundamental_report(selected_ticker)
    chatbot_link = fundamental_rag.build_chatbot_deeplink(selected_ticker)

    box_style = (
        f"background-color: {palette.BG_SURFACE}; border: 1px solid {palette.BORDER_SUBTLE}; "
        f"border-left: 4px solid {palette.ACCENT_OCHRE}; "
        "border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; "
        "display: flex; justify-content: space-between; align-items: center; "
        "flex-wrap: wrap; gap: 8px;"
    )
    btn_style = (
        f"background-color: {palette.ACCENT_OCHRE}; color: {palette.BG_CANVAS}; font-weight: 700; "
        "font-size: 0.82rem; padding: 6px 14px; border-radius: 6px; "
        "text-decoration: none; display: inline-block;"
    )
    st.markdown(
        f"""
        <div style="{box_style}">
            <span style="color: {palette.TEXT_PRIMARY}; font-size: 0.90rem;">
                🏢 <strong>{selected_ticker}</strong> için KAP raporları, bilanço ve dipnotları
                analiz eden yapay zeka asistanına soru sorun.
            </span>
            <a href="{chatbot_link}" target="_blank" style="{btn_style}">
                Chatbot'a Git ↗
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if report is not None:
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Temel Görünüm:** {report.badge}")
        c2.markdown(f"**Rapor Tarihi:** `{report.report_date or 'Güncel'}`")
        source_badge = (
            "⚡ Yerel Önbellek"
            if report.source == "local_cache"
            else ("🌐 Chatbot API" if report.source == "api" else "🐙 GitHub Veri Deposu")
        )
        c3.markdown(f"**Veri Kaynağı:** `{source_badge}`")

        if report.fundamental_summary:
            st.markdown(f"**Bilanço & Faaliyet Özeti:**\n\n{report.fundamental_summary}")

        km = report.key_metrics
        r_col1, r_col2, r_col3, r_col4 = st.columns(4)
        pe_str = f"{km.pe_ratio:.2f}" if km.pe_ratio is not None else "—"
        pb_str = f"{km.pb_ratio:.2f}" if km.pb_ratio is not None else "—"
        r_col1.markdown(f"**F/K Oranı:** `{pe_str}`")
        r_col2.markdown(f"**PD/DD:** `{pb_str}`")
        r_col3.markdown(f"**Net Kâr Trendi:** `{km.net_profit_margin_trend}`")
        r_col4.markdown(f"**Borçluluk:** `{km.debt_to_equity}`")

        if report.catalysts:
            st.markdown("**🚀 Yukarı Yönlü Katalizörler & Büyüme Faktörleri:**")
            for cat in report.catalysts:
                st.markdown(f"- {cat}")

        if report.risk_factors:
            st.markdown("**⚠️ Temel ve Finansal Risk Faktörleri:**")
            for risk in report.risk_factors:
                st.markdown(f"- {risk}")

        if report.recent_disclosures:
            st.markdown("---")
            st.markdown("**📋 Son KAP & Finansal Bildirimleri (Chatbot Hafızası):**")
            formatted_disclosures = []
            for item in report.recent_disclosures:
                etki_val = str(item.get("Etki", item.get("impact", "Nötr")))
                if any(pos in etki_val.lower() for pos in ["pozitif", "olumlu", "positive"]):
                    etki_badge = "🟢 Pozitif"
                elif any(neg in etki_val.lower() for neg in ["negatif", "olumsuz", "negative"]):
                    etki_badge = "🔴 Negatif"
                else:
                    etki_badge = "⚪ Nötr"
                formatted_disclosures.append(
                    {
                        "Tarih": item.get("Tarih", item.get("date", "—")),
                        "Kategori": item.get("Kategori", item.get("category", "KAP")),
                        "Başlık": item.get("Başlık", item.get("title", "—")),
                        "Etki": etki_badge,
                    }
                )
            st.table(pd.DataFrame(formatted_disclosures))
    else:
        st.markdown(
            f"ℹ️ *{selected_ticker} için önceden üretilmiş statik özet rapor bulunamadı. "
            f"Yukarıdaki butona tıklayarak **Financial Analyst ChatBot** üzerinden "
            f"canlı RAG analizini başlatabilirsiniz.*"
        )


def render_quant_and_macro_section(selected_ticker: str) -> None:
    """Derin Kantitatif Karne (DuPont/Altman Z/DCF/Temettü) ve Makro Şok Simülatörü."""
    st.subheader(
        "Derin Kantitatif Karne (DuPont ROE • Altman Z • DCF • Temettü)",
        anchor=False,
    )
    quant_data = fundamental_rag.fetch_quant_metrics(selected_ticker)
    dup = quant_data.get("dupont", {})
    alt = quant_data.get("altman_z", {})
    dcf = quant_data.get("dcf_valuation", {})
    div = quant_data.get("dividend_safety", {})

    q_col1, q_col2, q_col3, q_col4 = st.columns(4)
    q_col1.markdown(
        f"**Özkaynak Kârlılığı (ROE):**<br>`%{dup.get('roe_pct', 0.0):.1f}`",
        unsafe_allow_html=True,
    )
    q_col2.markdown(
        f"**Net Kâr Marjı:**<br>`%{dup.get('net_profit_margin_pct', 0.0):.1f}`",
        unsafe_allow_html=True,
    )
    q_col3.markdown(
        f"**Aktif Devir / Kaldıraç:**<br>`{dup.get('asset_turnover', 0.0):.2f}x` / "
        f"`{dup.get('equity_multiplier', 1.0):.2f}x`",
        unsafe_allow_html=True,
    )
    q_col4.markdown(
        f"**Altman Z-Skoru:**<br>`{alt.get('z_score', 0.0):.2f}` ({alt.get('zone', '—')})",
        unsafe_allow_html=True,
    )
    st.caption(
        f"🔍 **DuPont Ana İtici Güç:** {dup.get('driver', '—')} — "
        f"{dup.get('quality_assessment', '')} | **Finansal Dayanıklılık:** "
        f"{alt.get('interpretation', '')}"
    )

    fair_val = dcf.get("estimated_fair_value_million_tl", 0.0)
    d_col1, d_col2, d_col3, d_col4 = st.columns(4)
    d_col1.markdown(
        f"**DCF Adil Şirket Değeri:**<br>`{fair_val:,.0f} M TL`",
        unsafe_allow_html=True,
    )
    d_col2.markdown(
        f"**Temettü Güvenlik Skoru:**<br>`{div.get('dividend_safety_score', 0.0):.0f} / 100`",
        unsafe_allow_html=True,
    )
    d_col3.markdown(
        f"**Temettü Verimi / Dağıtım:**<br>`%{div.get('yield_pct', 0.0):.1f}` / "
        f"`%{div.get('payout_pct', 0.0):.1f}`",
        unsafe_allow_html=True,
    )
    d_col4.markdown(
        f"**Serbest Nakit Akış (FCF) Marjı:**<br>`%{div.get('fcf_margin_pct', 0.0):.1f}`",
        unsafe_allow_html=True,
    )
    st.caption(f"👑 **Temettü Sınıfı:** {div.get('category', '—')} — {div.get('takeaway', '')}")

    # Makroekonomik Şok & Tornado Duyarlılık Simülatörü
    st.markdown("---")
    st.subheader("Makroekonomik Şok & Tornado Duyarlılık Simülatörü", anchor=False)
    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        usd_shock = st.slider(
            "💵 USD/TRY Kur Şoku (%)",
            min_value=-20.0,
            max_value=40.0,
            value=10.0,
            step=2.5,
            key=f"macro_usd_{selected_ticker}",
        )
    with s_col2:
        rate_shock = st.slider(
            "🏦 TCMB Politika Faizi Şoku (Baz Puan)",
            min_value=-500.0,
            max_value=1000.0,
            value=250.0,
            step=50.0,
            key=f"macro_rate_{selected_ticker}",
        )
    with s_col3:
        oil_shock = st.slider(
            "🛢️ Brent Petrol Şoku (%)",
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
            y=["🛢️ Brent Petrol", "🏦 Politika Faizi", "💵 USD/TRY Kuru"],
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
        xaxis_title="Tahmini Net Kâr Etkisi (%)",
        height=230,
        margin=dict(l=20, r=20, t=20, b=20),
        dragmode=False,
        xaxis=dict(fixedrange=True),
        yaxis=dict(fixedrange=True),
    )
    st.plotly_chart(tornado_fig, width="stretch", config=LOCKED_PLOTLY_CONFIG)


def render_peer_comparison_section(selected_ticker: str) -> None:
    """Seçili hisse ile rakip bir BIST 30 hissesinin DuPont ve Altman Z kıyaslamasını gösterir."""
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
    comp_a = peer_res.get("company_a", {})
    comp_b = peer_res.get("company_b", {})
    st.markdown(
        f"🏆 **Kalite Lideri:** `{peer_res.get('quality_leader', '—')}` — "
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
            <span>📈 <strong>Teknik Olasılık:</strong> %{decision.technical_prob * 100:.1f}</span>
            <span>📑 <strong>KAP Temel Duygu:</strong> {fund_text}</span>
            <span>⚖️ <strong>Ağırlık:</strong> %55 Teknik + %45 Temel</span>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def render_forward_tracking_section(selected_ticker: str, full_df: pd.DataFrame):
    """Kayıtlı tahminlerin gerçekleşen piyasa fiyatlarıyla başarı karnesini gösterir (#53)."""
    st.subheader(
        "🎯 Gerçekleşen Model Başarısı & İleriye Dönük Takip (Forward Tracking)",
        anchor=False,
    )
    all_preds = tracker.load_predictions()
    ticker_preds = [p for p in all_preds if p.get("ticker") == selected_ticker]

    if not ticker_preds:
        st.info(
            f"ℹ️ {selected_ticker} için ilk tahmin kaydı bugünkü seans ile oluşturuldu. "
            "Sonraki seans kapanışlarında gerçekleşen getiri ve isabet oranları bu "
            "tabloda otomatik güncellenecektir."
        )
        return

    evaluated_df = tracker.evaluate_realization(ticker_preds, full_df, horizons=(1, 3, 5))
    if evaluated_df.empty:
        st.info(f"ℹ️ {selected_ticker} için geçmiş seans gerçekleşmeleri hesaplanıyor...")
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
                'margin: 4px 0;">⏳ Bekleniyor</div>'
            )
            wait_div = (
                f'<div style="font-size: 0.75rem; color: {palette.TEXT_MUTED};">'
                "Seans tamamlanmadı</div>"
            )
            html = f'<div style="{badge_box_style}">{title_div}{pending_div}{wait_div}</div>'
        col.markdown(html, unsafe_allow_html=True)

    st.caption(
        "Modelin geçmişte verdiği yön tahminlerinin 1 gün, 3 gün ve 1 hafta (5 işlem günü) "
        "sonraki gerçekleşen fiyat karşılıkları ve başarı karnesi:"
    )

    display_df = evaluated_df.iloc[::-1].reset_index(drop=True)
    st.dataframe(
        display_df,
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

    # Yüzde getiri oynaklığı üzerinden hesapla
    if full_df is not None and len(full_df) >= 10:
        vol = float(full_df["close"].pct_change(fill_method=None).tail(20).std())
        if np.isnan(vol) or vol <= 0:
            vol = 0.02
    else:
        vol = 0.02
    corridors = multi_horizon.calculate_expected_price_corridor(current_price, vol)

    st.markdown("#### 🎯 Çoklu Vade Trend Matrisi (1 Gün • 1 Hafta • 1 Ay)")

    # 3 Vade Kartı (Derin Obsidyen Kurumsal Palet: #0F131D zemin, #1A2233 sınır)
    m_col1, m_col2, m_col3 = st.columns(3)
    cards = [
        ("1d", "📅 Yarınki Seans (1 Gün)", m_col1),
        ("5d", "📅 Bu Hafta (5 Gün)", m_col2),
        ("20d", "📅 Bu Ay (20 Gün)", m_col3),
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
            icon = "🚀"
        elif fc.signal == -1:
            bg_badge = palette.BG_BEAR_TINT
            border_color = palette.BEAR_DEEP
            text_color = palette.BEAR_LIGHT
            icon = "🔻"
        else:
            bg_badge = palette.BG_WARN_TINT
            border_color = palette.WARN_DEEP
            text_color = palette.WARN_LIGHT
            icon = "⏸️"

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
            f"{icon} {fc.label}</span></div>"
            f'<div style="border-top: 1px solid {palette.BORDER_SUBTLE}; '
            f'padding-top: 8px; margin-top: 4px;">'
            f'<div style="display: flex; justify-content: space-between; '
            f'align-items: center; margin-bottom: 4px;">'
            f'<span style="font-size: 0.82rem; color: {palette.TEXT_SECONDARY}; font-weight: 600;">'
            f"🛡️ %95 Fiyat Koridoru</span>"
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

    # Vade Konsensüs & Konfluans Kutusu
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
        f'🏛️ Vade Konsensüsü: <span style="color: {c_color};">'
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
            * **🛡️ %95 Fiyat Koridoru:** Hissenin son 20 günlük oynaklığına (volatilite) ve
              istatistiksel Gauss dağılımına ($\pm 1.96\sigma$) dayalı olası fiyat aralığıdır.
              Piyasa şoku olmadıkça hissenin %95 ihtimalle bu iki sınır arasında kalması beklenir.
            * **🏛️ Vade Konsensüsü:** 1 Günlük, 1 Haftalık ve 1 Aylık vadelerin ortak sinyal yönünü
              sentezler (örneğin hepsi pozitifse *Güçlü Boğa*, kısa vade düşüş uzun vade yükselişse
              *Dip Alım Fırsatı*).
            """
        )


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

    # Grup 1: Trend Gücü & İvme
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

    # Grup 2: Destek & Direnç Seviyeleri (TL)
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

    # Grup 3: Risk / Ödül Oranı (R:R)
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

    # Grup 4: Fibonacci Düzeltme Seviyeleri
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

    # Grup 5: Dinamik ATR Tabanlı Çıkış ve Hedef Seviyeleri (14G ATR)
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
        c1.markdown(f"**Kırılım / Durum:**<br>{sr.status_label}", unsafe_allow_html=True)
        c2.markdown(
            f"**Direnç (R1):**<br>`{sr.resistance_1:.2f} TL` "
            f"({sr.distance_to_resistance_pct:+.1f}%)",
            unsafe_allow_html=True,
        )
        c3.markdown(f"**Pivot Seviyesi:**<br>`{sr.pivot:.2f} TL`", unsafe_allow_html=True)
        c4.markdown(
            f"**Destek (S1):**<br>`{sr.support_1:.2f} TL` (-{sr.distance_to_support_pct:.1f}%)",
            unsafe_allow_html=True,
        )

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
    """TL bazlı sanal portföy ve kâğıt üzerinde alım-satım simülatörü (#52)."""
    st.subheader(
        "💼 Sanal Portföy & Kâğıt Üzerinde İşlem Simülatörü (Paper Trading)",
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
        f"**Son Portföy Değeri:**<br>`{sim_res.final_value:,.2f} TL` "
        f"(%{sim_res.total_return_pct:+.1f})",
        unsafe_allow_html=True,
    )
    m2.markdown(
        f"**Net Kâr / Zarar:**<br>`{sim_res.net_profit_tl:+,.2f} TL`",
        unsafe_allow_html=True,
    )
    m3.markdown(
        f"**Al ve Tut (Buy & Hold):**<br>`{sim_res.buy_hold_final_value:,.2f} TL` "
        f"(Alfa: `{sim_res.alpha_tl:+,.2f} TL`)",
        unsafe_allow_html=True,
    )
    m4.markdown(
        f"**Kazanma Oranı (Win Rate):**<br>`%{sim_res.win_rate * 100:.1f}` "
        f"({sim_res.winning_trades} Kâr / {sim_res.trades_count} İşlem)",
        unsafe_allow_html=True,
    )

    st.caption(
        f"Ödenen Komisyon: **{sim_res.total_commission_paid:,.2f} TL** · "
        f"Maksimum Çekilme (Max Drawdown): **-%{sim_res.max_drawdown_pct:.1f}** · "
        f"Zararlı İşlemler: **{sim_res.losing_trades}**"
    )

    if not sim_res.daily_timeline.empty:
        fig_sim = go.Figure()
        fig_sim.add_trace(
            go.Scatter(
                x=sim_res.daily_timeline["Date"],
                y=sim_res.daily_timeline["portfolio_value"],
                mode="lines",
                name="✨ Yapay Zeka Portföyü",
                line=dict(color=palette.BULL_MAIN, width=2.5),
            )
        )
        fig_sim.add_trace(
            go.Scatter(
                x=sim_res.daily_timeline["Date"],
                y=sim_res.daily_timeline["buy_hold_value"],
                mode="lines",
                name="📈 Al ve Tut (Buy & Hold)",
                line=dict(color=palette.NEUTRAL_LINE, width=1.5, dash="dash"),
            )
        )
        fig_sim.update_layout(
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
) -> None:
    """Profesyonel göstergeler, mum formasyonları, makro veriler ve Kelly risk masası."""
    st.subheader("Risk Masası & Teknik Detaylar", anchor=False)
    render_financial_tools_section(
        selected_ticker=selected_ticker,
        full_df=full_df,
        current_price=current_price,
    )
    render_patterns_and_sr_section(selected_ticker, full_df)

    # Makro ve Piyasa Göstergeleri (#10)
    macro_cols = ["xu100_ret", "rel_strength_bist", "usdtry_change"]
    if all(col in input_data.columns for col in macro_cols):
        st.markdown("---")
        st.markdown("#### Makro Piyasa Göstergeleri (BIST 100 & USD/TRY)")
        m1, m2, m3 = st.columns(3)
        xu_pct = input_data["xu100_ret"].iloc[-1] * 100
        rel_pct = input_data["rel_strength_bist"].iloc[-1] * 100
        fx_pct = input_data["usdtry_change"].iloc[-1] * 100
        m1.write(f"**BIST 100 Getirisi:** %{xu_pct:+.2f}")
        m2.write(f"**BIST 100 Rölatif Güç:** %{rel_pct:+.2f}")
        m3.write(f"**USD/TRY Değişimi:** %{fx_pct:+.2f}")

    # Sermaye Tahsisi & Pozisyon Boyutlandırma (Kelly) (#71)
    st.markdown("---")
    if len(full_df) >= 10:
        d_vol = float(full_df["close"].pct_change(fill_method=None).tail(20).std())
        if np.isnan(d_vol) or d_vol <= 0:
            d_vol = 0.02
    else:
        d_vol = 0.02
    annual_vol = float(np.clip(d_vol * np.sqrt(252.0), 0.10, 0.80))
    render_risk_sizing_section(selected_ticker, prob, annual_vol)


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
    """Tek hisse senedi detay analizi sekmesini oluşturur."""
    v = active_view.lower()
    is_risk_desk = "risk masası" in v or "teknik detay" in v
    is_backtest_lab = "laboratuvar" in v or "strateji" in v
    is_rag = "bilanço" in v or "colab" in v or "kurumsal" in v or "rag" in v or "chatbot" in v
    is_quant = "kantitatif" in v or "makro" in v or "şok" in v
    is_peer = "rakip" in v or "peer" in v or "kıyaslama" in v
    is_kap = "kap" in v
    is_paper = "paper" in v or "simülatör" in v
    is_tracking = (
        "audit" in v or "doğrulama" in v or "forward" in v or "takip" in v or "başarı" in v
    )
    is_drift = "drift" in v or "sapma" in v or "psi" in v
    is_technical = not (
        is_risk_desk
        or is_backtest_lab
        or is_rag
        or is_quant
        or is_peer
        or is_kap
        or is_paper
        or is_tracking
        or is_drift
    )

    model = load_model()
    with st.spinner(f"{selected_ticker} verileri analiz ediliyor..."):
        df_processed, full_df = get_prediction_data(selected_ticker_full)

        # Canlı (0 gecikmeli) kotasyon entegrasyonu: son gün mumunu ve indikatörleri günceller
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

        # Sadece en son günü al (Yarın için tahmin yapacağız)
        input_data = df_processed.iloc[[-1]]

        # Gerekli Featurelar (Modele dinamik hizalanır)
        X_pred = features.align_model_features(model, input_data)

        # Sinyal güven eşiği kontrolü doğrudan Teknik Tahmin sayfasında (etkilediği yerde)
        if is_technical:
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

        # Tahmin
        prob = model.predict_proba(X_pred)[0][1]  # Artış olasılığı
        signal = signals.classify_signal(prob, prob_low, prob_high)
        # Sinyale göre renkli kutu: yeşil (yükseliş), sarı (nötr), kırmızı (düşüş)
        signal_box, signal_label = {
            signals.UP: (st.success, "**YÜKSELİŞ BEKLENTİSİ** 🚀"),
            signals.NEUTRAL: (st.warning, "**NÖTR / BELİRSİZ PİYASA** ⏸️"),
            signals.DOWN: (st.error, "**DÜŞÜŞ / ZAYIF TREND** 🔻"),
        }[signal]

        # Seans Takvimi Bilgilendirmesi (#16) - Yalnızca ana teknik sayfada gösterilir
        session_info = session_calendar.get_session_info(input_data["Date"].iloc[-1])
        if is_technical:
            if session_info.weekend_notice:
                st.info(session_info.weekend_notice)
            st.caption(session_info.badge_text)

        # GÖSTERGE PANELİ (Seçili hissenin özet fiyat ve sinyal başlığı)
        col1, col2, col3 = st.columns(3)

        # Fiyat ve Değişim Hesaplama (Canlı 0 gecikmeli kotasyon mevcutsa doğrudan onu kullanır)
        if live_q is not None and live_q.last_price > 0:
            current_price = float(live_q.last_price)
            change_rate = float(live_q.change_pct)
        elif len(full_df) >= 2:
            current_price = full_df["close"].iloc[-1]
            prev_price = full_df["close"].iloc[-2]
            change_amount = current_price - prev_price
            change_rate = (change_amount / prev_price) * 100
        else:
            current_price = full_df["close"].iloc[-1]
            change_rate = 0

        with col1:
            st.metric(
                label=f"{selected_ticker} Son Fiyat",
                value=f"{current_price:.2f} TL",
                delta=f"{change_rate:.2f}%",
            )

        with col2:
            st.write(f"🎯 **Modelin Seans Tahmini ({session_info.next_session_str}):**")
            signal_box(signal_label)

        with col3:
            st.write("📊 **Güven Skoru:**")
            signal_box(f"%{prob * 100:.1f} Olasılıkla Yükseliş")

        if live_q is not None:
            q_info = (
                f"🔴 **Canlı Seans Fiyatı:** `{live_q.last_price:.2f} TL` "
                f"({live_q.badge}) &nbsp;|&nbsp; 📊 **Gün İçi:** `{live_q.low:.2f} — "
                f"{live_q.high:.2f} TL` &nbsp;|&nbsp; ⚡ **Hacim:** `{live_q.volume:,.0f}`"
            )
            st.caption(q_info)

        report = get_cached_fundamental_report(selected_ticker)

        # Hibrit Karar Motoru (Teknik ML + RAG Temel Analiz Sentezi) - Yalnızca ana teknik sayfada
        if is_technical:
            f_score = report.sentiment_score if report is not None else None
            decision = hybrid_decision.evaluate_hybrid_decision(
                ticker=selected_ticker,
                technical_prob=prob,
                fundamental_score=f_score,
                prob_high=prob_high,
                prob_low=prob_low,
            )
            render_hybrid_decision_card(decision)

        if is_technical:
            ens_model = load_ensemble_model()
            if ens_model is not None and len(ens_model.models) >= 2:
                try:
                    votes = ens_model.predict_model_votes(input_data)
                    vote_parts = []
                    if "xgboost" in votes:
                        vote_parts.append(f"🌲 XGBoost: `%{votes['xgboost'] * 100:.1f}`")
                    if "lightgbm" in votes:
                        vote_parts.append(f"⚡ LightGBM: `%{votes['lightgbm'] * 100:.1f}`")
                    if "catboost" in votes:
                        vote_parts.append(f"🐱 CatBoost: `%{votes['catboost'] * 100:.1f}`")
                    st.caption(
                        "🏛️ **Canlı Topluluk Oylaması (Ensemble):** "
                        + " &nbsp;·&nbsp; ".join(vote_parts)
                        + f" &nbsp;→&nbsp; **Topluluk: `%{votes['ensemble'] * 100:.1f}`**"
                    )
                except Exception:
                    pass

        # Denetim defteri canlı UI'da salt-okunur (read-only) okunur; resmi yazımları
        # eşzamanlılık güvenliği için yalnızca otonom daily_forecast.yml atomik olarak yapar.
        if is_technical:
            snap = tracker.get_ticker_audit_snapshot(selected_ticker, price_frame=full_df)
            if snap["completed_1d"] > 0 and snap["hit_rate_1d_pct"] is not None:
                st.caption(
                    f"🎯 **Canlı Tahmin Sicili ({selected_ticker}):** Denetim defterinde "
                    f"`{snap['total_records']}` kayıt · Gerçekleşen 1G İsabet: "
                    f"**%{snap['hit_rate_1d_pct']:.1f}** ({snap['completed_1d']} seans) · "
                    f"Ort. Sinyal Getirisi: **%{snap['avg_return_1d_pct']:+.2f}**"
                )

        # Her menü öğesi kendine özel tam sayfa olarak render edilir (açılır/kapanır kutu olmadan)
        if is_risk_desk:
            render_risk_desk_section(
                selected_ticker=selected_ticker,
                input_data=input_data,
                full_df=full_df,
                current_price=current_price,
                prob=prob,
            )
        elif is_backtest_lab:
            render_backtest_lab_section(
                model=model,
                df_processed=df_processed[["Date", "close", "next_close"] + config.FEATURES]
                if "next_close" in df_processed.columns
                else df_processed[["Date", "close"] + config.FEATURES],
                threshold=prob_high,
                cost=cost,
            )
        elif is_rag:
            render_fundamental_rag_section(selected_ticker, report=report)
        elif is_quant:
            render_quant_and_macro_section(selected_ticker)
        elif is_peer:
            render_peer_comparison_section(selected_ticker)
        elif is_kap:
            render_kap_llm_section(selected_ticker, report=report)
        elif is_paper:
            render_paper_trading_simulator_section(
                selected_ticker=selected_ticker,
                full_df=df_processed,
                model=model,
                cost=cost,
            )
        elif is_tracking:
            render_forward_tracking_section(selected_ticker, full_df)
        elif is_drift:
            render_drift_section(df_processed[config.FEATURES])
        elif is_technical:
            # Çoklu Vade Trend Matrisi (1 Gün • 1 Hafta • 1 Ay)
            render_multi_horizon_matrix(
                selected_ticker=selected_ticker,
                input_data=input_data,
                full_df=full_df,
                current_price=current_price,
                prob_low=prob_low,
                prob_high=prob_high,
            )

            # GRAFİK KISMI (Candlestick & Destek/Direnç Seviyeleri)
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
                xaxis_rangeslider_visible=False,
                dragmode="pan",
                hovermode="x unified",
            )
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

            # Explainability (TreeSHAP)
            st.subheader("Model Neden Bu Kararı Verdi?", anchor=False)
            explanation, base_prob = explain.explain_prediction(model, X_pred)
            st.markdown(explain.summarize_drivers(explanation, selected_ticker))

            impacts = explanation["impact"] * 100
            levels = base_prob * 100 + impacts.cumsum()
            fig_explain = go.Figure(
                go.Waterfall(
                    measure=["absolute"] + ["relative"] * len(explanation) + ["total"],
                    x=["Ortalama"]
                    + [explain.FEATURE_LABELS.get(f, f) for f in explanation["feature"]]
                    + ["Tahmin"],
                    y=[base_prob * 100] + impacts.tolist() + [0],
                    text=[f"%{base_prob * 100:.1f}"]
                    + [f"{i:+.1f}" for i in impacts]
                    + [f"%{prob * 100:.1f}"],
                    increasing={"marker": {"color": palette.BULL_MAIN}},
                    decreasing={"marker": {"color": palette.BEAR_MAIN}},
                    totals={"marker": {"color": palette.ACCENT_OCHRE}},
                )
            )
            low, high = min(levels.min(), base_prob * 100), max(levels.max(), base_prob * 100)
            fig_explain.update_layout(
                yaxis_title="Yükseliş Olasılığı (%)",
                yaxis_range=[low - 2, high + 2],
                showlegend=False,
                dragmode=False,
                xaxis=dict(fixedrange=True),
                yaxis=dict(fixedrange=True),
            )
            st.plotly_chart(fig_explain, width="stretch", config=PLOTLY_CONFIG)
            st.caption(
                "Ortalama: modelin hiçbir göstergeyi bilmeden verdiği olasılık. "
                "Her çubuk, ilgili göstergenin bugünkü değerinin olasılığı kaç puan "
                "artırdığını (yeşil) ya da azalttığını (kırmızı) gösterir."
            )

            st.write("Son günün teknik verileri:")
            st.dataframe(input_data[["rsi", "macd", "sma_10", "sma_50", "volatility"]])

            render_backtest(
                model,
                df_processed[["Date", "close"] + config.FEATURES],
                threshold=prob_high,
                cost=cost,
            )
