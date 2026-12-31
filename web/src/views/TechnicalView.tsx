import { useEffect, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { apiGet } from "../api/client";
import {
  CandlestickChart,
  type CandlePoint,
  type ChartLevels,
  type LinePoint
} from "../components/charts/CandlestickChart";
import {
  ChartCard,
  CustomChartTooltip,
  RECHARTS_CURSOR_STYLE,
  RECHARTS_LEGEND_STYLE
} from "../components/charts/ThemedRecharts";
import { ComparisonTable } from "../components/data/ComparisonTable";
import { DirectionProbBar, type SignalDirection } from "../components/data/DirectionProbBar";
import { HighlightedText } from "../components/data/HighlightedText";
import { ShapImpactList } from "../components/data/ShapImpactList";
import { SignedMetric } from "../components/data/SignedMetric";
import { useTheme } from "../theme/ThemeContext";

interface AnalysisPayload {
  ticker: string;
  sector: string;
  as_of_date: string;
  session_badge: string;
  next_session: string;
  current_price: number;
  change_pct: number;
  live_quote: {
    last_price: number;
    change_pct: number;
    high: number;
    low: number;
    volume: number;
  } | null;
  signal_code: "UP" | "NEUTRAL" | "DOWN" | "SHOCK";
  signal_label: string;
  effective_probability_pct: number;
  shock_assessment: { is_shock: boolean; severity: string; reasons: string[]; guard_note: string };
  hybrid_decision: {
    verdict?: string;
    badge: string;
    composite_score: number;
    alignment: string;
    summary: string;
    technical_prob_pct: number;
    fundamental_score: number | null;
  };
  ensemble_votes: Record<string, number>;
  audit_snapshot: { completed_1d: number; hit_rate_1d_pct: number | null; avg_return_1d_pct: number | null };
  horizons: Array<{
    key: string;
    title: string;
    probability_pct: number;
    signal: number;
    label: string;
    corridor_min: number;
    corridor_max: number;
    corridor_pct: number;
  }>;
  confluence: { score: number; label: string; summary: string };
  chart: { candles: CandlePoint[]; sma50: LinePoint[]; sma200: LinePoint[]; levels: ChartLevels };
  shap: {
    base_prob_pct: number;
    final_prob_pct: number;
    summary: string;
    items: Array<{ feature: string; label: string; impact_pct: number }>;
  };
  indicators: {
    rsi: number;
    macd: number;
    sma_10: number;
    sma_50: number;
    sma_200: number;
    volatility: number;
  };
  backtest: {
    months: number;
    cutoff_date: string | null;
    curve: Array<{ date: string; strategy_pct: number; buy_hold_pct: number; ppf_pct: number; kelly_pct?: number }>;
    rows: Array<{
      name: string;
      total_return_pct: number;
      sharpe: number;
      max_drawdown_pct: number;
      win_rate_pct: number;
      profit_factor: number;
      cagr_pct: number;
      sortino: number;
    }>;
    ppf_return_pct: number;
    ppf_alpha_pct: number;
    exposure_pct: number;
    trades: number;
  };
}

const SHORT_MODEL_LABELS: Record<string, string> = {
  xgboost: "XGBoost",
  lightgbm: "LightGBM",
  catboost: "CatBoost"
};

export function TechnicalView({
  ticker,
  activeTab,
  onChangeTab
}: {
  ticker: string;
  activeTab: string;
  onChangeTab: (tab: string) => void;
}) {
  const { theme } = useTheme();
  const [confidence, setConfidence] = useState(0.53);
  const [debouncedConf, setDebouncedConf] = useState(0.53);
  const [useKelly, setUseKelly] = useState(false);
  const [data, setData] = useState<AnalysisPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [btKey, setBtKey] = useState(0);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedConf(confidence), 200);
    return () => window.clearTimeout(timer);
  }, [confidence]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    apiGet<AnalysisPayload>(
      `/api/v1/ticker/${ticker}/analysis?confidence=${debouncedConf.toFixed(2)}&live=true&use_kelly=${useKelly}`
    )
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [ticker, debouncedConf, useKelly]);

  if (loading && !data) {
    return <div className="card kpi-sub">Teknik analiz ve grafikler hazırlanıyor...</div>;
  }
  if (error) {
    return (
      <div className="card" style={{ borderColor: "var(--bear)", color: "var(--bear)" }}>
        {error}
      </div>
    );
  }
  if (!data) return null;

  const ind = data.indicators;
  const rsiTag =
    ind.rsi >= 70
      ? { text: "Aşırı Alım", cls: "pill-bear" }
      : ind.rsi <= 30
        ? { text: "Aşırı Satım", cls: "pill-bull" }
        : ind.rsi >= 50
          ? { text: "Pozitif", cls: "pill-bull" }
          : { text: "Zayıf", cls: "pill-warn" };

  const modelVotesList = Object.entries(data.ensemble_votes)
    .filter(([k]) => k in SHORT_MODEL_LABELS)
    .map(([k, v]) => ({ label: SHORT_MODEL_LABELS[k], pct: v }));

  return (
    <div className={`stack ${loading ? "loading-dim" : ""}`}>
      <section className="grid-3" data-tour-id="tech-hero">
        <div
          className="card"
          style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 12 }}
        >
          <div>
            <div className="kpi-label">{data.ticker} SON FİYAT</div>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", marginTop: 6 }}>
              <div className="kpi-value" style={{ margin: 0 }}>
                {data.current_price.toFixed(2)} TL
              </div>
              <SignedMetric value={data.change_pct} />
            </div>
          </div>
          <div
            style={{
              borderTop: "1px solid var(--border-subtle)",
              paddingTop: 10,
              fontSize: "0.86rem",
              color: "var(--text-primary)",
              fontVariantNumeric: "tabular-nums",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 8,
              flexWrap: "wrap"
            }}
          >
            {data.live_quote ? (
              <>
                <span style={{ color: "var(--text-secondary)", fontWeight: 500 }}>Gün içi aralık</span>
                <strong style={{ color: "var(--text-primary)", fontWeight: 700 }}>
                  {data.live_quote.low.toFixed(2)} — {data.live_quote.high.toFixed(2)} TL
                </strong>
              </>
            ) : (
              <>
                <span style={{ color: "var(--text-secondary)", fontWeight: 500 }}>Son seans tarihi</span>
                <strong style={{ color: "var(--text-primary)", fontWeight: 700 }}>{data.as_of_date}</strong>
              </>
            )}
          </div>
        </div>

        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <span className="kpi-label">1G MODEL SİNYALİ</span>
            <span className="pill-badge pill-neutral">{data.next_session}</span>
          </div>
          <DirectionProbBar
            probUpPct={data.effective_probability_pct}
            direction={data.signal_code}
          />
          <div className="kpi-sub" style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
            Güven Eşiği: %{Math.round(confidence * 100)}
          </div>
        </div>

        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <span className="kpi-label">TEKNİK + TEMEL HİBRİT KARAR</span>
            <span className="pill-badge pill-neutral">Skor {data.hybrid_decision.composite_score}/100</span>
          </div>
          <div
            style={{
              fontSize: "1.04rem",
              fontWeight: 800,
              margin: "8px 0 4px",
              color:
                data.hybrid_decision.verdict === "STRONG_BUY"
                  ? "var(--bull)"
                  : data.hybrid_decision.verdict === "STRONG_SELL"
                    ? "var(--bear)"
                    : data.hybrid_decision.verdict === "VALUE_DIP"
                      ? "var(--accent-primary)"
                      : "var(--text-primary)"
            }}
          >
            {data.hybrid_decision.badge}
          </div>
          {data.hybrid_decision.summary && (
            <div
              style={{
                fontSize: "0.78rem",
                color: "var(--text-secondary)",
                lineHeight: 1.4,
                marginBottom: 8
              }}
            >
              {data.hybrid_decision.summary}
            </div>
          )}
          <div
            style={{
              borderTop: "1px solid var(--border-subtle)",
              paddingTop: 8,
              marginTop: 6
            }}
          >
            <div
              style={{
                fontSize: "0.69rem",
                fontWeight: 700,
                color: "var(--text-muted)",
                letterSpacing: "0.04em",
                marginBottom: 4
              }}
            >
              3-MODEL YÜKSELİŞ OYU
            </div>
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 3,
                fontSize: "0.82rem",
                fontVariantNumeric: "tabular-nums"
              }}
            >
              {modelVotesList.map((m) => (
                <div
                  key={m.label}
                  style={{ display: "flex", justifyContent: "space-between", alignItems: "center", maxWidth: 165 }}
                >
                  <span style={{ color: "var(--text-secondary)", fontWeight: 600 }}>{m.label}</span>
                  <strong style={{ color: "var(--text-primary)" }}>%{m.pct.toFixed(0)}</strong>
                </div>
              ))}
            </div>
          </div>
          {data.audit_snapshot.completed_1d > 0 && data.audit_snapshot.hit_rate_1d_pct !== null && (
            <div className="kpi-sub" style={{ marginTop: 6, color: "var(--text-muted)" }}>
              1G Gerçekleşen İsabet: <strong>%{data.audit_snapshot.hit_rate_1d_pct}</strong> ({data.audit_snapshot.completed_1d} seans)
            </div>
          )}
        </div>
      </section>

      {data.shock_assessment.is_shock && (
        <div className="card" style={{ borderColor: "var(--bear)", background: "var(--bear-bg)" }}>
          <strong style={{ color: "var(--bear)" }}>
            Piyasa Şoku Koruma Kalkanı ({data.shock_assessment.severity})
          </strong>
          <div style={{ fontSize: "0.84rem", marginTop: 4 }}>
            <HighlightedText text={data.shock_assessment.guard_note} />
          </div>
        </div>
      )}

      <div data-tour-id="tech-candles">
        <CandlestickChart
          title={`${data.ticker} Fiyat, Hacim & Kırılım Seviyeleri`}
          candles={data.chart.candles}
          sma50={data.chart.sma50}
          sma200={data.chart.sma200}
          levels={data.chart.levels}
        />
      </div>

      <div className="tabs-bar">
        <button
          type="button"
          className={`tab-btn ${activeTab === "overview" ? "active" : ""}`}
          onClick={() => onChangeTab("overview")}
        >
          Çoklu Vade & Neden?
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "backtest" ? "active" : ""}`}
          onClick={() => onChangeTab("backtest")}
        >
          6A Backtest & PPF Alpha
        </button>
      </div>

      {activeTab === "overview" && (
        <div className="stack">
          <section className="stack" data-tour-id="tech-horizons">
            <div className="grid-3">
              {data.horizons.map((h) => {
                const dir: SignalDirection = h.signal === 1 ? "UP" : h.signal === -1 ? "DOWN" : "NEUTRAL";
                const pill = h.signal === 1 ? "pill-bull" : h.signal === -1 ? "pill-bear" : "pill-warn";
                return (
                  <div className="card" key={h.key}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span className="kpi-label">{h.title}</span>
                      <span className={`pill-badge ${pill}`}>{h.label}</span>
                    </div>
                    <DirectionProbBar probUpPct={h.probability_pct} direction={dir} compact />
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.76rem", color: "var(--text-muted)", paddingTop: 8, borderTop: "1px solid var(--border-subtle)" }}>
                      <span>%95 Fiyat Koridoru</span>
                      <span>±%{h.corridor_pct}</span>
                    </div>
                    <div style={{ fontSize: "0.85rem", fontWeight: 700, marginTop: 3, fontVariantNumeric: "tabular-nums" }}>
                      {h.corridor_min.toFixed(2)} — {h.corridor_max.toFixed(2)} TL
                    </div>
                  </div>
                );
              })}
            </div>

            <div
              className="card"
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 10
              }}
            >
              <div>
                <div style={{ fontWeight: 700, fontSize: "0.90rem" }}>
                  Vade Uyumu: <span style={{ color: "var(--accent-primary)" }}>{data.confluence.label}</span>
                </div>
                <div className="kpi-sub" style={{ marginTop: 2 }}>
                  <HighlightedText text={data.confluence.summary} />
                </div>
              </div>
              <SignedMetric value={data.confluence.score} suffix="" explanation="Uyum Skoru (-1…+1)" />
            </div>
          </section>

          <section className="card stack" data-tour-id="tech-shap">
            <ShapImpactList
              baseProbPct={data.shap.base_prob_pct}
              finalProbPct={data.shap.final_prob_pct}
              items={data.shap.items}
            />

            <div className="metric-strip">
              <div className="metric-strip-item">
                <span className="kpi-label">RSI (14)</span>
                <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: "1.14rem", fontVariantNumeric: "tabular-nums" }}>{ind.rsi.toFixed(1)}</strong>
                  <span className={`pill-badge ${rsiTag.cls}`}>{rsiTag.text}</span>
                </div>
              </div>
              <div className="metric-strip-item">
                <span className="kpi-label">MACD</span>
                <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: "1.14rem", fontVariantNumeric: "tabular-nums" }}>{ind.macd.toFixed(2)}</strong>
                  <span className={`pill-badge ${ind.macd >= 0 ? "pill-bull" : "pill-bear"}`}>
                    {ind.macd >= 0 ? "Pozitif" : "Negatif"}
                  </span>
                </div>
              </div>
              <div className="metric-strip-item">
                <span className="kpi-label">SMA 50 / SMA 200</span>
                <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: "1.06rem", fontVariantNumeric: "tabular-nums" }}>
                    {ind.sma_50.toFixed(2)} / {ind.sma_200.toFixed(2)} TL
                  </strong>
                  <span className={`pill-badge ${data.current_price >= ind.sma_200 ? "pill-bull" : "pill-bear"}`}>
                    {data.current_price >= ind.sma_200 ? "200G Üstü" : "200G Altı"}
                  </span>
                </div>
              </div>
            </div>
          </section>
        </div>
      )}

      {activeTab === "backtest" && (
        <ChartCard
          title="6 Aylık Strateji Kıyaslaması & PPF Alpha"
          subtitle={`Pozisyonda kalma: %${data.backtest.exposure_pct} · Toplam ${data.backtest.trades} işlem`}
          tourId="tech-backtest"
          onReset={() => setBtKey((k) => k + 1)}
          extra={
            <SignedMetric
              value={data.backtest.ppf_alpha_pct}
              explanation={
                data.backtest.ppf_alpha_pct >= 0
                  ? "PPF Alpha · Para piyasası fonunun üzerinde"
                  : "PPF Alpha · Para piyasası fonunun gerisinde"
              }
            />
          }
        >
          <div className="control-toolbar" style={{ marginBottom: 14 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <label htmlFor="conf-slider" style={{ fontSize: "0.80rem", fontWeight: 700 }}>
                Güven Eşiği: %{Math.round(confidence * 100)}
              </label>
              <input
                id="conf-slider"
                type="range"
                min={0.51}
                max={0.68}
                step={0.01}
                value={confidence}
                onChange={(e) => setConfidence(Number(e.target.value))}
              />
            </div>
            <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.80rem", fontWeight: 600, cursor: "pointer" }}>
              <input type="checkbox" checked={useKelly} onChange={(e) => setUseKelly(e.target.checked)} />
              Kelly Dinamik Boyutlandırma
            </label>
          </div>

          <div style={{ width: "100%", height: 300, marginBottom: 16 }}>
            <ResponsiveContainer key={btKey}>
              <ComposedChart data={data.backtest.curve} margin={{ top: 8, right: 14, left: 4, bottom: 4 }}>
                <defs>
                  <linearGradient id="btStrategyGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={theme.colors.accentSecondary} stopOpacity={0.32} />
                    <stop offset="95%" stopColor={theme.colors.accentSecondary} stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} minTickGap={26} />
                <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
                <ReferenceLine y={0} stroke={theme.colors.borderProminent} strokeDasharray="3 3" />
                <Tooltip content={<CustomChartTooltip valueFormat="signedPct" />} cursor={RECHARTS_CURSOR_STYLE} />
                <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                <Area type="monotone" dataKey="strategy_pct" name="Model Stratejisi" stroke={theme.colors.accentSecondary} fill="url(#btStrategyGrad)" strokeWidth={2.5} dot={false} />
                <Line type="monotone" dataKey="buy_hold_pct" name="Al ve Tut" stroke={theme.colors.textMuted} dot={false} strokeWidth={1.8} />
                <Line type="monotone" dataKey="ppf_pct" name="PPF (%42/yıl)" stroke={theme.colors.accentPrimary} strokeDasharray="5 4" dot={false} strokeWidth={1.9} />
                {useKelly && (
                  <Line type="monotone" dataKey="kelly_pct" name="Kelly Dinamik" stroke={theme.colors.bull} strokeDasharray="2 2" dot={false} strokeWidth={2} />
                )}
              </ComposedChart>
            </ResponsiveContainer>
          </div>

          <ComparisonTable
            rows={data.backtest.rows}
            columns={[
              { key: "name", label: "Strateji", render: (r) => r.name },
              {
                key: "ret",
                label: "Toplam Getiri",
                render: (r) => `%${r.total_return_pct.toFixed(2)}`,
                numericValue: (r) => r.total_return_pct,
                rule: { threshold: 0, higherIsBetter: true }
              },
              {
                key: "cagr",
                label: "CAGR",
                render: (r) => `%${r.cagr_pct.toFixed(1)}`,
                numericValue: (r) => r.cagr_pct,
                rule: { threshold: 0, higherIsBetter: true }
              },
              {
                key: "sharpe",
                label: "Sharpe",
                render: (r) => r.sharpe.toFixed(2),
                numericValue: (r) => r.sharpe,
                rule: { threshold: 0.5, higherIsBetter: true }
              },
              {
                key: "mdd",
                label: "Maks. Düşüş",
                render: (r) => `%${r.max_drawdown_pct.toFixed(2)}`,
                numericValue: (r) => Math.abs(r.max_drawdown_pct),
                rule: { threshold: 15, higherIsBetter: false }
              },
              {
                key: "wr",
                label: "Kazanma Oranı",
                render: (r) => `%${r.win_rate_pct.toFixed(1)}`,
                numericValue: (r) => r.win_rate_pct,
                rule: { threshold: 50, higherIsBetter: true }
              }
            ]}
          />
        </ChartCard>
      )}
    </div>
  );
}
