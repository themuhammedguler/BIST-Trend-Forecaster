import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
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
  formatPct,
  RECHARTS_CURSOR_STYLE,
  RECHARTS_LEGEND_STYLE,
  RECHARTS_TOOLTIP_STYLE
} from "../components/charts/ThemedRecharts";
import { ComparisonTable } from "../components/data/ComparisonTable";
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

const MODEL_VOTE_LABELS: Record<string, string> = {
  xgboost: "XGBoost",
  lightgbm: "LightGBM",
  catboost: "CatBoost",
  ensemble: "Topluluk"
};

export function TechnicalView({ ticker }: { ticker: string }) {
  const { theme } = useTheme();
  const [confidence, setConfidence] = useState(0.53);
  const [useKelly, setUseKelly] = useState(false);
  const [data, setData] = useState<AnalysisPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [shapKey, setShapKey] = useState(0);
  const [btKey, setBtKey] = useState(0);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    apiGet<AnalysisPayload>(
      `/api/v1/ticker/${ticker}/analysis?confidence=${confidence.toFixed(2)}&live=true&use_kelly=${useKelly}`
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
  }, [ticker, confidence, useKelly]);

  if (loading && !data) {
    return <div className="card">Teknik analiz ve grafikler hazırlanıyor...</div>;
  }
  if (error) {
    return <div className="card" style={{ borderColor: "var(--bear)", color: "var(--bear)" }}>{error}</div>;
  }
  if (!data) return null;

  const sigColor =
    data.signal_code === "UP"
      ? "var(--bull)"
      : data.signal_code === "DOWN"
        ? "var(--bear)"
        : "var(--warn)";
  const sigPill =
    data.signal_code === "UP"
      ? "pill-bull"
      : data.signal_code === "DOWN"
        ? "pill-bear"
        : "pill-warn";

  const ind = data.indicators;
  const rsiTag =
    ind.rsi >= 70
      ? { text: "Aşırı Alım", cls: "pill-bear" }
      : ind.rsi <= 30
        ? { text: "Aşırı Satım", cls: "pill-bull" }
        : ind.rsi >= 50
          ? { text: "Pozitif İvme", cls: "pill-bull" }
          : { text: "Zayıf İvme", cls: "pill-warn" };

  return (
    <div className="stack">
      <section className="grid-4" data-tour-id="tech-hero">
        <div className="card">
          <div className="kpi-label">{data.ticker} SON FİYAT</div>
          <div className="kpi-value">{data.current_price.toFixed(2)} TL</div>
          <SignedMetric
            value={data.change_pct}
            explanation={
              data.live_quote
                ? `Gün içi: ${data.live_quote.low.toFixed(2)} — ${data.live_quote.high.toFixed(2)} TL`
                : `Tarih: ${data.as_of_date}`
            }
          />
        </div>

        <div className="card" style={{ borderTop: `3px solid ${sigColor}` }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <span className="kpi-label">MODEL SİNYALİ</span>
            <span className={`pill-badge ${sigPill}`}>{data.next_session}</span>
          </div>
          <div style={{ fontSize: "1.08rem", fontWeight: 800, color: sigColor, margin: "8px 0 6px" }}>
            {data.signal_label}
          </div>
          <div className="progress-track" style={{ marginBottom: 6 }}>
            <div
              className="progress-fill"
              style={{ width: `${Math.min(100, Math.max(4, data.effective_probability_pct))}%`, background: sigColor }}
            />
          </div>
          <div className="kpi-sub">
            Yükseliş İhtimali: <strong>%{data.effective_probability_pct.toFixed(1)}</strong> · Eşik: %{Math.round(confidence * 100)}
          </div>
        </div>

        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <span className="kpi-label">HİBRİT KARAR</span>
            <span className="pill-badge pill-neutral">{data.hybrid_decision.alignment}</span>
          </div>
          <div style={{ fontSize: "1.02rem", fontWeight: 800, margin: "8px 0 6px" }}>
            {data.hybrid_decision.badge}
          </div>
          <div className="progress-track" style={{ marginBottom: 6 }}>
            <div
              className="progress-fill"
              style={{
                width: `${Math.min(100, Math.max(4, data.hybrid_decision.composite_score))}%`,
                background: "var(--accent-primary)"
              }}
            />
          </div>
          <div className="kpi-sub">Kompozit Skor: <strong>{data.hybrid_decision.composite_score}/100</strong></div>
        </div>

        <div className="card">
          <div className="kpi-label" style={{ marginBottom: 6 }}>3-MODEL TOPLULUK & 1G SİCİL</div>
          <div className="stack" style={{ gap: 5 }}>
            {Object.entries(data.ensemble_votes).map(([k, v]) => (
              <div key={k} style={{ display: "grid", gridTemplateColumns: "68px 1fr 44px", alignItems: "center", gap: 6, fontSize: "0.75rem" }}>
                <span style={{ color: "var(--text-secondary)", fontWeight: k === "ensemble" ? 800 : 600 }}>
                  {MODEL_VOTE_LABELS[k] ?? k}
                </span>
                <div className="progress-track" style={{ height: 5 }}>
                  <div
                    className="progress-fill"
                    style={{
                      width: `${Math.min(100, Math.max(4, v))}%`,
                      background: k === "ensemble" ? "var(--accent-primary)" : "var(--accent-secondary)"
                    }}
                  />
                </div>
                <strong style={{ textAlign: "right" }}>%{v.toFixed(1)}</strong>
              </div>
            ))}
          </div>
          {data.audit_snapshot.completed_1d > 0 && data.audit_snapshot.hit_rate_1d_pct !== null && (
            <div className="kpi-sub" style={{ marginTop: 6 }}>
              1G İsabet: <strong>%{data.audit_snapshot.hit_rate_1d_pct}</strong> ({data.audit_snapshot.completed_1d} seans)
            </div>
          )}
        </div>
      </section>

      {data.shock_assessment.is_shock && (
        <div className="card" style={{ borderColor: "var(--bear)", background: "var(--bear-bg)" }}>
          <strong style={{ color: "var(--bear)" }}>
            Piyasa Şoku Koruma Kalkanı ({data.shock_assessment.severity})
          </strong>
          <div style={{ fontSize: "0.84rem", marginTop: 4 }}>{data.shock_assessment.guard_note}</div>
        </div>
      )}

      <section className="stack" data-tour-id="tech-horizons">
        <div className="grid-3">
          {data.horizons.map((h) => {
            const c = h.signal === 1 ? "var(--bull)" : h.signal === -1 ? "var(--bear)" : "var(--warn)";
            const pill = h.signal === 1 ? "pill-bull" : h.signal === -1 ? "pill-bear" : "pill-warn";
            return (
              <div className="card" key={h.key} style={{ borderTop: `3px solid ${c}` }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="kpi-label">{h.title}</span>
                  <span className={`pill-badge ${pill}`}>{h.label}</span>
                </div>
                <div className="kpi-value" style={{ fontSize: "1.38rem" }}>%{h.probability_pct.toFixed(1)}</div>
                <div className="progress-track" style={{ marginBottom: 10 }}>
                  <div className="progress-fill" style={{ width: `${Math.min(100, Math.max(4, h.probability_pct))}%`, background: c }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.77rem", color: "var(--text-secondary)" }}>
                  <span>%95 Fiyat Koridoru</span>
                  <strong>±%{h.corridor_pct}</strong>
                </div>
                <div style={{ fontSize: "0.86rem", fontWeight: 700, marginTop: 3 }}>
                  {h.corridor_min.toFixed(2)} TL — {h.corridor_max.toFixed(2)} TL
                </div>
              </div>
            );
          })}
        </div>

        <div
          className="card"
          style={{
            borderLeft: `4px solid ${data.confluence.score > 0.2 ? "var(--bull)" : data.confluence.score < -0.2 ? "var(--bear)" : "var(--warn)"}`,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: 10
          }}
        >
          <div>
            <div style={{ fontWeight: 800, fontSize: "0.90rem" }}>
              Vade Konsensüsü: <span style={{ color: "var(--accent-primary)" }}>{data.confluence.label}</span>
            </div>
            <div className="kpi-sub" style={{ marginTop: 2 }}>{data.confluence.summary}</div>
          </div>
          <SignedMetric value={data.confluence.score} suffix="" explanation="Uyum Skoru (-1 ile +1)" />
        </div>
      </section>

      <div data-tour-id="tech-candles">
        <CandlestickChart
          title={`${data.ticker} Fiyat, Hacim & Kırılım Seviyeleri`}
          candles={data.chart.candles}
          sma50={data.chart.sma50}
          sma200={data.chart.sma200}
          levels={data.chart.levels}
        />
      </div>

      <section className="stack" data-tour-id="tech-shap">
        <ChartCard
          title="Model Neden Bu Kararı Verdi? (Top-8 TreeSHAP)"
          subtitle={data.shap.summary}
          onReset={() => setShapKey((k) => k + 1)}
          extra={
            <span className="pill-badge pill-neutral">
              Baz %{data.shap.base_prob_pct} → Tahmin %{data.shap.final_prob_pct}
            </span>
          }
        >
          <div style={{ width: "100%", height: 290 }}>
            <ResponsiveContainer key={shapKey}>
              <BarChart data={data.shap.items} layout="vertical" margin={{ left: 16, right: 24, top: 6, bottom: 6 }}>
                <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" stroke={theme.colors.textMuted} tickFormatter={(v) => formatPct(v)} />
                <YAxis type="category" dataKey="label" width={155} stroke={theme.colors.textSecondary} tick={{ fontSize: 12 }} />
                <ReferenceLine x={0} stroke={theme.colors.borderProminent} strokeWidth={1.5} />
                <Tooltip
                  contentStyle={RECHARTS_TOOLTIP_STYLE}
                  cursor={RECHARTS_CURSOR_STYLE}
                  formatter={(val: number) => [`${val > 0 ? "+" : ""}${val.toFixed(2)} puan`, "Olasılık Etkisi"]}
                />
                <Bar dataKey="impact_pct" name="Olasılık Etkisi" radius={[0, 5, 5, 0]}>
                  {data.shap.items.map((entry, i) => (
                    <Cell key={i} fill={entry.impact_pct >= 0 ? theme.colors.bull : theme.colors.bear} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <div className="grid-3">
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="kpi-label">RSI (14)</span>
              <span className={`pill-badge ${rsiTag.cls}`}>{rsiTag.text}</span>
            </div>
            <div className="kpi-value" style={{ fontSize: "1.25rem" }}>{ind.rsi.toFixed(1)}</div>
          </div>
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="kpi-label">MACD</span>
              <span className={`pill-badge ${ind.macd >= 0 ? "pill-bull" : "pill-bear"}`}>
                {ind.macd >= 0 ? "Pozitif" : "Negatif"}
              </span>
            </div>
            <div className="kpi-value" style={{ fontSize: "1.25rem" }}>{ind.macd.toFixed(2)}</div>
          </div>
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="kpi-label">SMA 50 / SMA 200</span>
              <span className={`pill-badge ${data.current_price >= ind.sma_200 ? "pill-bull" : "pill-bear"}`}>
                {data.current_price >= ind.sma_200 ? "200G Üstü" : "200G Altı"}
              </span>
            </div>
            <div className="kpi-value" style={{ fontSize: "1.15rem" }}>
              {ind.sma_50.toFixed(2)} / {ind.sma_200.toFixed(2)} TL
            </div>
          </div>
        </div>
      </section>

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
        <div className="control-toolbar" style={{ marginBottom: 12 }}>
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

        <div style={{ width: "100%", height: 290, marginBottom: 14 }}>
          <ResponsiveContainer key={btKey}>
            <LineChart data={data.backtest.curve} margin={{ top: 8, right: 14, left: 4, bottom: 4 }}>
              <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
              <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} minTickGap={26} />
              <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
              <ReferenceLine y={0} stroke={theme.colors.borderProminent} strokeDasharray="3 3" />
              <Tooltip
                contentStyle={RECHARTS_TOOLTIP_STYLE}
                cursor={RECHARTS_CURSOR_STYLE}
                formatter={(val: number, name: string) => [`%${val.toFixed(2)}`, name]}
              />
              <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
              <Line type="monotone" dataKey="strategy_pct" name="Model Stratejisi" stroke={theme.colors.accentSecondary} dot={false} strokeWidth={2.4} />
              <Line type="monotone" dataKey="buy_hold_pct" name="Al ve Tut" stroke={theme.colors.textMuted} dot={false} strokeWidth={1.8} />
              <Line type="monotone" dataKey="ppf_pct" name="PPF (%42/yıl)" stroke={theme.colors.accentPrimary} strokeDasharray="5 4" dot={false} strokeWidth={1.9} />
              {useKelly && (
                <Line type="monotone" dataKey="kelly_pct" name="Kelly Dinamik" stroke={theme.colors.bull} strokeDasharray="2 2" dot={false} strokeWidth={2} />
              )}
            </LineChart>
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
    </div>
  );
}
