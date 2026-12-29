import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { apiGet } from "../api/client";
import { CandlestickChart, type CandlePoint, type ChartLevels, type LinePoint } from "../components/charts/CandlestickChart";
import { ChartCard, RECHARTS_CURSOR_STYLE, RECHARTS_TOOLTIP_STYLE } from "../components/charts/ThemedRecharts";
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
  backtest: {
    months: number;
    curve: Array<{ date: string; strategy_pct: number; buy_hold_pct: number; ppf_pct: number; kelly_pct?: number }>;
    rows: Array<{
      name: string;
      total_return_pct: number;
      sharpe: number;
      max_drawdown_pct: number;
      win_rate_pct: number;
      profit_factor: number;
    }>;
    ppf_return_pct: number;
    ppf_alpha_pct: number;
    exposure_pct: number;
    trades: number;
  };
}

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
    return <div className="card">Veriler yükleniyor...</div>;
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

  return (
    <div className="stack">
      <section className="grid-3" data-tour-id="tech-hero">
        <div className="card">
          <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", fontWeight: 700 }}>
            {data.ticker} SON FİYAT
          </div>
          <div style={{ fontSize: "1.6rem", fontWeight: 800, margin: "6px 0" }}>
            {data.current_price.toFixed(2)} TL
          </div>
          <SignedMetric
            value={data.change_pct}
            explanation={data.change_pct >= 0 ? "Günlük pozitif seyir" : "Günlük negatif baskı"}
          />
        </div>

        <div className="card" style={{ borderTop: `3px solid ${sigColor}` }}>
          <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", fontWeight: 700 }}>
            MODEL SİNYALİ · {data.next_session}
          </div>
          <div style={{ fontSize: "1.2rem", fontWeight: 800, color: sigColor, margin: "8px 0" }}>
            {data.signal_label}
          </div>
          <div style={{ fontSize: "0.80rem", color: "var(--text-secondary)" }}>
            Yükseliş Olasılığı: <strong>%{data.effective_probability_pct.toFixed(1)}</strong>
          </div>
        </div>

        <div className="card">
          <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", fontWeight: 700 }}>
            HİBRİT KARAR ({data.hybrid_decision.alignment})
          </div>
          <div style={{ fontSize: "1.08rem", fontWeight: 800, margin: "6px 0" }}>
            {data.hybrid_decision.badge}
          </div>
          <div style={{ fontSize: "0.80rem", color: "var(--text-secondary)" }}>
            Kompozit Skor: <strong>{data.hybrid_decision.composite_score}/100</strong>
          </div>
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

      <div className="card" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 14 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <label htmlFor="conf-slider" style={{ fontSize: "0.82rem", fontWeight: 700 }}>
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
        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.82rem", cursor: "pointer" }}>
          <input type="checkbox" checked={useKelly} onChange={(e) => setUseKelly(e.target.checked)} />
          Kelly Dinamik Backtest
        </label>
        {Object.keys(data.ensemble_votes).length > 0 && (
          <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
            <strong>Topluluk:</strong>{" "}
            {Object.entries(data.ensemble_votes)
              .map(([k, v]) => `${k.toUpperCase()} %${v}`)
              .join(" · ")}
          </div>
        )}
      </div>

      <section className="stack" data-tour-id="tech-horizons">
        <div className="grid-3">
          {data.horizons.map((h) => {
            const c = h.signal === 1 ? "var(--bull)" : h.signal === -1 ? "var(--bear)" : "var(--warn)";
            return (
              <div className="card" key={h.key} style={{ borderTop: `3px solid ${c}` }}>
                <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 700 }}>{h.title}</div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", margin: "8px 0" }}>
                  <span style={{ fontSize: "1.4rem", fontWeight: 800 }}>%{h.probability_pct.toFixed(1)}</span>
                  <span style={{ fontSize: "0.78rem", fontWeight: 700, color: c }}>{h.label}</span>
                </div>
                <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                  %95 Koridor: <strong>{h.corridor_min.toFixed(2)} — {h.corridor_max.toFixed(2)} TL</strong> (±%{h.corridor_pct})
                </div>
              </div>
            );
          })}
        </div>
      </section>

      <div data-tour-id="tech-candles">
        <CandlestickChart
          title={`${data.ticker} Fiyat & Kırılım Seviyeleri`}
          candles={data.chart.candles}
          sma50={data.chart.sma50}
          sma200={data.chart.sma200}
          levels={data.chart.levels}
        />
      </div>

      <ChartCard
        title="Model Neden Bu Kararı Verdi? (Top-8 TreeSHAP)"
        tourId="tech-shap"
        onReset={() => setShapKey((k) => k + 1)}
      >
        <div style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginBottom: 10 }}>
          {data.shap.summary}
        </div>
        <div style={{ width: "100%", height: 280 }}>
          <ResponsiveContainer key={shapKey}>
            <BarChart data={data.shap.items} layout="vertical" margin={{ left: 20, right: 20 }}>
              <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
              <XAxis type="number" stroke={theme.colors.textMuted} tickFormatter={(v) => `${v > 0 ? "+" : ""}${v}%`} />
              <YAxis type="category" dataKey="label" width={145} stroke={theme.colors.textSecondary} tick={{ fontSize: 12 }} />
              <Tooltip
                contentStyle={RECHARTS_TOOLTIP_STYLE}
                cursor={RECHARTS_CURSOR_STYLE}
                formatter={(val: number) => [`${val > 0 ? "+" : ""}${val.toFixed(2)} puan`, "Etki"]}
              />
              <Bar dataKey="impact_pct" radius={[0, 4, 4, 0]}>
                {data.shap.items.map((entry, i) => (
                  <Cell key={i} fill={entry.impact_pct >= 0 ? theme.colors.bull : theme.colors.bear} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

      <ChartCard
        title={`6 Aylık Strateji Kıyaslaması & PPF Alpha`}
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
        <div style={{ width: "100%", height: 270, marginBottom: 14 }}>
          <ResponsiveContainer key={btKey}>
            <LineChart data={data.backtest.curve}>
              <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
              <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} minTickGap={24} />
              <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
              <Tooltip contentStyle={RECHARTS_TOOLTIP_STYLE} cursor={RECHARTS_CURSOR_STYLE} />
              <Line type="monotone" dataKey="strategy_pct" name="Model Stratejisi (%)" stroke={theme.colors.accentSecondary} dot={false} strokeWidth={2.2} />
              <Line type="monotone" dataKey="buy_hold_pct" name="Al ve Tut (%)" stroke={theme.colors.textMuted} dot={false} strokeWidth={1.8} />
              <Line type="monotone" dataKey="ppf_pct" name="PPF (%42/yıl)" stroke={theme.colors.accentPrimary} strokeDasharray="4 4" dot={false} strokeWidth={1.8} />
              {useKelly && (
                <Line type="monotone" dataKey="kelly_pct" name="Kelly Dinamik (%)" stroke={theme.colors.bull} strokeDasharray="2 2" dot={false} strokeWidth={2} />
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
