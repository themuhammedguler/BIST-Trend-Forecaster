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
import { apiPost } from "../api/client";
import { ChartCard, RECHARTS_CURSOR_STYLE, RECHARTS_TOOLTIP_STYLE } from "../components/charts/ThemedRecharts";
import { SignedMetric } from "../components/data/SignedMetric";
import { useTheme } from "../theme/ThemeContext";

const PAPER_PRESETS: Record<string, { label: string; capital: number; threshold: number; costPct: number; months: number; ppfRate: number }> = {
  balanced: { label: "Dengeli (100.000 TL · %53 Eşik · 6 Ay)", capital: 100000, threshold: 0.53, costPct: 0.1, months: 6, ppfRate: 0.42 },
  selective: { label: "Seçici (250.000 TL · %58 Eşik · 12 Ay)", capital: 250000, threshold: 0.58, costPct: 0.1, months: 12, ppfRate: 0.42 },
  aggressive: { label: "Agresif (50.000 TL · %51 Eşik · 6 Ay)", capital: 50000, threshold: 0.51, costPct: 0.1, months: 6, ppfRate: 0.42 }
};

const MACRO_PRESETS: Record<string, { label: string; usd: number; rate: number; oil: number }> = {
  base: { label: "Baz Stres (+%10 Kur · +250 bps Faiz · +%15 Petrol)", usd: 10, rate: 250, oil: 15 },
  fx_shock: { label: "Kur Şoku (+%20 USD/TRY · +100 bps Faiz · +%5 Petrol)", usd: 20, rate: 100, oil: 5 },
  rate_hike: { label: "Sert Faiz Artışı (+%5 Kur · +500 bps Faiz · %0 Petrol)", usd: 5, rate: 500, oil: 0 },
  oil_crisis: { label: "Petrol Krizi (+%10 Kur · +150 bps Faiz · +%30 Brent)", usd: 10, rate: 150, oil: 30 },
  stagflation: { label: "Stagflasyon (+%15 Kur · +300 bps Faiz · +%20 Petrol)", usd: 15, rate: 300, oil: 20 }
};

interface PaperPayload {
  final_value: number;
  total_return_pct: number;
  buy_hold_return_pct: number;
  alpha_pct: number;
  ppf_final_value: number;
  ppf_return_pct: number;
  ppf_alpha_pct: number;
  max_drawdown_pct: number;
  trades_count: number;
  timeline: Array<{ date: string; portfolio_value: number; buy_hold_value: number; ppf_value: number }>;
}

interface MacroPayload {
  sector: string;
  total_impact_pct: number;
  resilience_badge: string;
  verdict: string;
  tornado: Array<{ factor: string; impact_pct: number; driver: string }>;
}

interface WalkForwardPayload {
  portfolio: {
    strategy_return_pct: number;
    equal_weight_return_pct: number;
    xu100_return_pct: number | null;
    sharpe: number;
    max_drawdown_pct: number;
    curve: Array<{ date: string; strategy_pct: number; equal_weight_pct: number; xu100_pct?: number }>;
  };
}

export function SimulationHubView({
  ticker,
  activeTab,
  onChangeTab
}: {
  ticker: string;
  activeTab: string;
  onChangeTab: (tab: string) => void;
}) {
  const { theme } = useTheme();
  const [paperPreset, setPaperPreset] = useState("balanced");
  const [paperData, setPaperData] = useState<PaperPayload | null>(null);
  const [paperKey, setPaperKey] = useState(0);

  const [macroPreset, setMacroPreset] = useState("base");
  const [macroData, setMacroData] = useState<MacroPayload | null>(null);
  const [macroKey, setMacroKey] = useState(0);

  const [wfData, setWfData] = useState<WalkForwardPayload | null>(null);
  const [wfLoading, setWfLoading] = useState(false);
  const [wfKey, setWfKey] = useState(0);

  useEffect(() => {
    const p = PAPER_PRESETS[paperPreset];
    apiPost<PaperPayload>("/api/v1/simulation/paper-trading", {
      ticker,
      initial_capital: p.capital,
      threshold: p.threshold,
      cost_pct: p.costPct,
      months: p.months,
      ppf_annual_rate: p.ppfRate
    }).then(setPaperData);
  }, [ticker, paperPreset]);

  useEffect(() => {
    const m = MACRO_PRESETS[macroPreset];
    apiPost<MacroPayload>("/api/v1/simulation/macro-shock", {
      ticker,
      usd_change_pct: m.usd,
      rate_change_bps: m.rate,
      oil_change_pct: m.oil
    }).then(setMacroData);
  }, [ticker, macroPreset]);

  const runWalkForward = () => {
    setWfLoading(true);
    apiPost<WalkForwardPayload>("/api/v1/simulation/walk-forward", {
      ticker,
      threshold: 0.54,
      top_k: 5,
      cost_bps: 10
    })
      .then(setWfData)
      .finally(() => setWfLoading(false));
  };

  return (
    <div className="stack">
      <div className="tabs-bar">
        <button type="button" className={`tab-btn ${activeTab === "paper" ? "active" : ""}`} onClick={() => onChangeTab("paper")}>
          Sanal Portföy & PPF Alpha
        </button>
        <button type="button" className={`tab-btn ${activeTab === "macro" ? "active" : ""}`} onClick={() => onChangeTab("macro")}>
          Makro Şok (Tornado)
        </button>
        <button type="button" className={`tab-btn ${activeTab === "walkforward" ? "active" : ""}`} onClick={() => onChangeTab("walkforward")}>
          BIST 100 Walk-Forward
        </button>
      </div>

      {activeTab === "paper" && (
        <section className="stack" data-tour-id="sim-paper">
          <div className="card" style={{ maxWidth: 460 }}>
            <label style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>
              HAZIR STRATEJİ ŞABLONU
            </label>
            <select className="select-prominent" value={paperPreset} onChange={(e) => setPaperPreset(e.target.value)}>
              {Object.entries(PAPER_PRESETS).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.label}
                </option>
              ))}
            </select>
          </div>

          {paperData && (
            <>
              <div className="grid-3">
                <div className="card">
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>PORTFÖY SON DEĞERİ</div>
                  <div style={{ fontSize: "1.35rem", fontWeight: 800, margin: "6px 0" }}>
                    {Math.round(paperData.final_value).toLocaleString("tr-TR")} TL
                  </div>
                  <SignedMetric value={paperData.total_return_pct} explanation="Model net getirisi" />
                </div>
                <div className="card">
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>PPF ALPHA (PARA PİYASASI FONU)</div>
                  <div style={{ margin: "10px 0" }}>
                    <SignedMetric
                      value={paperData.ppf_alpha_pct}
                      explanation={
                        paperData.ppf_alpha_pct >= 0
                          ? `PPF (+%${paperData.ppf_return_pct}) üzerinde net alpha`
                          : `PPF (+%${paperData.ppf_return_pct}) gerisinde`
                      }
                    />
                  </div>
                </div>
                <div className="card">
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>AL-TUT FARKI (ALPHA)</div>
                  <div style={{ margin: "10px 0" }}>
                    <SignedMetric
                      value={paperData.alpha_pct}
                      explanation={`Al-Tut: %${paperData.buy_hold_return_pct.toFixed(1)} · ${paperData.trades_count} işlem`}
                    />
                  </div>
                </div>
              </div>

              <ChartCard title="Sanal Portföy Büyüme Eğrisi (TL)" onReset={() => setPaperKey((k) => k + 1)}>
                <div style={{ width: "100%", height: 290 }}>
                  <ResponsiveContainer key={paperKey}>
                    <LineChart data={paperData.timeline}>
                      <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                      <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} minTickGap={24} />
                      <YAxis stroke={theme.colors.textMuted} />
                      <Tooltip contentStyle={RECHARTS_TOOLTIP_STYLE} cursor={RECHARTS_CURSOR_STYLE} />
                      <Line type="monotone" dataKey="portfolio_value" name="Model Portföyü (TL)" stroke={theme.colors.bull} dot={false} strokeWidth={2.3} />
                      <Line type="monotone" dataKey="buy_hold_value" name="Al ve Tut (TL)" stroke={theme.colors.textMuted} dot={false} strokeWidth={1.8} />
                      <Line type="monotone" dataKey="ppf_value" name="PPF (%42/yıl)" stroke={theme.colors.accentPrimary} strokeDasharray="4 4" dot={false} strokeWidth={1.8} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>
            </>
          )}
        </section>
      )}

      {activeTab === "macro" && (
        <section className="stack" data-tour-id="sim-macro">
          <div className="card" style={{ maxWidth: 520 }}>
            <label style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>
              MAKROEKONOMİK ŞOK SENARYOSU
            </label>
            <select className="select-prominent" value={macroPreset} onChange={(e) => setMacroPreset(e.target.value)}>
              {Object.entries(MACRO_PRESETS).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.label}
                </option>
              ))}
            </select>
          </div>

          {macroData && (
            <ChartCard
              title={`${ticker} Makro Şok Duyarlılığı (${macroData.sector})`}
              onReset={() => setMacroKey((k) => k + 1)}
              extra={
                <SignedMetric
                  value={macroData.total_impact_pct}
                  explanation={macroData.resilience_badge}
                />
              }
            >
              <div style={{ fontSize: "0.84rem", color: "var(--text-secondary)", marginBottom: 10 }}>
                {macroData.verdict}
              </div>
              <div style={{ width: "100%", height: 240 }}>
                <ResponsiveContainer key={macroKey}>
                  <BarChart data={macroData.tornado} layout="vertical" margin={{ left: 30, right: 20 }}>
                    <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                    <XAxis type="number" stroke={theme.colors.textMuted} tickFormatter={(v) => `${v > 0 ? "+" : ""}${v}%`} />
                    <YAxis type="category" dataKey="factor" width={175} stroke={theme.colors.textSecondary} tick={{ fontSize: 12 }} />
                    <Tooltip contentStyle={RECHARTS_TOOLTIP_STYLE} cursor={RECHARTS_CURSOR_STYLE} />
                    <Bar dataKey="impact_pct" name="Net Kâr Etkisi (%)" radius={[0, 4, 4, 0]}>
                      {macroData.tornado.map((entry, idx) => (
                        <Cell key={idx} fill={entry.impact_pct >= 0 ? theme.colors.bull : theme.colors.bear} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          )}
        </section>
      )}

      {activeTab === "walkforward" && (
        <section className="stack" data-tour-id="sim-wf">
          <div className="card" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
            <strong>BIST 100 Örneklem Dışı Top-5 Portföy Backtesti</strong>
            <button type="button" className="btn btn-primary" onClick={runWalkForward} disabled={wfLoading}>
              {wfLoading ? "Hesaplanıyor..." : "Walk-Forward Backtesti Çalıştır"}
            </button>
          </div>
          {wfData && (
            <ChartCard
              title="Walk-Forward Kümülatif Net Getiri (%)"
              onReset={() => setWfKey((k) => k + 1)}
              extra={
                <SignedMetric
                  value={wfData.portfolio.strategy_return_pct - wfData.portfolio.equal_weight_return_pct}
                  explanation={`BIST 100 EA (%${wfData.portfolio.equal_weight_return_pct}) farkı`}
                />
              }
            >
              <div style={{ width: "100%", height: 290 }}>
                <ResponsiveContainer key={wfKey}>
                  <LineChart data={wfData.portfolio.curve}>
                    <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                    <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} minTickGap={24} />
                    <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
                    <Tooltip contentStyle={RECHARTS_TOOLTIP_STYLE} cursor={RECHARTS_CURSOR_STYLE} />
                    <Line type="monotone" dataKey="strategy_pct" name="AI Top-5 (Net %)" stroke={theme.colors.bull} dot={false} strokeWidth={2.3} />
                    <Line type="monotone" dataKey="equal_weight_pct" name="BIST 100 Eşit Ağırlık (%)" stroke={theme.colors.textMuted} dot={false} strokeWidth={1.8} />
                    <Line type="monotone" dataKey="xu100_pct" name="XU100 (%)" stroke={theme.colors.accentPrimary} strokeDasharray="4 4" dot={false} strokeWidth={1.8} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          )}
        </section>
      )}
    </div>
  );
}
