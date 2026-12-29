import { useCallback, useEffect, useState } from "react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { apiPost } from "../api/client";
import {
  ChartCard,
  CustomChartTooltip,
  formatTL,
  RECHARTS_CURSOR_STYLE,
  RECHARTS_LEGEND_STYLE
} from "../components/charts/ThemedRecharts";
import { ComparisonTable } from "../components/data/ComparisonTable";
import { HighlightedText } from "../components/data/HighlightedText";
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
  win_rate_pct: number;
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
    sortino: number;
    max_drawdown_pct: number;
    avg_positions: number;
    curve: Array<{ date: string; strategy_pct: number; equal_weight_pct: number; xu100_pct?: number }>;
  };
  threshold_sweep: Array<Record<string, unknown>>;
  calibration: {
    brier: number;
    ece: number;
    curve: Array<{ mean_predicted: number; observed_rate: number; count: number }>;
  } | null;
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

  // Paper Trading state
  const [paperPreset, setPaperPreset] = useState("balanced");
  const [capital, setCapital] = useState(100000);
  const [paperThr, setPaperThr] = useState(0.53);
  const [ppfRate, setPpfRate] = useState(0.42);
  const [months, setMonths] = useState(6);
  const [paperData, setPaperData] = useState<PaperPayload | null>(null);
  const [paperKey, setPaperKey] = useState(0);

  // Macro Shock state
  const [macroPreset, setMacroPreset] = useState("base");
  const [usdShock, setUsdShock] = useState(10);
  const [rateShock, setRateShock] = useState(250);
  const [oilShock, setOilShock] = useState(15);
  const [macroData, setMacroData] = useState<MacroPayload | null>(null);
  const [macroKey, setMacroKey] = useState(0);

  // Walk-Forward + Calibration state
  const [wfThr, setWfThr] = useState(0.54);
  const [topK, setTopK] = useState(5);
  const [wfData, setWfData] = useState<WalkForwardPayload | null>(null);
  const [wfLoading, setWfLoading] = useState(false);
  const [wfKey, setWfKey] = useState(0);
  const [calKey, setCalKey] = useState(0);

  const applyPaperPreset = (key: string) => {
    setPaperPreset(key);
    const p = PAPER_PRESETS[key];
    if (p) {
      setCapital(p.capital);
      setPaperThr(p.threshold);
      setMonths(p.months);
      setPpfRate(p.ppfRate);
    }
  };

  const applyMacroPreset = (key: string) => {
    setMacroPreset(key);
    const m = MACRO_PRESETS[key];
    if (m) {
      setUsdShock(m.usd);
      setRateShock(m.rate);
      setOilShock(m.oil);
    }
  };

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(() => {
      apiPost<PaperPayload>("/api/v1/simulation/paper-trading", {
        ticker,
        initial_capital: capital,
        threshold: paperThr,
        cost_pct: 0.1,
        months,
        ppf_annual_rate: ppfRate
      }).then((res) => {
        if (active) setPaperData(res);
      });
    }, 250);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [ticker, capital, paperThr, months, ppfRate]);

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(() => {
      apiPost<MacroPayload>("/api/v1/simulation/macro-shock", {
        ticker,
        usd_change_pct: usdShock,
        rate_change_bps: rateShock,
        oil_change_pct: oilShock
      }).then((res) => {
        if (active) setMacroData(res);
      });
    }, 250);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [ticker, usdShock, rateShock, oilShock]);

  const runWalkForward = useCallback(() => {
    setWfLoading(true);
    apiPost<WalkForwardPayload>("/api/v1/simulation/walk-forward", {
      ticker,
      threshold: wfThr,
      top_k: topK,
      cost_bps: 10
    })
      .then(setWfData)
      .finally(() => setWfLoading(false));
  }, [ticker, wfThr, topK]);

  useEffect(() => {
    if ((activeTab === "walkforward" || activeTab === "calibration") && !wfData && !wfLoading) {
      runWalkForward();
    }
  }, [activeTab, wfData, wfLoading, runWalkForward]);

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
        <button type="button" className={`tab-btn ${activeTab === "calibration" ? "active" : ""}`} onClick={() => onChangeTab("calibration")}>
          Eşik & Kalibrasyon
        </button>
      </div>

      {activeTab === "paper" && (
        <section className="stack" data-tour-id="sim-paper">
          <div className="card grid-4" style={{ alignItems: "end" }}>
            <div>
              <label className="kpi-label">HAZIR ŞABLON</label>
              <select className="select-prominent" value={paperPreset} onChange={(e) => applyPaperPreset(e.target.value)}>
                {Object.entries(PAPER_PRESETS).map(([k, v]) => (
                  <option key={k} value={k}>{v.label}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="kpi-label">SERMAYE (TL)</label>
              <input
                type="number"
                className="select-prominent"
                min={10000}
                step={10000}
                value={capital}
                onChange={(e) => setCapital(Math.max(1000, Number(e.target.value)))}
              />
            </div>
            <div>
              <label className="kpi-label">GÜVEN EŞİĞİ: %{Math.round(paperThr * 100)}</label>
              <input type="range" min={0.5} max={0.65} step={0.01} value={paperThr} onChange={(e) => setPaperThr(Number(e.target.value))} style={{ width: "100%" }} />
            </div>
            <div>
              <label className="kpi-label">PPF YILLIK FAİZ: %{Math.round(ppfRate * 100)}</label>
              <input type="range" min={0.1} max={0.65} step={0.01} value={ppfRate} onChange={(e) => setPpfRate(Number(e.target.value))} style={{ width: "100%" }} />
            </div>
          </div>

          {paperData && (
            <>
              <div className="grid-4">
                <div className="card">
                  <div className="kpi-label">PORTFÖY SON DEĞERİ</div>
                  <div className="kpi-value" style={{ fontSize: "1.3rem" }}>
                    {Math.round(paperData.final_value).toLocaleString("tr-TR")} TL
                  </div>
                  <SignedMetric value={paperData.total_return_pct} explanation="Model net getirisi" />
                </div>
                <div className="card">
                  <div className="kpi-label">PPF ALPHA</div>
                  <div style={{ margin: "10px 0" }}>
                    <SignedMetric
                      value={paperData.ppf_alpha_pct}
                      explanation={
                        paperData.ppf_alpha_pct >= 0
                          ? `PPF (+%${paperData.ppf_return_pct}) üzerinde`
                          : `PPF (+%${paperData.ppf_return_pct}) gerisinde`
                      }
                    />
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">AL-TUT FARKI</div>
                  <div style={{ margin: "10px 0" }}>
                    <SignedMetric value={paperData.alpha_pct} explanation={`Al-Tut: %${paperData.buy_hold_return_pct.toFixed(1)}`} />
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">İŞLEM & RİSK</div>
                  <div className="kpi-value" style={{ fontSize: "1.2rem" }}>%{paperData.win_rate_pct} İsabet</div>
                  <div className="kpi-sub">{paperData.trades_count} işlem · Maks. Düşüş %{paperData.max_drawdown_pct}</div>
                </div>
              </div>

              <ChartCard title="Sanal Portföy Büyüme Eğrisi (TL)" onReset={() => setPaperKey((k) => k + 1)}>
                <div style={{ width: "100%", height: 310 }}>
                  <ResponsiveContainer key={paperKey}>
                    <ComposedChart data={paperData.timeline} margin={{ top: 8, right: 16, left: 8, bottom: 4 }}>
                      <defs>
                        <linearGradient id="paperGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor={theme.colors.bull} stopOpacity={0.32} />
                          <stop offset="95%" stopColor={theme.colors.bull} stopOpacity={0.02} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                      <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} minTickGap={24} />
                      <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => formatTL(v)} />
                      <Tooltip content={<CustomChartTooltip valueFormat="tl" />} cursor={RECHARTS_CURSOR_STYLE} />
                      <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                      <Area type="monotone" dataKey="portfolio_value" name="Model Portföyü" stroke={theme.colors.bull} fill="url(#paperGrad)" dot={false} strokeWidth={2.5} />
                      <Line type="monotone" dataKey="buy_hold_value" name="Al ve Tut" stroke={theme.colors.textMuted} dot={false} strokeWidth={1.8} />
                      <Line type="monotone" dataKey="ppf_value" name={`PPF (%${Math.round(ppfRate * 100)}/yıl)`} stroke={theme.colors.accentPrimary} strokeDasharray="5 4" dot={false} strokeWidth={1.9} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>
            </>
          )}
        </section>
      )}

      {activeTab === "macro" && (
        <section className="stack" data-tour-id="sim-macro">
          <div className="card grid-4" style={{ alignItems: "end" }}>
            <div>
              <label className="kpi-label">HAZIR ŞOK SENARYOSU</label>
              <select className="select-prominent" value={macroPreset} onChange={(e) => applyMacroPreset(e.target.value)}>
                {Object.entries(MACRO_PRESETS).map(([k, v]) => (
                  <option key={k} value={k}>{v.label}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="kpi-label">USD/TRY: {usdShock >= 0 ? "+" : ""}{usdShock}%</label>
              <input type="range" min={-20} max={40} step={5} value={usdShock} onChange={(e) => setUsdShock(Number(e.target.value))} style={{ width: "100%" }} />
            </div>
            <div>
              <label className="kpi-label">FAİZ: {rateShock >= 0 ? "+" : ""}{rateShock} bps</label>
              <input type="range" min={-500} max={750} step={50} value={rateShock} onChange={(e) => setRateShock(Number(e.target.value))} style={{ width: "100%" }} />
            </div>
            <div>
              <label className="kpi-label">BRENT PETROL: {oilShock >= 0 ? "+" : ""}{oilShock}%</label>
              <input type="range" min={-30} max={50} step={5} value={oilShock} onChange={(e) => setOilShock(Number(e.target.value))} style={{ width: "100%" }} />
            </div>
          </div>

          {macroData && (
            <>
              <ChartCard
                title={`${ticker} Makro Şok Duyarlılığı (${macroData.sector})`}
                subtitle={macroData.verdict}
                onReset={() => setMacroKey((k) => k + 1)}
                extra={<SignedMetric value={macroData.total_impact_pct} explanation={macroData.resilience_badge} />}
              >
                <div style={{ width: "100%", height: 245 }}>
                  <ResponsiveContainer key={macroKey}>
                    <BarChart data={macroData.tornado} layout="vertical" margin={{ left: 24, right: 56 }}>
                      <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" horizontal={false} />
                      <XAxis type="number" stroke={theme.colors.textMuted} tickFormatter={(v) => `${v > 0 ? "+" : ""}${v}%`} />
                      <YAxis type="category" dataKey="factor" width={180} stroke={theme.colors.textSecondary} tick={{ fontSize: 12 }} />
                      <ReferenceLine x={0} stroke={theme.colors.borderProminent} strokeWidth={1.5} />
                      <Tooltip content={<CustomChartTooltip valueFormat="signedPct" />} cursor={RECHARTS_CURSOR_STYLE} />
                      <Bar dataKey="impact_pct" name="Net Kâr Etkisi" radius={[0, 5, 5, 0]}>
                        {macroData.tornado.map((entry, idx) => (
                          <Cell key={idx} fill={entry.impact_pct >= 0 ? theme.colors.bull : theme.colors.bear} />
                        ))}
                        <LabelList
                          dataKey="impact_pct"
                          position="right"
                          formatter={(v: number) => `${v > 0 ? "+" : ""}${v.toFixed(1)}%`}
                          style={{ fill: theme.colors.textSecondary, fontSize: 11, fontWeight: 700 }}
                        />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>

              <div className="grid-3">
                {macroData.tornado.map((item) => (
                  <div className="card" key={item.factor}>
                    <div className="kpi-label">{item.factor}</div>
                    <div style={{ margin: "8px 0" }}>
                      <SignedMetric value={item.impact_pct} />
                    </div>
                    <div className="kpi-sub"><HighlightedText text={item.driver} /></div>
                  </div>
                ))}
              </div>
            </>
          )}
        </section>
      )}

      {activeTab === "walkforward" && (
        <section className="stack" data-tour-id="sim-wf">
          <div className="card grid-3" style={{ alignItems: "end" }}>
            <div>
              <label className="kpi-label">GİRİŞ EŞİĞİ: %{Math.round(wfThr * 100)}</label>
              <input type="range" min={0.5} max={0.62} step={0.01} value={wfThr} onChange={(e) => setWfThr(Number(e.target.value))} style={{ width: "100%" }} />
            </div>
            <div>
              <label className="kpi-label">GÜNLÜK TOP-K HİSSE: {topK}</label>
              <input type="range" min={2} max={10} step={1} value={topK} onChange={(e) => setTopK(Number(e.target.value))} style={{ width: "100%" }} />
            </div>
            <button type="button" className="btn btn-primary" onClick={runWalkForward} disabled={wfLoading}>
              {wfLoading ? "Hesaplanıyor..." : "Walk-Forward Yeniden Hesapla"}
            </button>
          </div>

          {wfData && (
            <>
              <div className="grid-4">
                <div className="card">
                  <div className="kpi-label">AI TOP-{topK} NET GETİRİ</div>
                  <div style={{ marginTop: 8 }}>
                    <SignedMetric value={wfData.portfolio.strategy_return_pct} explanation="Komisyon sonrası" />
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">BIST 100 EA FARKI</div>
                  <div style={{ marginTop: 8 }}>
                    <SignedMetric
                      value={wfData.portfolio.strategy_return_pct - wfData.portfolio.equal_weight_return_pct}
                      explanation={`BIST 100 EA: %${wfData.portfolio.equal_weight_return_pct}`}
                    />
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">SHARPE / SORTINO</div>
                  <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                    {wfData.portfolio.sharpe.toFixed(2)} / {wfData.portfolio.sortino.toFixed(2)}
                  </div>
                </div>
                <div className="card">
                  <div className="kpi-label">MAKS. DÜŞÜŞ</div>
                  <div className="kpi-value" style={{ fontSize: "1.2rem", color: "var(--bear)" }}>
                    %{wfData.portfolio.max_drawdown_pct.toFixed(2)}
                  </div>
                  <div className="kpi-sub">Ort. {wfData.portfolio.avg_positions} hisse</div>
                </div>
              </div>

              <ChartCard title="Walk-Forward Kümülatif Net Getiri (%)" onReset={() => setWfKey((k) => k + 1)}>
                <div style={{ width: "100%", height: 310 }}>
                  <ResponsiveContainer key={wfKey}>
                    <ComposedChart data={wfData.portfolio.curve}>
                      <defs>
                        <linearGradient id="wfGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor={theme.colors.bull} stopOpacity={0.30} />
                          <stop offset="95%" stopColor={theme.colors.bull} stopOpacity={0.02} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                      <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} minTickGap={24} />
                      <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
                      <ReferenceLine y={0} stroke={theme.colors.borderProminent} strokeDasharray="3 3" />
                      <Tooltip content={<CustomChartTooltip valueFormat="signedPct" />} cursor={RECHARTS_CURSOR_STYLE} />
                      <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                      <Area type="monotone" dataKey="strategy_pct" name={`AI Top-${topK} (Net)`} stroke={theme.colors.bull} fill="url(#wfGrad)" dot={false} strokeWidth={2.5} />
                      <Line type="monotone" dataKey="equal_weight_pct" name="BIST 100 Eşit Ağırlık" stroke={theme.colors.textMuted} dot={false} strokeWidth={1.8} />
                      <Line type="monotone" dataKey="xu100_pct" name="XU100 Al-Tut" stroke={theme.colors.accentPrimary} strokeDasharray="5 4" dot={false} strokeWidth={1.8} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>
            </>
          )}
        </section>
      )}

      {activeTab === "calibration" && (
        <section className="stack" data-tour-id="sim-cal">
          {wfLoading && !wfData && <div className="card">Eşik taraması ve kalibrasyon hesaplanıyor...</div>}
          {wfData && (
            <>
              {wfData.calibration && (
                <ChartCard
                  title="Olasılık Kalibrasyonu (Reliability Curve)"
                  subtitle="Modelin ürettiği olasılıkların gerçekleşen yükseliş oranıyla uyumu"
                  onReset={() => setCalKey((k) => k + 1)}
                  extra={
                    <span className="pill-badge pill-neutral">
                      Brier: <strong>{wfData.calibration.brier}</strong> · ECE: <strong>{wfData.calibration.ece}</strong>
                    </span>
                  }
                >
                  <div style={{ width: "100%", height: 250 }}>
                    <ResponsiveContainer key={calKey}>
                      <LineChart
                        data={wfData.calibration.curve.map((pt) => ({
                          ...pt,
                          ideal_rate: pt.mean_predicted
                        }))}
                      >
                        <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                        <XAxis dataKey="mean_predicted" stroke={theme.colors.textMuted} tickFormatter={(v) => `%${(v * 100).toFixed(0)}`} />
                        <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => `%${(v * 100).toFixed(0)}`} />
                        <Tooltip
                          content={<CustomChartTooltip valueFormat="ratioPct" />}
                          cursor={RECHARTS_CURSOR_STYLE}
                        />
                        <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                        <Line type="monotone" dataKey="ideal_rate" name="İdeal Kalibrasyon" stroke={theme.colors.textMuted} strokeDasharray="4 4" dot={false} strokeWidth={1.6} />
                        <Line type="monotone" dataKey="observed_rate" name="Gerçekleşen Oran" stroke={theme.colors.accentPrimary} strokeWidth={2.4} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </ChartCard>
              )}

              {wfData.threshold_sweep.length > 0 && (
                <div className="card">
                  <h3 className="card-title" style={{ marginBottom: 10 }}>Güven Eşiği Hassasiyet Taraması</h3>
                  <ComparisonTable
                    rows={wfData.threshold_sweep}
                    columns={[
                      { key: "e", label: "Eşik", render: (r) => String(r["Eşik"] ?? "") },
                      {
                        key: "g",
                        label: "Toplam Getiri (%)",
                        render: (r) => `%${Number(r["Toplam Getiri (%)"] ?? 0).toFixed(2)}`,
                        numericValue: (r) => Number(r["Toplam Getiri (%)"] ?? 0),
                        rule: { threshold: 0, higherIsBetter: true }
                      },
                      {
                        key: "s",
                        label: "Sharpe",
                        render: (r) => Number(r["Sharpe"] ?? 0).toFixed(2),
                        numericValue: (r) => Number(r["Sharpe"] ?? 0),
                        rule: { threshold: 0.5, higherIsBetter: true }
                      },
                      { key: "p", label: "Pozisyon Oranı (%)", render: (r) => `%${Number(r["Pozisyon Oranı (%)"] ?? 0).toFixed(1)}` }
                    ]}
                  />
                </div>
              )}
            </>
          )}
        </section>
      )}
    </div>
  );
}
