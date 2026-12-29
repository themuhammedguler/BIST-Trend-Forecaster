import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { apiGet } from "../api/client";
import {
  ChartCard,
  CustomChartTooltip,
  RECHARTS_CURSOR_STYLE,
  RECHARTS_LEGEND_STYLE
} from "../components/charts/ThemedRecharts";
import { ComparisonTable } from "../components/data/ComparisonTable";
import { HighlightedText } from "../components/data/HighlightedText";
import type { TickerItem } from "../components/layout/AppShell";
import { useTheme } from "../theme/ThemeContext";

interface FundamentalPayload {
  ticker: string;
  peer: string;
  quant: {
    dupont: { roe_pct: number; net_profit_margin_pct: number; asset_turnover: number; equity_multiplier: number; driver: string };
    altman_z: { z_score: number; zone: string; interpretation: string };
    dcf_valuation: { estimated_fair_value_million_tl: number };
    dividend_safety: { yield_pct: number; dividend_safety_score: number; category: string };
  };
  report: {
    company_name: string;
    report_date: string;
    badge: string;
    summary: string;
    pe_ratio: number | null;
    pb_ratio: number | null;
    net_profit_margin_trend: string;
    debt_to_equity: string;
    catalysts: string[];
    risk_factors: string[];
  } | null;
  peer_comparison: {
    company_a: { ticker: string; roe_pct: number; net_margin_pct: number; asset_turnover: number; equity_multiplier: number; z_score: number; zone: string };
    company_b: { ticker: string; roe_pct: number; net_margin_pct: number; asset_turnover: number; equity_multiplier: number; z_score: number; zone: string };
    quality_leader: string;
    analyst_rationale: string;
  };
}

export function FundamentalView({
  ticker,
  tickers,
  activeTab,
  onChangeTab
}: {
  ticker: string;
  tickers: TickerItem[];
  activeTab: string;
  onChangeTab: (tab: string) => void;
}) {
  const { theme } = useTheme();
  const [peer, setPeer] = useState(ticker === "AKBNK" ? "GARAN" : "AKBNK");
  const [growthRate, setGrowthRate] = useState(15);
  const [discountRate, setDiscountRate] = useState(24);
  const [debouncedDcf, setDebouncedDcf] = useState({ g: 15, d: 24 });
  const [peerChartKey, setPeerChartKey] = useState(0);
  const [data, setData] = useState<FundamentalPayload | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (peer === ticker) {
      setPeer(ticker === "AKBNK" ? "GARAN" : "AKBNK");
    }
  }, [ticker, peer]);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedDcf({ g: growthRate, d: discountRate }), 250);
    return () => window.clearTimeout(timer);
  }, [growthRate, discountRate]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    apiGet<FundamentalPayload>(
      `/api/v1/ticker/${ticker}/fundamental?peer=${peer}&growth_rate=${debouncedDcf.g}&discount_rate=${debouncedDcf.d}`
    )
      .then((res) => {
        if (active) setData(res);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [ticker, peer, debouncedDcf]);

  if (!data) return <div className="card kpi-sub">Kantitatif karne yükleniyor...</div>;

  const { dupont, altman_z, dcf_valuation, dividend_safety } = data.quant;
  const compA = data.peer_comparison.company_a;
  const compB = data.peer_comparison.company_b;
  const peerRows = [compA, compB];
  const peerChartData = [
    { metric: "ROE (%)", [compA.ticker]: compA.roe_pct, [compB.ticker]: compB.roe_pct },
    { metric: "Net Marj (%)", [compA.ticker]: compA.net_margin_pct, [compB.ticker]: compB.net_margin_pct },
    { metric: "Altman Z (×5)", [compA.ticker]: Number((compA.z_score * 5).toFixed(1)), [compB.ticker]: Number((compB.z_score * 5).toFixed(1)) }
  ];

  const zPill =
    altman_z.z_score >= 2.9 ? "pill-bull" : altman_z.z_score >= 1.8 ? "pill-warn" : "pill-bear";

  return (
    <div className={`stack ${loading ? "loading-dim" : ""}`}>
      <div className="tabs-bar">
        <button type="button" className={`tab-btn ${activeTab === "quant" ? "active" : ""}`} onClick={() => onChangeTab("quant")}>
          Kantitatif Karne & Bilanço
        </button>
        <button type="button" className={`tab-btn ${activeTab === "peer" ? "active" : ""}`} onClick={() => onChangeTab("peer")}>
          Rakip Kıyaslama Matrisi
        </button>
      </div>

      {activeTab === "quant" && (
        <div className="stack" data-tour-id="fund-quant">
          <section className="grid-4">
            <div className="card">
              <div className="kpi-label">ÖZKAYNAK KÂRLILIĞI (ROE)</div>
              <div className="kpi-value" style={{ color: "var(--bull)" }}>%{dupont.roe_pct.toFixed(1)}</div>
              <div className="kpi-sub">{dupont.driver}</div>
            </div>
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span className="kpi-label">ALTMAN Z-SKORU</span>
                <span className={`pill-badge ${zPill}`}>{altman_z.z_score >= 2.9 ? "Güvenli" : altman_z.z_score >= 1.8 ? "Gri" : "Stres"}</span>
              </div>
              <div className="kpi-value">{altman_z.z_score.toFixed(2)}</div>
              <div className="kpi-sub">{altman_z.zone}</div>
            </div>
            <div className="card">
              <div className="kpi-label">DCF ADİL DEĞER</div>
              <div className="kpi-value" style={{ fontSize: "1.28rem", color: "var(--accent-primary)" }}>
                {Math.round(dcf_valuation.estimated_fair_value_million_tl).toLocaleString("tr-TR")} M TL
              </div>
              <div className="kpi-sub">Büyüme %{growthRate} · İskonto %{discountRate}</div>
            </div>
            <div className="card">
              <div className="kpi-label">TEMETTÜ GÜVENLİĞİ</div>
              <div className="kpi-value">{dividend_safety.dividend_safety_score}/100</div>
              <div className="kpi-sub">Verim: %{dividend_safety.yield_pct}</div>
            </div>
          </section>

          <section className="grid-2">
            <div className="card stack" style={{ gap: 10 }}>
              <h3 className="card-title">DuPont 3-Aşamalı Kârlılık Ayrıştırması</h3>
              <div style={{ fontSize: "0.84rem", display: "grid", gap: 10 }}>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <span>Net Kâr Marjı</span>
                    <strong>%{dupont.net_profit_margin_pct.toFixed(1)}</strong>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.min(100, Math.max(4, dupont.net_profit_margin_pct * 2.5))}%`, background: "var(--bull)" }} />
                  </div>
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <span>Aktif Devir Hızı</span>
                    <strong>{dupont.asset_turnover.toFixed(2)}x</strong>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.min(100, dupont.asset_turnover * 45)}%`, background: "var(--accent-secondary)" }} />
                  </div>
                </div>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <span>Finansal Kaldıraç</span>
                    <strong>{dupont.equity_multiplier.toFixed(2)}x</strong>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.min(100, dupont.equity_multiplier * 10)}%`, background: "var(--accent-primary)" }} />
                  </div>
                </div>
              </div>
              <div className="kpi-sub">
                <HighlightedText text={altman_z.interpretation} />
              </div>
            </div>

            <div className="card stack" style={{ gap: 12 }}>
              <h3 className="card-title">İnteraktif DCF Değerleme Simülatörü</h3>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem", marginBottom: 4 }}>
                  <span>Yıllık Nakit Akışı Büyümesi</span>
                  <strong>%{growthRate}</strong>
                </div>
                <input type="range" min={5} max={40} step={1} value={growthRate} onChange={(e) => setGrowthRate(Number(e.target.value))} style={{ width: "100%" }} />
              </div>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem", marginBottom: 4 }}>
                  <span>İskonto Oranı (WACC)</span>
                  <strong>%{discountRate}</strong>
                </div>
                <input type="range" min={12} max={45} step={1} value={discountRate} onChange={(e) => setDiscountRate(Number(e.target.value))} style={{ width: "100%" }} />
              </div>
              <div className="kpi-sub">
                Tahmini Adil Şirket Değeri:{" "}
                <strong style={{ color: "var(--accent-primary)" }}>
                  {Math.round(dcf_valuation.estimated_fair_value_million_tl).toLocaleString("tr-TR")} Milyon TL
                </strong>
              </div>
            </div>
          </section>

          {data.report && (
            <section className="card stack" style={{ gap: 12 }}>
              <div className="card-header" style={{ marginBottom: 0 }}>
                <h3 className="card-title">Bilanço & Temel Görünüm Özeti</h3>
                <span className="pill-badge pill-neutral">{data.report.badge}</span>
              </div>
              <div className="kpi-sub" style={{ fontSize: "0.86rem", lineHeight: 1.65 }}>
                <HighlightedText text={data.report.summary} />
              </div>
              <div className="metric-strip">
                <div className="metric-strip-item">
                  <span className="kpi-label">F/K</span>
                  <strong style={{ fontSize: "1.12rem", fontVariantNumeric: "tabular-nums" }}>{data.report.pe_ratio?.toFixed(2) ?? "—"}</strong>
                </div>
                <div className="metric-strip-item">
                  <span className="kpi-label">PD/DD</span>
                  <strong style={{ fontSize: "1.12rem", fontVariantNumeric: "tabular-nums" }}>{data.report.pb_ratio?.toFixed(2) ?? "—"}</strong>
                </div>
                <div className="metric-strip-item">
                  <span className="kpi-label">MARJ TRENDİ</span>
                  <strong style={{ fontSize: "1.02rem" }}>{data.report.net_profit_margin_trend}</strong>
                </div>
                <div className="metric-strip-item">
                  <span className="kpi-label">BORÇLULUK</span>
                  <strong style={{ fontSize: "1.02rem" }}>{data.report.debt_to_equity}</strong>
                </div>
              </div>
            </section>
          )}
        </div>
      )}

      {activeTab === "peer" && (
        <div className="stack" data-tour-id="fund-peer">
          <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "end", flexWrap: "wrap", gap: 14 }}>
            <div style={{ minWidth: 260, flex: "0 1 340px" }}>
              <label className="kpi-label">KIYASLANACAK RAKİP HİSSE</label>
              <select className="select-prominent" value={peer} onChange={(e) => setPeer(e.target.value)}>
                {tickers
                  .filter((t) => t.code !== ticker)
                  .map((t) => (
                    <option key={t.code} value={t.code}>
                      {t.code} · {t.sector}
                    </option>
                  ))}
              </select>
            </div>
            <div style={{ flex: 1, minWidth: 240, fontSize: "0.85rem", color: "var(--text-secondary)", lineHeight: 1.55 }}>
              <strong>Kalite Lideri: {data.peer_comparison.quality_leader}</strong> —{" "}
              <HighlightedText text={data.peer_comparison.analyst_rationale} />
            </div>
          </div>

          <ChartCard title={`${compA.ticker} vs ${compB.ticker} Görsel Kıyaslama`} onReset={() => setPeerChartKey((k) => k + 1)}>
            <div style={{ width: "100%", height: 255 }}>
              <ResponsiveContainer key={peerChartKey}>
                <BarChart data={peerChartData} margin={{ top: 18, right: 12, left: 4, bottom: 4 }}>
                  <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                  <XAxis dataKey="metric" stroke={theme.colors.textSecondary} />
                  <YAxis stroke={theme.colors.textMuted} />
                  <Tooltip content={<CustomChartTooltip valueFormat="raw" />} cursor={RECHARTS_CURSOR_STYLE} />
                  <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                  <Bar dataKey={compA.ticker} fill={theme.colors.accentPrimary} radius={[5, 5, 0, 0]}>
                    <LabelList dataKey={compA.ticker} position="top" formatter={(v: number) => v.toFixed(1)} style={{ fill: theme.colors.textSecondary, fontSize: 11, fontWeight: 700 }} />
                  </Bar>
                  <Bar dataKey={compB.ticker} fill={theme.colors.accentSecondary} radius={[5, 5, 0, 0]}>
                    <LabelList dataKey={compB.ticker} position="top" formatter={(v: number) => v.toFixed(1)} style={{ fill: theme.colors.textSecondary, fontSize: 11, fontWeight: 700 }} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </ChartCard>

          <div className="card">
            <ComparisonTable
              rows={peerRows}
              columns={[
                { key: "ticker", label: "Hisse", render: (r) => r.ticker },
                {
                  key: "roe",
                  label: "ROE (%)",
                  render: (r) => `%${r.roe_pct.toFixed(1)}`,
                  numericValue: (r) => r.roe_pct,
                  rule: { threshold: 12, higherIsBetter: true }
                },
                {
                  key: "npm",
                  label: "Net Marj (%)",
                  render: (r) => `%${r.net_margin_pct.toFixed(1)}`,
                  numericValue: (r) => r.net_margin_pct,
                  rule: { threshold: 8, higherIsBetter: true }
                },
                {
                  key: "at",
                  label: "Aktif Devir",
                  render: (r) => `${r.asset_turnover.toFixed(2)}x`,
                  numericValue: (r) => r.asset_turnover,
                  rule: { threshold: 0.4, higherIsBetter: true }
                },
                {
                  key: "lev",
                  label: "Kaldıraç",
                  render: (r) => `${r.equity_multiplier.toFixed(2)}x`
                },
                {
                  key: "z",
                  label: "Altman Z",
                  render: (r) => r.z_score.toFixed(2),
                  numericValue: (r) => r.z_score,
                  rule: { threshold: 1.8, higherIsBetter: true }
                },
                { key: "zone", label: "Risk Bölgesi", render: (r) => r.zone }
              ]}
            />
          </div>
        </div>
      )}
    </div>
  );
}
