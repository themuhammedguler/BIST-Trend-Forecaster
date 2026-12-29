import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Legend,
  ReferenceLine,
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

interface PeerPayload {
  ticker: string;
  peer: string;
  peer_comparison: {
    company_a: {
      ticker: string;
      roe_pct: number;
      net_margin_pct: number;
      asset_turnover: number;
      equity_multiplier: number;
      z_score: number;
      zone: string;
    };
    company_b: {
      ticker: string;
      roe_pct: number;
      net_margin_pct: number;
      asset_turnover: number;
      equity_multiplier: number;
      z_score: number;
      zone: string;
    };
    quality_leader: string;
    analyst_rationale: string;
  };
}

export function PeerComparisonView({
  ticker,
  tickers
}: {
  ticker: string;
  tickers: TickerItem[];
}) {
  const { theme } = useTheme();
  const [peer, setPeer] = useState(ticker === "AKBNK" ? "GARAN" : "AKBNK");
  const [pctChartKey, setPctChartKey] = useState(0);
  const [zChartKey, setZChartKey] = useState(0);
  const [data, setData] = useState<PeerPayload | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (peer === ticker) {
      setPeer(ticker === "AKBNK" ? "GARAN" : "AKBNK");
    }
  }, [ticker, peer]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    apiGet<PeerPayload>(
      `/api/v1/ticker/${ticker}/fundamental?peer=${peer}&growth_rate=15&discount_rate=24`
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
  }, [ticker, peer]);

  if (!data) return <div className="card kpi-sub">Rakip kıyaslama matrisi yükleniyor...</div>;

  const compA = data.peer_comparison.company_a;
  const compB = data.peer_comparison.company_b;
  const peerRows = [compA, compB];

  const pctChartData = [
    { metric: "ROE (%)", [compA.ticker]: compA.roe_pct, [compB.ticker]: compB.roe_pct },
    { metric: "Net Kâr Marjı (%)", [compA.ticker]: compA.net_margin_pct, [compB.ticker]: compB.net_margin_pct }
  ];

  const zChartData = [
    { ticker: compA.ticker, z_score: compA.z_score, zone: compA.zone },
    { ticker: compB.ticker, z_score: compB.z_score, zone: compB.zone }
  ];
  const maxZ = Math.max(4.5, compA.z_score + 0.6, compB.z_score + 0.6);

  return (
    <div className={`stack ${loading ? "loading-dim" : ""}`} data-tour-id="fund-peer">
      <div className="grid-2" style={{ alignItems: "stretch" }}>
        <div className="card">
          <label htmlFor="peer-select" className="kpi-label field-label">
            KIYASLANACAK RAKİP HİSSE
          </label>
          <select
            id="peer-select"
            className="select-prominent"
            value={peer}
            onChange={(e) => setPeer(e.target.value)}
          >
            {tickers
              .filter((t) => t.code !== ticker)
              .map((t) => (
                <option key={t.code} value={t.code}>
                  {t.code} · {t.sector}
                </option>
              ))}
          </select>
        </div>

        <div className="leader-banner">
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span className="pill-badge pill-bull">KALİTE LİDERİ</span>
            <strong style={{ fontSize: "1.06rem", color: "var(--text-primary)" }}>
              {data.peer_comparison.quality_leader}
            </strong>
          </div>
          <div style={{ fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.55 }}>
            <HighlightedText text={data.peer_comparison.analyst_rationale} />
          </div>
        </div>
      </div>

      <div className="grid-2">
        <ChartCard
          title="Kârlılık Kıyaslaması (%)"
          subtitle="Özkaynak kârlılığı (ROE) ve Net Kâr Marjı"
          onReset={() => setPctChartKey((k) => k + 1)}
        >
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer key={pctChartKey}>
              <BarChart data={pctChartData} margin={{ top: 20, right: 12, left: 4, bottom: 4 }}>
                <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                <XAxis dataKey="metric" stroke={theme.colors.textSecondary} />
                <YAxis stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
                <Tooltip content={<CustomChartTooltip valueFormat="pct" />} cursor={RECHARTS_CURSOR_STYLE} />
                <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                <Bar dataKey={compA.ticker} fill={theme.colors.accentPrimary} radius={[5, 5, 0, 0]}>
                  <LabelList
                    dataKey={compA.ticker}
                    position="top"
                    formatter={(v: number) => `%${v.toFixed(1)}`}
                    style={{ fill: theme.colors.textSecondary, fontSize: 11, fontWeight: 700 }}
                  />
                </Bar>
                <Bar dataKey={compB.ticker} fill={theme.colors.accentSecondary} radius={[5, 5, 0, 0]}>
                  <LabelList
                    dataKey={compB.ticker}
                    position="top"
                    formatter={(v: number) => `%${v.toFixed(1)}`}
                    style={{ fill: theme.colors.textSecondary, fontSize: 11, fontWeight: 700 }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Altman Z-Skoru (Gerçek Değer)"
          subtitle="1.80 altı Stres Bölgesi · 2.90 üzeri Güvenli Bölge"
          onReset={() => setZChartKey((k) => k + 1)}
        >
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer key={zChartKey}>
              <BarChart data={zChartData} layout="vertical" margin={{ top: 14, right: 54, left: 10, bottom: 10 }}>
                <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" domain={[0, Number(maxZ.toFixed(1))]} stroke={theme.colors.textMuted} />
                <YAxis type="category" dataKey="ticker" width={72} stroke={theme.colors.textPrimary} tick={{ fontSize: 13, fontWeight: 700 }} />
                <ReferenceLine x={1.8} stroke={theme.colors.bear} strokeDasharray="4 4" />
                <ReferenceLine x={2.9} stroke={theme.colors.bull} strokeDasharray="4 4" />
                <Tooltip content={<CustomChartTooltip valueFormat="raw" />} cursor={RECHARTS_CURSOR_STYLE} />
                <Bar dataKey="z_score" name="Altman Z-Skoru" radius={[0, 6, 6, 0]} barSize={32}>
                  {zChartData.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={
                        entry.z_score >= 2.9
                          ? theme.colors.bull
                          : entry.z_score >= 1.8
                            ? theme.colors.warn
                            : theme.colors.bear
                      }
                    />
                  ))}
                  <LabelList
                    dataKey="z_score"
                    position="right"
                    formatter={(v: number) => v.toFixed(2)}
                    style={{ fill: theme.colors.textPrimary, fontSize: 12, fontWeight: 800 }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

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
  );
}
