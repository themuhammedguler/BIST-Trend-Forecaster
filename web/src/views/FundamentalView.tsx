import { useEffect, useState } from "react";
import { apiGet } from "../api/client";
import { ComparisonTable } from "../components/data/ComparisonTable";
import type { TickerItem } from "../components/layout/AppShell";

interface FundamentalPayload {
  ticker: string;
  peer: string;
  quant: {
    dupont: { roe_pct: number; net_profit_margin_pct: number; asset_turnover: number; equity_multiplier: number; driver: string };
    altman_z: { z_score: number; zone: string; interpretation: string };
    dcf_valuation: { estimated_fair_value_million_tl: number };
    dividend_safety: { yield_pct: number; dividend_safety_score: number; category: string };
  };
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
  const [peer, setPeer] = useState(ticker === "AKBNK" ? "GARAN" : "AKBNK");
  const [data, setData] = useState<FundamentalPayload | null>(null);

  useEffect(() => {
    apiGet<FundamentalPayload>(`/api/v1/ticker/${ticker}/fundamental?peer=${peer}`).then(setData);
  }, [ticker, peer]);

  if (!data) return <div className="card">Kantitatif karne yükleniyor...</div>;

  const { dupont, altman_z, dcf_valuation, dividend_safety } = data.quant;
  const peerRows = [data.peer_comparison.company_a, data.peer_comparison.company_b];

  return (
    <div className="stack">
      <div className="tabs-bar">
        <button
          type="button"
          className={`tab-btn ${activeTab === "quant" ? "active" : ""}`}
          onClick={() => onChangeTab("quant")}
        >
          Kantitatif Karne
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "peer" ? "active" : ""}`}
          onClick={() => onChangeTab("peer")}
        >
          Rakip Kıyaslama Matrisi
        </button>
      </div>

      {activeTab === "quant" && (
        <section className="grid-4" data-tour-id="fund-quant">
          <div className="card">
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>ÖZKAYNAK KÂRLILIĞI (ROE)</div>
            <div style={{ fontSize: "1.45rem", fontWeight: 800, color: "var(--bull)", margin: "6px 0" }}>
              %{dupont.roe_pct.toFixed(1)}
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
              Net Marj: %{dupont.net_profit_margin_pct.toFixed(1)} · Devir: {dupont.asset_turnover}x
            </div>
          </div>

          <div className="card">
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>ALTMAN Z-SKORU</div>
            <div style={{ fontSize: "1.45rem", fontWeight: 800, margin: "6px 0" }}>{altman_z.z_score.toFixed(2)}</div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>{altman_z.zone}</div>
          </div>

          <div className="card">
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>DCF ADİL DEĞER</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, color: "var(--accent-primary)", margin: "6px 0" }}>
              {Math.round(dcf_valuation.estimated_fair_value_million_tl).toLocaleString("tr-TR")} M TL
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>5Y İndirgenmiş Nakit Akımı</div>
          </div>

          <div className="card">
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>TEMETTÜ GÜVENLİĞİ</div>
            <div style={{ fontSize: "1.45rem", fontWeight: 800, margin: "6px 0" }}>
              {dividend_safety.dividend_safety_score}/100
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>Verim: %{dividend_safety.yield_pct}</div>
          </div>
        </section>
      )}

      {activeTab === "peer" && (
        <section className="card stack" data-tour-id="fund-peer">
          <div style={{ maxWidth: 320 }}>
            <label style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>
              KIYASLANACAK RAKİP HİSSE
            </label>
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

          <div style={{ fontSize: "0.86rem", color: "var(--text-secondary)" }}>
            <strong>Kalite Lideri: {data.peer_comparison.quality_leader}</strong> — {data.peer_comparison.analyst_rationale}
          </div>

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
                key: "z",
                label: "Altman Z",
                render: (r) => r.z_score.toFixed(2),
                numericValue: (r) => r.z_score,
                rule: { threshold: 1.8, higherIsBetter: true }
              },
              { key: "zone", label: "Risk Bölgesi", render: (r) => r.zone }
            ]}
          />
        </section>
      )}
    </div>
  );
}
