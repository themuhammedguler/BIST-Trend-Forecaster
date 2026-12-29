import { useEffect, useMemo, useState } from "react";
import { RefreshCw } from "lucide-react";
import { apiGet } from "../api/client";
import { SignedMetric } from "../components/data/SignedMetric";

interface ScanRow {
  ticker: string;
  sector: string;
  price: number;
  change_pct: number;
  prob_pct: number;
  signal: string;
}

interface ScannerPayload {
  pulse: {
    gainers: Array<{ ticker: string; price: number; change_pct: number }>;
    losers: Array<{ ticker: string; price: number; change_pct: number }>;
  };
  rows: ScanRow[];
  top_bull: ScanRow[];
  top_bear: ScanRow[];
  sectors: Array<{ sector: string; count: number; avg_prob_pct: number; avg_change_pct: number }>;
  markowitz: {
    expected_annual_return_pct: number;
    annual_volatility_pct: number;
    sharpe_ratio: number;
    allocations: Array<Record<string, unknown>>;
  };
}

export function ScannerView({ onOpenTicker }: { onOpenTicker: (ticker: string) => void }) {
  const [data, setData] = useState<ScannerPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [sector, setSector] = useState("ALL");
  const [signal, setSignal] = useState("ALL");

  const load = (refresh = false) => {
    setLoading(true);
    apiGet<ScannerPayload>(`/api/v1/scanner?refresh=${refresh}`)
      .then(setData)
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load(false);
  }, []);

  const filtered = useMemo(() => {
    if (!data) return [];
    return data.rows.filter(
      (r) => (sector === "ALL" || r.sector === sector) && (signal === "ALL" || r.signal === signal)
    );
  }, [data, sector, signal]);

  if (loading && !data) return <div className="card">BIST 100 taranıyor...</div>;
  if (!data) return null;

  return (
    <div className="stack">
      {(data.pulse.gainers.length > 0 || data.pulse.losers.length > 0) && (
        <section className="grid-2" data-tour-id="scan-pulse">
          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bull)" }}>
              Günün Liderleri
            </h3>
            <div className="stack" style={{ gap: 6 }}>
              {data.pulse.gainers.map((g) => (
                <div key={g.ticker} style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{g.ticker}</strong>
                  <SignedMetric value={g.change_pct} explanation={`${g.price.toFixed(2)} TL`} />
                </div>
              ))}
            </div>
          </div>
          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bear)" }}>
              En Çok Gerileyenler
            </h3>
            <div className="stack" style={{ gap: 6 }}>
              {data.pulse.losers.map((l) => (
                <div key={l.ticker} style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{l.ticker}</strong>
                  <SignedMetric value={l.change_pct} explanation={`${l.price.toFixed(2)} TL`} />
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      <section className="card" data-tour-id="scan-filters" style={{ display: "grid", gridTemplateColumns: "1fr 1fr auto", gap: 12, alignItems: "end" }}>
        <div>
          <label style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>SEKTÖR FİLTRESİ</label>
          <select className="select-prominent" value={sector} onChange={(e) => setSector(e.target.value)}>
            <option value="ALL">Tüm Sektörler ({data.sectors.length})</option>
            {data.sectors.map((s) => (
              <option key={s.sector} value={s.sector}>
                {s.sector} ({s.count})
              </option>
            ))}
          </select>
        </div>
        <div>
          <label style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>SİNYAL YÖNÜ</label>
          <select className="select-prominent" value={signal} onChange={(e) => setSignal(e.target.value)}>
            <option value="ALL">Tüm Sinyaller</option>
            <option value="Yükseliş">Yükseliş</option>
            <option value="Nötr">Nötr</option>
            <option value="Düşüş">Düşüş</option>
          </select>
        </div>
        <button type="button" className="btn btn-primary" onClick={() => load(true)} disabled={loading}>
          <RefreshCw size={14} />
          Yenile
        </button>
      </section>

      <section className="grid-2" data-tour-id="scan-top">
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bull)" }}>
            En Yüksek Yükseliş Potansiyeli (Top 5)
          </h3>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Hisse</th>
                  <th>Fiyat</th>
                  <th>Olasılık</th>
                </tr>
              </thead>
              <tbody>
                {data.top_bull.map((r) => (
                  <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                    <td><strong>{r.ticker}</strong></td>
                    <td>{r.price.toFixed(2)} TL</td>
                    <td style={{ color: "var(--bull)", fontWeight: 700 }}>%{r.prob_pct.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bear)" }}>
            Düşüş Riski En Yüksek (Top 5)
          </h3>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Hisse</th>
                  <th>Fiyat</th>
                  <th>Olasılık</th>
                </tr>
              </thead>
              <tbody>
                {data.top_bear.map((r) => (
                  <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                    <td><strong>{r.ticker}</strong></td>
                    <td>{r.price.toFixed(2)} TL</td>
                    <td style={{ color: "var(--bear)", fontWeight: 700 }}>%{r.prob_pct.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="card" data-tour-id="scan-table">
        <div className="card-header">
          <h3 className="card-title">BIST 100 Liderlik Tablosu ({filtered.length} hisse)</h3>
        </div>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Hisse</th>
                <th>Sektör</th>
                <th>Son Fiyat</th>
                <th>Günlük Değişim</th>
                <th>Yükseliş Olasılığı</th>
                <th>Sinyal</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                  <td><strong>{r.ticker}</strong></td>
                  <td>{r.sector}</td>
                  <td>{r.price.toFixed(2)} TL</td>
                  <td><SignedMetric value={r.change_pct} /></td>
                  <td><strong>%{r.prob_pct.toFixed(1)}</strong></td>
                  <td>{r.signal}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
