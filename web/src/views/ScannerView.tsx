import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { Download, RefreshCw, Star } from "lucide-react";
import { apiGet } from "../api/client";
import {
  ChartCard,
  RECHARTS_CURSOR_STYLE,
  RECHARTS_LEGEND_STYLE,
  RECHARTS_TOOLTIP_STYLE
} from "../components/charts/ThemedRecharts";
import { SignedMetric } from "../components/data/SignedMetric";
import { useTheme } from "../theme/ThemeContext";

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
  kelly: Array<Record<string, unknown>>;
}

type RadarTab = "leaderboard" | "sectors" | "portfolio" | "watchlist";
type SortField = "prob_pct" | "change_pct" | "price" | "ticker";

export function ScannerView({ onOpenTicker }: { onOpenTicker: (ticker: string) => void }) {
  const { theme } = useTheme();
  const [data, setData] = useState<ScannerPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [subTab, setSubTab] = useState<RadarTab>("leaderboard");
  const [sector, setSector] = useState("ALL");
  const [signal, setSignal] = useState("ALL");
  const [query, setQuery] = useState("");
  const [sortBy, setSortBy] = useState<SortField>("prob_pct");
  const [sectorMetric, setSectorMetric] = useState<"avg_prob_pct" | "avg_change_pct">("avg_prob_pct");
  const [sectorKey, setSectorKey] = useState(0);
  const [portKey, setPortKey] = useState(0);
  const [watchlist, setWatchlist] = useState<string[]>(() => {
    try {
      const saved = localStorage.getItem("bist_watchlist");
      return saved ? (JSON.parse(saved) as string[]) : ["THYAO", "ASELS", "AKBNK"];
    } catch {
      return ["THYAO", "ASELS", "AKBNK"];
    }
  });

  const load = (refresh = false) => {
    setLoading(true);
    apiGet<ScannerPayload>(`/api/v1/scanner?refresh=${refresh}`)
      .then(setData)
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load(false);
  }, []);

  const toggleWatch = (sym: string) => {
    setWatchlist((prev) => {
      const next = prev.includes(sym) ? prev.filter((x) => x !== sym) : [...prev, sym];
      try {
        localStorage.setItem("bist_watchlist", JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
  };

  const filtered = useMemo(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    const list = data.rows.filter(
      (r) =>
        (sector === "ALL" || r.sector === sector) &&
        (signal === "ALL" || r.signal === signal) &&
        (!q || r.ticker.toLowerCase().includes(q) || r.sector.toLowerCase().includes(q))
    );
    return [...list].sort((a, b) => {
      if (sortBy === "ticker") return a.ticker.localeCompare(b.ticker);
      return b[sortBy] - a[sortBy];
    });
  }, [data, sector, signal, query, sortBy]);

  const exportCsv = () => {
    const header = "Hisse,Sektor,Son_Fiyat_TL,Gunluk_Degisim_Pct,Yukselis_Olasiligi_Pct,Sinyal\n";
    const body = filtered
      .map((r) => `${r.ticker},"${r.sector}",${r.price},${r.change_pct},${r.prob_pct},${r.signal}`)
      .join("\n");
    const blob = new Blob(["\uFEFF" + header + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `BIST100_Firsat_Radari.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading && !data) return <div className="card">BIST 100 hisseleri taranıyor...</div>;
  if (!data) return null;

  const bullCount = filtered.filter((r) => r.signal === "Yükseliş").length;
  const bearCount = filtered.filter((r) => r.signal === "Düşüş").length;
  const avgProb = filtered.length > 0 ? filtered.reduce((s, r) => s + r.prob_pct, 0) / filtered.length : 50;
  const topRow = filtered[0] ?? data.rows[0];
  const topSector = data.sectors[0];
  const watchRows = data.rows.filter((r) => watchlist.includes(r.ticker));

  const pieColors = [
    theme.colors.accentPrimary,
    theme.colors.bull,
    theme.colors.accentSecondary,
    theme.colors.warn,
    theme.colors.bear
  ];

  const mptChartData = data.markowitz.allocations.map((a) => ({
    name: String(a["Hisse"] ?? a["ticker"] ?? ""),
    weight: Number(a["Ağırlık (%)"] ?? a["weight_pct"] ?? 0)
  }));

  return (
    <div className="stack">
      <section className="grid-4">
        <div className="card">
          <div className="kpi-label">PİYASA GENİŞLİĞİ</div>
          <div className="kpi-value" style={{ fontSize: "1.28rem" }}>
            <span style={{ color: "var(--bull)" }}>{bullCount} Alım</span> /{" "}
            <span style={{ color: "var(--bear)" }}>{bearCount} Risk</span>
          </div>
          <div className="kpi-sub">Toplam {filtered.length} hisse listeleniyor</div>
        </div>
        <div className="card">
          <div className="kpi-label">ORTALAMA MODEL GÜVENİ</div>
          <div className="kpi-value" style={{ color: "var(--accent-secondary)" }}>%{avgProb.toFixed(1)}</div>
          <div className="kpi-sub">Filtrelenen hisseler ortalaması</div>
        </div>
        <div className="card">
          <div className="kpi-label">EN GÜÇLÜ SİNYAL</div>
          <div className="kpi-value" style={{ fontSize: "1.28rem", color: "var(--accent-primary)" }}>
            {topRow ? `${topRow.ticker} (%${topRow.prob_pct.toFixed(1)})` : "—"}
          </div>
          <div className="kpi-sub">{topRow ? `${topRow.sector} · ${topRow.price.toFixed(2)} TL` : ""}</div>
        </div>
        <div className="card">
          <div className="kpi-label">LİDER SEKTÖR</div>
          <div className="kpi-value" style={{ fontSize: "1.12rem" }}>{topSector?.sector ?? "—"}</div>
          <div className="kpi-sub">Sektör ortalaması: %{topSector?.avg_prob_pct.toFixed(1) ?? "—"}</div>
        </div>
      </section>

      {(data.pulse.gainers.length > 0 || data.pulse.losers.length > 0) && (
        <section className="grid-2" data-tour-id="scan-pulse">
          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bull)" }}>Günün Liderleri</h3>
            <div className="stack" style={{ gap: 6 }}>
              {data.pulse.gainers.map((g) => (
                <div
                  key={g.ticker}
                  onClick={() => onOpenTicker(g.ticker)}
                  style={{ display: "flex", justifyContent: "space-between", alignItems: "center", cursor: "pointer", padding: "3px 4px", borderRadius: 6 }}
                >
                  <strong>{g.ticker}</strong>
                  <SignedMetric value={g.change_pct} explanation={`${g.price.toFixed(2)} TL`} />
                </div>
              ))}
            </div>
          </div>
          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bear)" }}>En Çok Gerileyenler</h3>
            <div className="stack" style={{ gap: 6 }}>
              {data.pulse.losers.map((l) => (
                <div
                  key={l.ticker}
                  onClick={() => onOpenTicker(l.ticker)}
                  style={{ display: "flex", justifyContent: "space-between", alignItems: "center", cursor: "pointer", padding: "3px 4px", borderRadius: 6 }}
                >
                  <strong>{l.ticker}</strong>
                  <SignedMetric value={l.change_pct} explanation={`${l.price.toFixed(2)} TL`} />
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      <div className="tabs-bar">
        <button type="button" className={`tab-btn ${subTab === "leaderboard" ? "active" : ""}`} onClick={() => setSubTab("leaderboard")}>
          Liderlik & Fırsatlar
        </button>
        <button type="button" className={`tab-btn ${subTab === "sectors" ? "active" : ""}`} onClick={() => setSubTab("sectors")}>
          Sektörel Görünüm
        </button>
        <button type="button" className={`tab-btn ${subTab === "portfolio" ? "active" : ""}`} onClick={() => setSubTab("portfolio")}>
          Portföy Dağılımı (Markowitz)
        </button>
        <button type="button" className={`tab-btn ${subTab === "watchlist" ? "active" : ""}`} onClick={() => setSubTab("watchlist")}>
          İzleme Sepetim ({watchlist.length})
        </button>
      </div>

      {subTab === "leaderboard" && (
        <div className="stack">
          <section className="card" data-tour-id="scan-filters" style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr 1fr auto auto", gap: 10, alignItems: "end" }}>
            <div>
              <label className="kpi-label">HİSSE ARA</label>
              <input
                type="text"
                className="select-prominent"
                placeholder="Kod veya sektör..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
            <div>
              <label className="kpi-label">SEKTÖR</label>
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
              <label className="kpi-label">SİNYAL YÖNÜ</label>
              <select className="select-prominent" value={signal} onChange={(e) => setSignal(e.target.value)}>
                <option value="ALL">Tüm Sinyaller</option>
                <option value="Yükseliş">Yükseliş</option>
                <option value="Nötr">Nötr</option>
                <option value="Düşüş">Düşüş</option>
              </select>
            </div>
            <button type="button" className="btn" onClick={exportCsv}>
              <Download size={14} />
              CSV
            </button>
            <button type="button" className="btn btn-primary" onClick={() => load(true)} disabled={loading}>
              <RefreshCw size={14} />
              Yenile
            </button>
          </section>

          <section className="grid-2" data-tour-id="scan-top">
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bull)" }}>En Yüksek Yükseliş Potansiyeli (Top 5)</h3>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Hisse</th>
                      <th>Sektör</th>
                      <th>Fiyat</th>
                      <th>Olasılık</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.top_bull.map((r) => (
                      <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                        <td><strong>{r.ticker}</strong></td>
                        <td>{r.sector}</td>
                        <td>{r.price.toFixed(2)} TL</td>
                        <td style={{ color: "var(--bull)", fontWeight: 800 }}>%{r.prob_pct.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 8, color: "var(--bear)" }}>Düşüş Riski En Yüksek (Top 5)</h3>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Hisse</th>
                      <th>Sektör</th>
                      <th>Fiyat</th>
                      <th>Olasılık</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.top_bear.map((r) => (
                      <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                        <td><strong>{r.ticker}</strong></td>
                        <td>{r.sector}</td>
                        <td>{r.price.toFixed(2)} TL</td>
                        <td style={{ color: "var(--bear)", fontWeight: 800 }}>%{r.prob_pct.toFixed(1)}</td>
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
              <div className="seg-group">
                {(
                  [
                    ["prob_pct", "Olasılık"],
                    ["change_pct", "Değişim"],
                    ["price", "Fiyat"],
                    ["ticker", "A-Z"]
                  ] as Array<[SortField, string]>
                ).map(([f, lbl]) => (
                  <button key={f} type="button" className={`seg-btn ${sortBy === f ? "active" : ""}`} onClick={() => setSortBy(f)}>
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
            <div className="data-table-wrap table-scroll-tall">
              <table className="data-table">
                <thead>
                  <tr>
                    <th style={{ width: 34 }}></th>
                    <th>Hisse</th>
                    <th>Sektör</th>
                    <th>Son Fiyat</th>
                    <th>Günlük Değişim</th>
                    <th>Yükseliş Olasılığı</th>
                    <th>Sinyal</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((r) => {
                    const isWatched = watchlist.includes(r.ticker);
                    const sigCls = r.signal === "Yükseliş" ? "pill-bull" : r.signal === "Düşüş" ? "pill-bear" : "pill-warn";
                    return (
                      <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                        <td
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleWatch(r.ticker);
                          }}
                        >
                          <Star
                            size={15}
                            fill={isWatched ? theme.colors.accentPrimary : "none"}
                            color={isWatched ? theme.colors.accentPrimary : theme.colors.textMuted}
                          />
                        </td>
                        <td><strong>{r.ticker}</strong></td>
                        <td>{r.sector}</td>
                        <td>{r.price.toFixed(2)} TL</td>
                        <td><SignedMetric value={r.change_pct} /></td>
                        <td>
                          <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 110 }}>
                            <strong>%{r.prob_pct.toFixed(1)}</strong>
                            <div className="progress-track" style={{ height: 5 }}>
                              <div
                                className="progress-fill"
                                style={{
                                  width: `${Math.min(100, Math.max(5, r.prob_pct))}%`,
                                  background: r.signal === "Yükseliş" ? "var(--bull)" : r.signal === "Düşüş" ? "var(--bear)" : "var(--warn)"
                                }}
                              />
                            </div>
                          </div>
                        </td>
                        <td><span className={`pill-badge ${sigCls}`}>{r.signal}</span></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {subTab === "sectors" && (
        <ChartCard
          title="BIST 100 Sektörel Güç Sıralaması"
          onReset={() => setSectorKey((k) => k + 1)}
          extra={
            <div className="seg-group">
              <button
                type="button"
                className={`seg-btn ${sectorMetric === "avg_prob_pct" ? "active" : ""}`}
                onClick={() => setSectorMetric("avg_prob_pct")}
              >
                Model Olasılığı (%)
              </button>
              <button
                type="button"
                className={`seg-btn ${sectorMetric === "avg_change_pct" ? "active" : ""}`}
                onClick={() => setSectorMetric("avg_change_pct")}
              >
                Günlük Değişim (%)
              </button>
            </div>
          }
        >
          <div style={{ width: "100%", height: Math.max(360, data.sectors.length * 26) }}>
            <ResponsiveContainer key={sectorKey}>
              <BarChart data={data.sectors} layout="vertical" margin={{ left: 20, right: 24 }}>
                <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
                <YAxis type="category" dataKey="sector" width={165} stroke={theme.colors.textSecondary} tick={{ fontSize: 11 }} />
                <ReferenceLine x={sectorMetric === "avg_prob_pct" ? 50 : 0} stroke={theme.colors.borderProminent} />
                <Tooltip contentStyle={RECHARTS_TOOLTIP_STYLE} cursor={RECHARTS_CURSOR_STYLE} />
                <Bar dataKey={sectorMetric} name={sectorMetric === "avg_prob_pct" ? "Ort. Olasılık (%)" : "Ort. Değişim (%)"} radius={[0, 4, 4, 0]}>
                  {data.sectors.map((s, i) => {
                    const val = s[sectorMetric];
                    const threshold = sectorMetric === "avg_prob_pct" ? 50 : 0;
                    return <Cell key={i} fill={val >= threshold ? theme.colors.bull : theme.colors.bear} />;
                  })}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      )}

      {subTab === "portfolio" && (
        <div className="stack">
          <div className="grid-3">
            <div className="card">
              <div className="kpi-label">BEKLENEN YILLIK GETİRİ</div>
              <div className="kpi-value" style={{ color: "var(--bull)" }}>%{data.markowitz.expected_annual_return_pct.toFixed(1)}</div>
            </div>
            <div className="card">
              <div className="kpi-label">YILLIK VOLATİLİTE</div>
              <div className="kpi-value" style={{ color: "var(--warn)" }}>%{data.markowitz.annual_volatility_pct.toFixed(1)}</div>
            </div>
            <div className="card">
              <div className="kpi-label">SHARPE ORANI</div>
              <div className="kpi-value" style={{ color: "var(--accent-primary)" }}>{data.markowitz.sharpe_ratio.toFixed(2)}</div>
            </div>
          </div>

          <ChartCard title="Markowitz Maksimum Sharpe Sermaye Dağılımı" onReset={() => setPortKey((k) => k + 1)}>
            {mptChartData.length === 0 ? (
              <div className="kpi-sub">Yeterli yükseliş sinyali veren hisse bulunamadı.</div>
            ) : (
              <div className="grid-2" style={{ alignItems: "center" }}>
                <div style={{ width: "100%", height: 260 }}>
                  <ResponsiveContainer key={portKey}>
                    <PieChart>
                      <Pie data={mptChartData} dataKey="weight" nameKey="name" innerRadius={58} outerRadius={96} paddingAngle={3}>
                        {mptChartData.map((_, idx) => (
                          <Cell key={idx} fill={pieColors[idx % pieColors.length]} />
                        ))}
                      </Pie>
                      <Tooltip contentStyle={RECHARTS_TOOLTIP_STYLE} formatter={(v: number) => [`%${v.toFixed(1)}`, "Ağırlık"]} />
                      <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Hisse</th>
                        <th>Ağırlık (%)</th>
                        <th>Tahsis (TL)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.markowitz.allocations.map((row, idx) => (
                        <tr key={idx}>
                          <td><strong>{String(row["Hisse"] ?? row["ticker"] ?? "")}</strong></td>
                          <td>%{Number(row["Ağırlık (%)"] ?? row["weight_pct"] ?? 0).toFixed(1)}</td>
                          <td>{Math.round(Number(row["Tahsis (TL)"] ?? row["capital_tl"] ?? 0)).toLocaleString("tr-TR")} TL</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </ChartCard>
        </div>
      )}

      {subTab === "watchlist" && (
        <div className="card stack">
          <div className="card-header">
            <h3 className="card-title">Kişisel İzleme Sepetim</h3>
            <span className="kpi-sub">Liderlik tablosundan ★ ile hisse ekleyip çıkarabilirsiniz</span>
          </div>
          {watchRows.length === 0 ? (
            <div className="kpi-sub">Sepetiniz boş.</div>
          ) : (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Hisse</th>
                    <th>Sektör</th>
                    <th>Fiyat</th>
                    <th>Günlük Değişim</th>
                    <th>Olasılık</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {watchRows.map((r) => (
                    <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                      <td><strong>{r.ticker}</strong></td>
                      <td>{r.sector}</td>
                      <td>{r.price.toFixed(2)} TL</td>
                      <td><SignedMetric value={r.change_pct} /></td>
                      <td><strong>%{r.prob_pct.toFixed(1)}</strong></td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-compact"
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleWatch(r.ticker);
                          }}
                        >
                          Kaldır
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
