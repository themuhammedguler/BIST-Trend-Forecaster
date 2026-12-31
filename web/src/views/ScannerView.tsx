import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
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
  CustomChartTooltip,
  RECHARTS_CURSOR_STYLE,
  RECHARTS_LEGEND_STYLE
} from "../components/charts/ThemedRecharts";
import { SignedMetric } from "../components/data/SignedMetric";
import { useTheme } from "../theme/ThemeContext";

interface ScanRow {
  ticker: string;
  sector: string;
  price: number;
  change_pct: number;
  prob_pct: number;
  z_score?: number;
  percentile?: number;
  signal: string;
}

interface ScannerPayload {
  pulse: {
    gainers: Array<{ ticker: string; price: number; change_pct: number }>;
    losers: Array<{ ticker: string; price: number; change_pct: number }>;
  };
  breadth?: {
    bull: number;
    neutral: number;
    bear: number;
    avg_prob_pct: number;
    regime_label: string;
    z_threshold?: number;
  };
  distribution?: {
    method: string;
    z_threshold: number;
    min: number;
    max: number;
    mean: number;
    std: number;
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

type SortField = "prob_pct" | "change_pct" | "price" | "ticker";

export function ScannerView({
  onOpenTicker,
  activeTab,
  onChangeTab
}: {
  onOpenTicker: (ticker: string) => void;
  activeTab: string;
  onChangeTab: (tab: string) => void;
}) {
  const { theme } = useTheme();
  const [data, setData] = useState<ScannerPayload | null>(null);
  const [loading, setLoading] = useState(true);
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
    a.download = "BIST100_Firsat_Radari.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading && !data) return <div className="card kpi-sub">BIST 100 hisseleri taranıyor...</div>;
  if (!data) return null;

  const bullCount = filtered.filter((r) => r.signal === "Yükseliş").length;
  const bearCount = filtered.filter((r) => r.signal === "Düşüş").length;
  const neutralCount = filtered.length - bullCount - bearCount;
  const avgProb =
    filtered.length > 0
      ? filtered.reduce((s, r) => s + r.prob_pct, 0) / filtered.length
      : (data.breadth?.avg_prob_pct ?? 50);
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
    <div className={`stack ${loading ? "loading-dim" : ""}`}>
      <section className="grid-3">
        <div className="card">
          <div className="kpi-label">PİYASA GENİŞLİĞİ</div>
          <div className="kpi-value" style={{ fontSize: "1.16rem" }}>
            <span style={{ color: "var(--bull)" }}>{bullCount} Alım</span> ·{" "}
            <span style={{ color: "var(--warn)" }}>{neutralCount} Nötr</span> ·{" "}
            <span style={{ color: "var(--bear)" }}>{bearCount} Risk</span>
          </div>
          <div className="kpi-sub">
            Ort. %{avgProb.toFixed(1)} · ±{(data.breadth?.z_threshold ?? 0.85).toFixed(2)}σ kesitsel eşik
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">EN GÜÇLÜ SİNYAL</div>
          <div className="kpi-value" style={{ fontSize: "1.26rem", color: "var(--accent-primary)" }}>
            {topRow ? `${topRow.ticker} (%${topRow.prob_pct.toFixed(1)})` : "—"}
          </div>
          <div className="kpi-sub">{topRow ? `${topRow.sector} · ${topRow.price.toFixed(2)} TL` : ""}</div>
        </div>
        <div className="card">
          <div className="kpi-label">LİDER SEKTÖR</div>
          <div className="kpi-value" style={{ fontSize: "1.14rem" }}>{topSector?.sector ?? "—"}</div>
          <div className="kpi-sub">Sektör ortalaması: %{topSector?.avg_prob_pct.toFixed(1) ?? "—"}</div>
        </div>
      </section>

      <div className="tabs-bar">
        <button type="button" className={`tab-btn ${activeTab === "table" ? "active" : ""}`} onClick={() => onChangeTab("table")}>
          BIST 100 Tablosu
        </button>
        <button type="button" className={`tab-btn ${activeTab === "highlights" ? "active" : ""}`} onClick={() => onChangeTab("highlights")}>
          Günün Öne Çıkanları
        </button>
        <button type="button" className={`tab-btn ${activeTab === "sectors" ? "active" : ""}`} onClick={() => onChangeTab("sectors")}>
          Sektörel Görünüm
        </button>
        <button type="button" className={`tab-btn ${activeTab === "portfolio" ? "active" : ""}`} onClick={() => onChangeTab("portfolio")}>
          Portföy & İzleme ({watchlist.length})
        </button>
      </div>

      {activeTab === "table" && (
        <div className="stack">
          <section
            className="card"
            data-tour-id="scan-filters"
            style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr 1fr auto auto", gap: 10, alignItems: "end" }}
          >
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

          <section className="card" data-tour-id="scan-table">
            <div className="card-header">
              <h3 className="card-title">BIST 100 Liderlik Tablosu ({filtered.length} hisse)</h3>
              <div className="seg-group">
                {(
                  [
                    ["prob_pct", "Fırsat İht."],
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
                    <th style={{ width: 34 }} />
                    <th>Hisse</th>
                    <th>Sektör</th>
                    <th>Fiyat</th>
                    <th>Değişim</th>
                    <th title="Kesitsel Alfa Modeli: Hissenin BIST 100 medyanını yenme ihtimali">Alfa İht.</th>
                    <th title="Kesit içi standart sapma (Z-Skor) ve 0–100 yüzdelik sıra">Göreceli Skor</th>
                    <th>Sinyal</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((r) => {
                    const watched = watchlist.includes(r.ticker);
                    const pill =
                      r.signal === "Yükseliş" ? "pill-bull" : r.signal === "Düşüş" ? "pill-bear" : "pill-warn";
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
                            fill={watched ? theme.colors.accentPrimary : "none"}
                            color={watched ? theme.colors.accentPrimary : theme.colors.textMuted}
                          />
                        </td>
                        <td><strong>{r.ticker}</strong></td>
                        <td style={{ color: "var(--text-secondary)" }}>{r.sector}</td>
                        <td>{r.price.toFixed(2)} TL</td>
                        <td style={{ color: r.change_pct >= 0 ? "var(--bull)" : "var(--bear)", fontWeight: 700 }}>
                          {r.change_pct >= 0 ? "+" : ""}{r.change_pct.toFixed(2)}%
                        </td>
                        <td style={{ fontWeight: 700 }}>%{r.prob_pct.toFixed(1)}</td>
                        <td style={{ fontVariantNumeric: "tabular-nums", color: "var(--text-secondary)", fontSize: "0.82rem" }}>
                          {r.z_score !== undefined ? (
                            <>
                              <strong style={{ color: r.z_score >= 0.85 ? "var(--bull)" : r.z_score <= -0.85 ? "var(--bear)" : "var(--text-primary)" }}>
                                Z {r.z_score >= 0 ? "+" : ""}{r.z_score.toFixed(2)}
                              </strong>
                              {r.percentile !== undefined && <span> · %{Math.round(r.percentile)}</span>}
                            </>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td><span className={`pill-badge ${pill}`}>{r.signal}</span></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {activeTab === "highlights" && (
        <div className="stack">
          {(data.pulse.gainers.length > 0 || data.pulse.losers.length > 0) && (
            <section className="grid-2" data-tour-id="scan-pulse">
              <div className="card">
                <h3 className="card-title" style={{ marginBottom: 10, color: "var(--bull)" }}>Günün Liderleri</h3>
                <div className="stack" style={{ gap: 8 }}>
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
                <h3 className="card-title" style={{ marginBottom: 10, color: "var(--bear)" }}>En Çok Gerileyenler</h3>
                <div className="stack" style={{ gap: 8 }}>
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

          <section className="grid-2" data-tour-id="scan-top">
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 10, color: "var(--bull)" }}>En Yüksek Yükseliş Potansiyeli (Top 5)</h3>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Hisse</th>
                      <th>Sektör</th>
                      <th>Fiyat</th>
                      <th title="Kesitsel Alfa Modeli: Hissenin BIST 100 ortalamasını yenme ihtimali">Fırsat İht.</th>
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
              <h3 className="card-title" style={{ marginBottom: 10, color: "var(--bear)" }}>Düşüş Riski En Yüksek (Top 5)</h3>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Hisse</th>
                      <th>Sektör</th>
                      <th>Fiyat</th>
                      <th title="Kesitsel Alfa Modeli: Hissenin BIST 100 ortalamasını yenme ihtimali">Fırsat İht.</th>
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
        </div>
      )}

      {activeTab === "sectors" && (
        <ChartCard
          title="Sektörel Performans & Model Güveni"
          onReset={() => setSectorKey((k) => k + 1)}
          extra={
            <div className="seg-group">
              <button
                type="button"
                className={`seg-btn ${sectorMetric === "avg_prob_pct" ? "active" : ""}`}
                onClick={() => setSectorMetric("avg_prob_pct")}
              >
                Ort. Olasılık
              </button>
              <button
                type="button"
                className={`seg-btn ${sectorMetric === "avg_change_pct" ? "active" : ""}`}
                onClick={() => setSectorMetric("avg_change_pct")}
              >
                Günlük Değişim
              </button>
            </div>
          }
        >
          <div style={{ width: "100%", height: Math.max(320, data.sectors.length * 32) }}>
            <ResponsiveContainer key={sectorKey}>
              <BarChart data={data.sectors} layout="vertical" margin={{ left: 24, right: 52 }}>
                <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" stroke={theme.colors.textMuted} tickFormatter={(v) => `%${v}`} />
                <YAxis type="category" dataKey="sector" width={165} stroke={theme.colors.textSecondary} tick={{ fontSize: 12 }} />
                {sectorMetric === "avg_change_pct" && <ReferenceLine x={0} stroke={theme.colors.borderProminent} />}
                <Tooltip content={<CustomChartTooltip valueFormat={sectorMetric === "avg_prob_pct" ? "pct" : "signedPct"} />} cursor={RECHARTS_CURSOR_STYLE} />
                <Bar dataKey={sectorMetric} name={sectorMetric === "avg_prob_pct" ? "Ort. Olasılık" : "Ort. Değişim"} radius={[0, 4, 4, 0]}>
                  {data.sectors.map((s, idx) => {
                    const val = s[sectorMetric];
                    const pos = sectorMetric === "avg_prob_pct" ? val >= 50 : val >= 0;
                    return <Cell key={idx} fill={pos ? theme.colors.bull : theme.colors.bear} />;
                  })}
                  <LabelList
                    dataKey={sectorMetric}
                    position="right"
                    formatter={(v: number) => `${sectorMetric === "avg_change_pct" && v > 0 ? "+" : ""}%${v.toFixed(1)}`}
                    style={{ fill: theme.colors.textSecondary, fontSize: 11, fontWeight: 700 }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      )}

      {activeTab === "portfolio" && (
        <div className="stack">
          <div className="grid-2">
            <ChartCard
              title="Markowitz Maksimum Sharpe Portföyü"
              subtitle={`Beklenen Yıllık Getiri: %${data.markowitz.expected_annual_return_pct} · Oynaklık: %${data.markowitz.annual_volatility_pct} · Sharpe: ${data.markowitz.sharpe_ratio}`}
              onReset={() => setPortKey((k) => k + 1)}
            >
              {mptChartData.length === 0 ? (
                <div className="kpi-sub">Optimizasyon için yeterli yükseliş adayı bulunamadı.</div>
              ) : (
                <div style={{ width: "100%", height: 265, position: "relative" }}>
                  <ResponsiveContainer key={portKey}>
                    <PieChart>
                      <Pie data={mptChartData} dataKey="weight" nameKey="name" innerRadius={62} outerRadius={96} paddingAngle={2}>
                        {mptChartData.map((_, i) => (
                          <Cell key={i} fill={pieColors[i % pieColors.length]} />
                        ))}
                      </Pie>
                      <Tooltip content={<CustomChartTooltip valueFormat="pct" />} />
                      <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              )}
            </ChartCard>

            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 10 }}>İzleme Sepetim ({watchRows.length})</h3>
              {watchRows.length === 0 ? (
                <div className="kpi-sub">Tablodaki yıldız ikonuna tıklayarak hisse ekleyebilirsiniz.</div>
              ) : (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Hisse</th>
                        <th>Fiyat</th>
                        <th>Değişim</th>
                        <th title="Kesitsel Alfa Modeli: Hissenin BIST 100 ortalamasını yenme ihtimali">Fırsat İht.</th>
                        <th>Sinyal</th>
                      </tr>
                    </thead>
                    <tbody>
                      {watchRows.map((r) => (
                        <tr key={r.ticker} style={{ cursor: "pointer" }} onClick={() => onOpenTicker(r.ticker)}>
                          <td><strong>{r.ticker}</strong></td>
                          <td>{r.price.toFixed(2)} TL</td>
                          <td style={{ color: r.change_pct >= 0 ? "var(--bull)" : "var(--bear)", fontWeight: 700 }}>
                            {r.change_pct >= 0 ? "+" : ""}{r.change_pct.toFixed(2)}%
                          </td>
                          <td><strong>%{r.prob_pct.toFixed(1)}</strong></td>
                          <td>{r.signal}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
