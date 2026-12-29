import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Lock } from "lucide-react";
import { apiGet } from "../api/client";
import { ChartCard, RECHARTS_CURSOR_STYLE, RECHARTS_TOOLTIP_STYLE } from "../components/charts/ThemedRecharts";
import { useTheme } from "../theme/ThemeContext";

interface AnalyticsSummary {
  total_views: number;
  total_unique_visitors: number;
  today_views: number;
  today_unique_visitors: number;
  daily_trend: Array<{ date: string; views: number; unique_visitors: number }>;
  devices: Array<{ name: string; count: number }>;
  top_countries: Array<{ name: string; count: number }>;
  top_cities: Array<{ name: string; count: number }>;
  top_referrers: Array<{ name: string; count: number }>;
  top_workspaces: Array<{ name: string; count: number }>;
}

export function AdminAnalyticsView({ onExit }: { onExit: () => void }) {
  const { theme } = useTheme();
  const [adminKey, setAdminKey] = useState(() => sessionStorage.getItem("bist_admin_key") || "");
  const [data, setData] = useState<AnalyticsSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadSummary = () => {
    setError(null);
    apiGet<AnalyticsSummary>("/api/v1/analytics/summary", { "X-Admin-Key": adminKey })
      .then((res) => {
        sessionStorage.setItem("bist_admin_key", adminKey);
        setData(res);
      })
      .catch((err: Error) => setError(err.message));
  };

  return (
    <div style={{ maxWidth: 1080, margin: "28px auto", padding: "0 16px" }} className="stack">
      <div className="topbar">
        <h1>Yönetici Ziyaretçi Analitiği</h1>
        <button type="button" className="btn" onClick={onExit}>
          Terminale Dön
        </button>
      </div>

      <div className="card" style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
        <Lock size={16} />
        <input
          type="password"
          className="select-prominent"
          style={{ maxWidth: 320 }}
          placeholder="ADMIN_ANALYTICS_KEY giriniz"
          value={adminKey}
          onChange={(e) => setAdminKey(e.target.value)}
        />
        <button type="button" className="btn btn-primary" onClick={loadSummary}>
          Özeti Yükle
        </button>
        {error && <span style={{ color: "var(--bear)", fontSize: "0.82rem", fontWeight: 700 }}>{error}</span>}
      </div>

      {data && (
        <>
          <div className="grid-4">
            <div className="card">
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>TOPLAM GÖRÜNTÜLEME</div>
              <div style={{ fontSize: "1.5rem", fontWeight: 800, marginTop: 6 }}>{data.total_views}</div>
            </div>
            <div className="card">
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>TEKİL ZİYARETÇİ</div>
              <div style={{ fontSize: "1.5rem", fontWeight: 800, marginTop: 6, color: "var(--bull)" }}>
                {data.total_unique_visitors}
              </div>
            </div>
            <div className="card">
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>BUGÜN GÖRÜNTÜLEME</div>
              <div style={{ fontSize: "1.5rem", fontWeight: 800, marginTop: 6 }}>{data.today_views}</div>
            </div>
            <div className="card">
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", fontWeight: 700 }}>BUGÜN TEKİL</div>
              <div style={{ fontSize: "1.5rem", fontWeight: 800, marginTop: 6, color: "var(--accent-primary)" }}>
                {data.today_unique_visitors}
              </div>
            </div>
          </div>

          <ChartCard title="Son 14 Günlük Ziyaretçi Trendi">
            <div style={{ width: "100%", height: 240 }}>
              <ResponsiveContainer>
                <BarChart data={data.daily_trend}>
                  <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                  <XAxis dataKey="date" stroke={theme.colors.textMuted} tick={{ fontSize: 11 }} />
                  <YAxis stroke={theme.colors.textMuted} />
                  <Tooltip contentStyle={RECHARTS_TOOLTIP_STYLE} cursor={RECHARTS_CURSOR_STYLE} />
                  <Bar dataKey="unique_visitors" name="Tekil Ziyaretçi" fill={theme.colors.bull} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="views" name="Görüntüleme" fill={theme.colors.accentSecondary} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </ChartCard>

          <div className="grid-3">
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 8 }}>Cihaz Dağılımı</h3>
              {data.devices.map((d) => (
                <div key={d.name} style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem", padding: "4px 0" }}>
                  <span>{d.name}</span>
                  <strong>{d.count}</strong>
                </div>
              ))}
            </div>
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 8 }}>Ülke / Şehir</h3>
              {data.top_countries.map((c) => (
                <div key={c.name} style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem", padding: "4px 0" }}>
                  <span>{c.name}</span>
                  <strong>{c.count}</strong>
                </div>
              ))}
            </div>
            <div className="card">
              <h3 className="card-title" style={{ marginBottom: 8 }}>Trafik Kaynakları</h3>
              {data.top_referrers.map((r) => (
                <div key={r.name} style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem", padding: "4px 0" }}>
                  <span>{r.name}</span>
                  <strong>{r.count}</strong>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
