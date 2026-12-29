import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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
import { RefreshCw } from "lucide-react";
import { apiGet } from "../api/client";
import {
  ChartCard,
  CustomChartTooltip,
  RECHARTS_CURSOR_STYLE,
  RECHARTS_LEGEND_STYLE
} from "../components/charts/ThemedRecharts";
import { ComparisonTable } from "../components/data/ComparisonTable";
import { SignedMetric } from "../components/data/SignedMetric";
import { useTheme } from "../theme/ThemeContext";

interface MlopsPayload {
  health: {
    status: string;
    checked_at: string;
    summary: { healthy: number; total: number };
    components: Record<string, { status: string; latency_ms: number; message: string }>;
  };
  drift: {
    summary: { badge: string; mean_psi: number; max_psi: number };
    rows: Array<{ Öznitelik: string; Rozet: string; PSI: number; Öneri: string }>;
  };
  concept_drift: { badge: string; hit_rate_1d_pct: number | null; sample_count: number };
  audit_snapshot: { completed_1d: number; hit_rate_1d_pct: number | null; avg_return_1d_pct: number | null };
  model_meta: { version?: string; data_cutoff_date?: string; test_accuracy?: number; metrics?: { roc_auc?: number } };
  ensemble_comparison: Array<Record<string, unknown>>;
  experiment_history: Array<{ cutoff_date?: string; accuracy?: number; roc_auc?: number; status?: string }>;
}

const COMP_TITLES: Record<string, string> = {
  xgb_primary_1d: "XGBoost 1G Ana Model",
  ensemble_3model: "3-Model Kalibre Topluluk",
  multi_horizon_models: "5G / 20G Çoklu Vade",
  market_dataset: "BIST 100 Veri Seti",
  feature_pipeline: "24 Öznitelik Hattı",
  audit_ledger: "Tahmin Denetim Defteri",
  concept_drift_14d: "14G Kavram Kayması",
  external_market_feed: "Canlı Piyasa Akışı"
};

export function MlopsView({
  ticker,
  activeTab,
  onChangeTab
}: {
  ticker: string;
  activeTab: string;
  onChangeTab: (tab: string) => void;
}) {
  const { theme } = useTheme();
  const [data, setData] = useState<MlopsPayload | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [psiKey, setPsiKey] = useState(0);
  const [expKey, setExpKey] = useState(0);

  const load = (refreshHealth = false) => {
    setRefreshing(true);
    apiGet<MlopsPayload>(`/api/v1/mlops/overview?ticker=${ticker}&refresh_health=${refreshHealth}`)
      .then(setData)
      .finally(() => setRefreshing(false));
  };

  useEffect(() => {
    let active = true;
    setRefreshing(true);
    apiGet<MlopsPayload>(`/api/v1/mlops/overview?ticker=${ticker}&refresh_health=false`)
      .then((res) => {
        if (active) setData(res);
      })
      .finally(() => {
        if (active) setRefreshing(false);
      });
    return () => {
      active = false;
    };
  }, [ticker]);

  if (!data) return <div className="card">MLOps teşhis verileri yükleniyor...</div>;

  const topPsi = [...data.drift.rows].sort((a, b) => b.PSI - a.PSI).slice(0, 12);
  const expSeries = data.experiment_history.map((e, i) => ({
    run: `#${i + 1}`,
    accuracy_pct: Number(((e.accuracy ?? 0) * 100).toFixed(2)),
    roc_auc_pct: Number(((e.roc_auc ?? 0) * 100).toFixed(2))
  }));

  return (
    <div className="stack">
      <div className="tabs-bar">
        <button type="button" className={`tab-btn ${activeTab === "health" ? "active" : ""}`} onClick={() => onChangeTab("health")}>
          Sistem Sağlığı & Drift
        </button>
        <button type="button" className={`tab-btn ${activeTab === "audit" ? "active" : ""}`} onClick={() => onChangeTab("audit")}>
          Tahmin Başarı Takibi
        </button>
        <button type="button" className={`tab-btn ${activeTab === "models" ? "active" : ""}`} onClick={() => onChangeTab("models")}>
          Model & Deney Geçmişi
        </button>
      </div>

      {activeTab === "health" && (
        <section className="stack" data-tour-id="mlops-health">
          <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
            <div>
              <strong>
                Genel Sistem Durumu: {data.health.summary.healthy}/{data.health.summary.total} Bileşen Sağlıklı
              </strong>
              <div className="kpi-sub">14G Kavram Kayması: {data.concept_drift.badge} ({data.concept_drift.sample_count} örnek)</div>
            </div>
            <button type="button" className="btn btn-primary" onClick={() => load(true)} disabled={refreshing}>
              <RefreshCw size={14} />
              Canlı Denetle
            </button>
          </div>

          <div className="grid-4">
            {Object.entries(data.health.components).map(([key, comp]) => {
              const dotCls = comp.status === "ok" ? "dot-bull" : comp.status === "degraded" ? "dot-warn" : "dot-bear";
              const statusText = comp.status === "ok" ? "Sağlıklı" : comp.status === "degraded" ? "Uyarı" : "Hata";
              const statusColor = comp.status === "ok" ? "var(--text-muted)" : comp.status === "degraded" ? "var(--warn)" : "var(--bear)";
              return (
                <div
                  className="card"
                  key={key}
                  style={
                    comp.status !== "ok"
                      ? { borderColor: comp.status === "degraded" ? "var(--warn)" : "var(--bear)" }
                      : undefined
                  }
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 7, fontWeight: 700, fontSize: "0.82rem" }}>
                      <span className={`status-dot ${dotCls}`} />
                      {COMP_TITLES[key] ?? key}
                    </span>
                    <span style={{ fontSize: "0.72rem", fontWeight: 700, color: statusColor }}>{statusText}</span>
                  </div>
                  <div className="kpi-sub" style={{ margin: "7px 0 5px" }}>{comp.message}</div>
                  <div style={{ fontSize: "0.71rem", color: "var(--text-muted)", fontVariantNumeric: "tabular-nums" }}>
                    {Math.round(comp.latency_ms)} ms
                  </div>
                </div>
              );
            })}
          </div>

          <ChartCard
            title="Öznitelik Veri Sapması (Top-12 PSI)"
            subtitle={`Ortalama PSI: ${data.drift.summary.mean_psi.toFixed(4)} · Maksimum PSI: ${data.drift.summary.max_psi.toFixed(4)} (<0.10 Sağlıklı, >0.25 Kritik)`}
            onReset={() => setPsiKey((k) => k + 1)}
          >
            <div style={{ width: "100%", height: 330 }}>
              <ResponsiveContainer key={psiKey}>
                <BarChart data={topPsi} layout="vertical" margin={{ left: 20, right: 54 }}>
                  <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" stroke={theme.colors.textMuted} />
                  <YAxis type="category" dataKey="Öznitelik" width={135} stroke={theme.colors.textSecondary} tick={{ fontSize: 11 }} />
                  <ReferenceLine x={0.1} stroke={theme.colors.warn} strokeDasharray="4 4" />
                  <ReferenceLine x={0.25} stroke={theme.colors.bear} strokeDasharray="4 4" />
                  <Tooltip content={<CustomChartTooltip valueFormat="raw" />} cursor={RECHARTS_CURSOR_STYLE} />
                  <Bar dataKey="PSI" name="PSI Değeri" radius={[0, 4, 4, 0]}>
                    {topPsi.map((entry, idx) => (
                      <Cell key={idx} fill={entry.PSI > 0.25 ? theme.colors.bear : entry.PSI > 0.1 ? theme.colors.warn : theme.colors.bull} />
                    ))}
                    <LabelList
                      dataKey="PSI"
                      position="right"
                      formatter={(v: number) => v.toFixed(3)}
                      style={{ fill: theme.colors.textSecondary, fontSize: 11, fontWeight: 700 }}
                    />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </ChartCard>
        </section>
      )}

      {activeTab === "audit" && (
        <section className="grid-3" data-tour-id="mlops-audit">
          <div className="card">
            <div className="kpi-label">{ticker} TAMAMLANAN 1G SEANS</div>
            <div className="kpi-value">{data.audit_snapshot.completed_1d}</div>
          </div>
          <div className="card">
            <div className="kpi-label">1G GERÇEKLEŞEN İSABET</div>
            <div className="kpi-value" style={{ color: "var(--accent-primary)" }}>
              {data.audit_snapshot.hit_rate_1d_pct !== null ? `%${data.audit_snapshot.hit_rate_1d_pct}` : "—"}
            </div>
          </div>
          <div className="card">
            <div className="kpi-label">ORT. 1G SİNYAL GETİRİSİ</div>
            <div style={{ marginTop: 10 }}>
              {data.audit_snapshot.avg_return_1d_pct !== null ? (
                <SignedMetric value={data.audit_snapshot.avg_return_1d_pct} explanation="Gerçekleşen ortalama" />
              ) : (
                <span className="kpi-sub">Henüz veri yok</span>
              )}
            </div>
          </div>
        </section>
      )}

      {activeTab === "models" && (
        <section className="stack" data-tour-id="mlops-models">
          <div className="grid-4">
            <div className="card">
              <div className="kpi-label">AKTİF SÜRÜM</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem" }}>v{data.model_meta.version ?? "4.1"}</div>
            </div>
            <div className="card">
              <div className="kpi-label">EĞİTİM KESİM TARİHİ</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem" }}>{data.model_meta.data_cutoff_date ?? "—"}</div>
            </div>
            <div className="card">
              <div className="kpi-label">TEST DOĞRULUĞU</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem", color: "var(--bull)" }}>
                {data.model_meta.test_accuracy ? `%${(data.model_meta.test_accuracy * 100).toFixed(2)}` : "—"}
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">ROC-AUC</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem", color: "var(--accent-primary)" }}>
                {data.model_meta.metrics?.roc_auc ? data.model_meta.metrics.roc_auc.toFixed(4) : "—"}
              </div>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 10 }}>Örneklem Dışı Model Kıyaslaması</h3>
            {data.ensemble_comparison.length > 0 ? (
              <ComparisonTable
                rows={data.ensemble_comparison}
                columns={[
                  { key: "Model", label: "Model", render: (r) => String(r["Model"] ?? "") },
                  {
                    key: "acc",
                    label: "Doğruluk",
                    render: (r) => `%${(Number(r["Doğruluk (Accuracy)"] ?? 0) * 100).toFixed(2)}`,
                    numericValue: (r) => Number(r["Doğruluk (Accuracy)"] ?? 0) * 100,
                    rule: { threshold: 52, higherIsBetter: true }
                  },
                  {
                    key: "auc",
                    label: "ROC-AUC",
                    render: (r) => Number(r["ROC-AUC"] ?? 0).toFixed(4),
                    numericValue: (r) => Number(r["ROC-AUC"] ?? 0),
                    rule: { threshold: 0.53, higherIsBetter: true }
                  },
                  {
                    key: "ll",
                    label: "Log Loss",
                    render: (r) => Number(r["Log Loss"] ?? 0).toFixed(4),
                    numericValue: (r) => Number(r["Log Loss"] ?? 0),
                    rule: { threshold: 0.693, higherIsBetter: false }
                  }
                ]}
              />
            ) : (
              <div className="kpi-sub">Karşılaştırma tablosu bulunamadı.</div>
            )}
          </div>

          {expSeries.length >= 2 && (
            <ChartCard title="MLOps Deney Geçmişi Evrimi" onReset={() => setExpKey((k) => k + 1)}>
              <div style={{ width: "100%", height: 240 }}>
                <ResponsiveContainer key={expKey}>
                  <LineChart data={expSeries}>
                    <CartesianGrid stroke={theme.colors.chartGrid} strokeDasharray="3 3" />
                    <XAxis dataKey="run" stroke={theme.colors.textMuted} />
                    <YAxis stroke={theme.colors.textMuted} domain={["auto", "auto"]} tickFormatter={(v) => `%${v}`} />
                    <Tooltip content={<CustomChartTooltip valueFormat="pct" />} cursor={RECHARTS_CURSOR_STYLE} />
                    <Legend wrapperStyle={RECHARTS_LEGEND_STYLE} />
                    <Line type="monotone" dataKey="accuracy_pct" name="Test Doğruluğu (%)" stroke={theme.colors.bull} strokeWidth={2.2} />
                    <Line type="monotone" dataKey="roc_auc_pct" name="ROC-AUC (%)" stroke={theme.colors.accentPrimary} strokeWidth={2.2} />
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
