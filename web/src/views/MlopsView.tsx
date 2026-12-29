import { useEffect, useState } from "react";
import { apiGet } from "../api/client";
import { ComparisonTable } from "../components/data/ComparisonTable";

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
  ensemble_comparison: Array<Record<string, unknown>>;
}

export function MlopsView({
  ticker,
  activeTab,
  onChangeTab
}: {
  ticker: string;
  activeTab: string;
  onChangeTab: (tab: string) => void;
}) {
  const [data, setData] = useState<MlopsPayload | null>(null);

  useEffect(() => {
    apiGet<MlopsPayload>(`/api/v1/mlops/overview?ticker=${ticker}`).then(setData);
  }, [ticker]);

  if (!data) return <div className="card">MLOps teşhis verileri yükleniyor...</div>;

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
          Model Kıyaslama
        </button>
      </div>

      {activeTab === "health" && (
        <section className="stack" data-tour-id="mlops-health">
          <div className="grid-4">
            {Object.entries(data.health.components).map(([key, comp]) => {
              const color = comp.status === "ok" ? "var(--bull)" : comp.status === "degraded" ? "var(--warn)" : "var(--bear)";
              return (
                <div className="card" key={key} style={{ borderTop: `3px solid ${color}` }}>
                  <div style={{ fontWeight: 700, fontSize: "0.84rem" }}>{key}</div>
                  <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", margin: "6px 0" }}>{comp.message}</div>
                  <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>{Math.round(comp.latency_ms)} ms</div>
                </div>
              );
            })}
          </div>
          <div className="card">
            <h3 className="card-title" style={{ marginBottom: 8 }}>
              Veri Sapması (PSI) · Ort: {data.drift.summary.mean_psi.toFixed(4)} · Maks: {data.drift.summary.max_psi.toFixed(4)}
            </h3>
            <div style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
              14G Kavram Kayması: <strong>{data.concept_drift.badge}</strong> ({data.concept_drift.sample_count} örnek)
            </div>
          </div>
        </section>
      )}

      {activeTab === "audit" && (
        <section className="card" data-tour-id="mlops-audit">
          <h3 className="card-title" style={{ marginBottom: 8 }}>{ticker} 1 Günlük Tahmin Sicili</h3>
          <div style={{ fontSize: "0.88rem", color: "var(--text-secondary)" }}>
            Tamamlanan Seans: <strong>{data.audit_snapshot.completed_1d}</strong> · İsabet Oranı:{" "}
            <strong>{data.audit_snapshot.hit_rate_1d_pct !== null ? `%${data.audit_snapshot.hit_rate_1d_pct}` : "—"}</strong>
          </div>
        </section>
      )}

      {activeTab === "models" && (
        <section className="card" data-tour-id="mlops-models">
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
            <div style={{ fontSize: "0.83rem", color: "var(--text-muted)" }}>Karşılaştırma tablosu bulunamadı.</div>
          )}
        </section>
      )}
    </div>
  );
}
