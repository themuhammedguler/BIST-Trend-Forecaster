import { useEffect, useState } from "react";
import { apiGet } from "../api/client";
import { SignedMetric } from "../components/data/SignedMetric";

interface KapPayload {
  ticker: string;
  badge: string;
  impact_score: number;
  provider: string;
  summary: string;
  bullets: string[];
  disclosures: Array<{ date: string; category: string; badge: string; title: string }>;
}

export function KapNewsView({ ticker }: { ticker: string }) {
  const [data, setData] = useState<KapPayload | null>(null);

  useEffect(() => {
    apiGet<KapPayload>(`/api/v1/ticker/${ticker}/kap`).then(setData);
  }, [ticker]);

  if (!data) return <div className="card">KAP bildirimleri analiz ediliyor...</div>;

  return (
    <div className="stack">
      <section className="card stack" data-tour-id="kap-summary">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <div>
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>KAP DUYGU & ETKİ SKORU</div>
            <div style={{ fontSize: "1.15rem", fontWeight: 800, marginTop: 4 }}>{data.badge}</div>
          </div>
          <SignedMetric
            value={data.impact_score}
            suffix=""
            explanation={
              data.impact_score > 0
                ? "Pozitif haber akışı"
                : data.impact_score < 0
                  ? "Negatif haber akışı"
                  : "Nötr haber akışı"
            }
          />
        </div>
        {data.summary && <div style={{ fontSize: "0.86rem", color: "var(--text-secondary)" }}>{data.summary}</div>}
        {data.bullets.length > 0 && (
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.83rem", color: "var(--text-secondary)" }}>
            {data.bullets.map((b, i) => (
              <li key={i}>{b}</li>
            ))}
          </ul>
        )}
      </section>

      <section className="card" data-tour-id="kap-table">
        <h3 className="card-title" style={{ marginBottom: 10 }}>Son KAP Bildirimleri</h3>
        {data.disclosures.length === 0 ? (
          <div style={{ fontSize: "0.83rem", color: "var(--text-muted)" }}>Son dönemde kayıtlı bildirim bulunamadı.</div>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Tarih</th>
                  <th>Kategori</th>
                  <th>Başlık</th>
                </tr>
              </thead>
              <tbody>
                {data.disclosures.map((d, i) => (
                  <tr key={i}>
                    <td>{d.date}</td>
                    <td>{d.badge || d.category}</td>
                    <td style={{ whiteSpace: "normal" }}>{d.title}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
