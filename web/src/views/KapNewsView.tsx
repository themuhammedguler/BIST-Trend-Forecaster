import { useEffect, useMemo, useState } from "react";
import { apiGet } from "../api/client";
import { HighlightedText } from "../components/data/HighlightedText";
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

function classifyBadge(raw: string): { label: string; cls: string } {
  const lower = raw.toLowerCase();
  if (lower.includes("pozitif") || raw.includes("🟢")) {
    return { label: "Pozitif", cls: "pill-bull" };
  }
  if (lower.includes("negatif") || raw.includes("🔴")) {
    return { label: "Negatif", cls: "pill-bear" };
  }
  const clean = raw.replace(/[🟢🔴🟡⚪]/g, "").trim();
  return { label: clean || "Nötr", cls: "pill-neutral" };
}

export function KapNewsView({ ticker }: { ticker: string }) {
  const [data, setData] = useState<KapPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<"ALL" | "POS" | "NEU" | "NEG">("ALL");

  useEffect(() => {
    let active = true;
    setLoading(true);
    apiGet<KapPayload>(`/api/v1/ticker/${ticker}/kap`)
      .then((res) => {
        if (active) setData(res);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [ticker]);

  const filteredDisclosures = useMemo(() => {
    if (!data) return [];
    if (filter === "ALL") return data.disclosures;
    return data.disclosures.filter((d) => {
      const txt = `${d.badge} ${d.category}`.toLowerCase();
      if (filter === "POS") return txt.includes("pozitif") || txt.includes("🟢");
      if (filter === "NEG") return txt.includes("negatif") || txt.includes("🔴");
      return !txt.includes("pozitif") && !txt.includes("negatif") && !txt.includes("🟢") && !txt.includes("🔴");
    });
  }, [data, filter]);

  if (loading && (!data || data.ticker !== ticker)) {
    return (
      <div className="card stack" style={{ gap: 12, padding: "22px 24px" }}>
        <div style={{ fontWeight: 700, fontSize: "0.96rem", color: "var(--text-primary)" }}>
          {ticker} hakkında KAP bildirimleri analiz ediliyor...
        </div>
        <div className="kpi-sub">
          Son bildirimler taranıyor ve duygu puanlaması hazırlanıyor.
        </div>
        <div className="loading-progress-track" role="progressbar" aria-label="KAP analizi yükleniyor">
          <div className="loading-progress-fill" />
        </div>
      </div>
    );
  }
  if (!data) return null;

  const providerLabel =
    data.provider === "gemini"
      ? "Gemini Yapay Zeka"
      : data.provider === "rule_based"
        ? "Haber Sınıflandırıcı"
        : "KAP Arşivi";

  const meterPct = Math.min(100, Math.max(0, ((data.impact_score + 1) / 2) * 100));

  return (
    <div className={`stack ${loading ? "loading-dim" : ""}`}>
      <section className="grid-3" data-tour-id="kap-summary">
        <div className="card">
          <div className="kpi-label">KAP ETKİ ROZETİ</div>
          <div className="kpi-value" style={{ fontSize: "1.18rem" }}>{data.badge}</div>
          <div className="kpi-sub">Haber akışı yön değerlendirmesi</div>
        </div>
        <div className="card">
          <div className="kpi-label">DUYGU / ETKİ SKORU (-1 … +1)</div>
          <div style={{ margin: "8px 0" }}>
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
          <div className="progress-track">
            <div
              className="progress-fill"
              style={{
                width: `${meterPct}%`,
                background: data.impact_score > 0 ? "var(--bull)" : data.impact_score < 0 ? "var(--bear)" : "var(--warn)"
              }}
            />
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">ANALİZ MOTORU</div>
          <div className="kpi-value" style={{ fontSize: "1.12rem", color: "var(--accent-primary)" }}>{providerLabel}</div>
          <div className="kpi-sub">{data.disclosures.length} bildirim incelendi</div>
        </div>
      </section>

      {(data.summary || data.bullets.length > 0) && (
        <section className="card stack" style={{ gap: 8 }}>
          <h3 className="card-title">Temel Değerlendirme & Öne Çıkanlar</h3>
          {data.summary && (
            <div style={{ fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.65 }}>
              <HighlightedText text={data.summary} />
            </div>
          )}
          {data.bullets.length > 0 && (
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: "0.84rem", color: "var(--text-secondary)", lineHeight: 1.65 }}>
              {data.bullets.map((b, i) => (
                <li key={i}><HighlightedText text={b} /></li>
              ))}
            </ul>
          )}
        </section>
      )}

      <section className="card" data-tour-id="kap-table">
        <div className="card-header">
          <h3 className="card-title">Son KAP Bildirimleri ({filteredDisclosures.length})</h3>
          <div className="seg-group">
            {(
              [
                ["ALL", "Tümü"],
                ["POS", "Pozitif"],
                ["NEU", "Nötr"],
                ["NEG", "Negatif"]
              ] as const
            ).map(([k, lbl]) => (
              <button key={k} type="button" className={`seg-btn ${filter === k ? "active" : ""}`} onClick={() => setFilter(k)}>
                {lbl}
              </button>
            ))}
          </div>
        </div>
        {filteredDisclosures.length === 0 ? (
          <div className="kpi-sub">Bu filtreye uyan KAP bildirimi bulunamadı.</div>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Tarih</th>
                  <th>Etki</th>
                  <th>Başlık</th>
                </tr>
              </thead>
              <tbody>
                {filteredDisclosures.map((d, i) => {
                  const tag = classifyBadge(d.badge || d.category);
                  return (
                    <tr key={i}>
                      <td>{d.date}</td>
                      <td>
                        <span className={`pill-badge ${tag.cls}`}>{tag.label}</span>
                      </td>
                      <td style={{ whiteSpace: "normal" }}>{d.title}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
