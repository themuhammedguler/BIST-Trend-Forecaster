export interface ShapItem {
  feature: string;
  label: string;
  impact_pct: number;
}

export function ShapImpactList({
  baseProbPct,
  finalProbPct,
  items
}: {
  baseProbPct: number;
  finalProbPct: number;
  items: ShapItem[];
}) {
  const mainItems = items.filter((item) => item.feature !== "other");
  const otherItem = items.find((item) => item.feature === "other");
  const maxAbs = Math.max(1.0, ...items.map((i) => Math.abs(i.impact_pct)));

  const renderRow = (item: ShapItem, isOther = false) => {
    const isPos = item.impact_pct >= 0;
    // Maksimum %38 genişlik: her iki uçta etiket için %12 güvenli boşluk bırakır
    const magPct = Math.min(38, Math.max(1.5, (Math.abs(item.impact_pct) / maxAbs) * 38));
    const formattedVal = `${item.impact_pct > 0 ? "+" : ""}${item.impact_pct.toFixed(1)} puan`;

    return (
      <div key={item.feature} className={`shap-row ${isOther ? "shap-row-other" : ""}`}>
        <span className="shap-label" title={item.label}>
          {item.label}
        </span>
        <div className="shap-bar-track" aria-label={`${item.label}: ${formattedVal}`}>
          <div className="shap-center-axis" />
          {isPos ? (
            <>
              <div className="shap-bar-pos" style={{ width: `${magPct}%` }} />
              <span
                className="shap-tip-label"
                style={{ left: `calc(50% + ${magPct}% + 8px)`, color: "var(--bull)" }}
              >
                {formattedVal}
              </span>
            </>
          ) : (
            <>
              <div className="shap-bar-neg" style={{ width: `${magPct}%` }} />
              <span
                className="shap-tip-label"
                style={{ right: `calc(50% + ${magPct}% + 8px)`, color: "var(--bear)" }}
              >
                {formattedVal}
              </span>
            </>
          )}
        </div>
      </div>
    );
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <h3 className="card-title">Model Neden Bu Kararı Verdi?</h3>
        <span className="pill-badge pill-neutral" style={{ fontVariantNumeric: "tabular-nums" }}>
          Yükseliş İht.: Baz %{baseProbPct.toFixed(1)} → %{finalProbPct.toFixed(1)}
        </span>
      </div>

      <div className="shap-axis-legend">
        <span style={{ color: "var(--bear)" }}>← Aşağı Çeken</span>
        <span style={{ color: "var(--bull)" }}>Yukarı Taşıyan →</span>
      </div>

      <div className="shap-list">
        {mainItems.map((item) => renderRow(item, false))}
        {otherItem && renderRow(otherItem, true)}
      </div>
    </div>
  );
}
