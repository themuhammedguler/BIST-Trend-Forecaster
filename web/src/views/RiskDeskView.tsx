import { useEffect, useState } from "react";
import { apiGet } from "../api/client";
import { HighlightedText } from "../components/data/HighlightedText";
import { PIVOT_ANCHORS, computePiecewisePivotPosition } from "../components/data/pivotPosition";
import { SignedMetric } from "../components/data/SignedMetric";

interface RiskDeskPayload {
  ticker: string;
  current_price: number;
  trend: { adx: number | null; trend_strength: string; cross_status: string; sma_50: number; sma_200: number };
  pivot: { r2: number | null; r1: number | null; pivot: number | null; s1: number | null; s2: number | null };
  risk_reward: { ratio: number | null; label: string; upside_tl: number; downside_tl: number };
  fibonacci: { fib_382: number; fib_500: number; fib_618: number };
  atr_exits: {
    atr_14: number;
    stop_loss: number;
    stop_loss_pct: number;
    tp1: number;
    tp1_pct: number;
    tp2: number;
    tp2_pct: number;
  } | null;
  patterns: Array<{ name: string; signal: string; description: string }>;
  macro: { xu100?: { close: number; change_pct: number }; usdtry?: { close: number; change_pct: number } };
  kelly: { recommended_pct: number; full_kelly_pct: number; risk_level: string; rationale: string };
}

function pctDiff(target: number | null, curr: number): string {
  if (target === null || curr <= 0) return "";
  const diff = ((target - curr) / curr) * 100;
  return `${diff >= 0 ? "+" : ""}${diff.toFixed(1)}%`;
}

export function RiskDeskView({ ticker }: { ticker: string }) {
  const [data, setData] = useState<RiskDeskPayload | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    apiGet<RiskDeskPayload>(`/api/v1/ticker/${ticker}/risk-desk`)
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

  if (!data) return <div className="card kpi-sub">Risk masası hesaplanıyor...</div>;

  const isGolden = data.trend.cross_status.toLowerCase().includes("golden");
  const rrPill =
    data.risk_reward.label === "CAZİP"
      ? "pill-bull"
      : data.risk_reward.label === "ZAYIF"
        ? "pill-bear"
        : "pill-warn";

  const pivotPos = computePiecewisePivotPosition(data.current_price, data.pivot);
  const pricePosPct = pivotPos.posPct;
  const fillLeftPct = Math.min(50, pricePosPct);
  const fillWidthPct = Math.abs(pricePosPct - 50);
  const fillColor = pivotPos.abovePivot === false ? "var(--bear)" : "var(--bull)";
  const tooltipLeftPct = Math.min(88, Math.max(12, pricePosPct));

  return (
    <div className={`stack ${loading ? "loading-dim" : ""}`}>
      <section className="card">
        <div className="card-header">
          <h3 className="card-title">{data.ticker} Fiyat Konum Haritası (Destek — Pivot — Direnç)</h3>
          <span className="pill-badge pill-neutral">
            Son Fiyat: <strong>{data.current_price.toFixed(2)} TL</strong>
          </span>
        </div>
        <div style={{ padding: "32px 0 6px" }}>
          <div style={{ position: "relative", height: 8, borderRadius: 999, background: "var(--bg-elevated)" }}>
            {/* Pivot (%50) -> Mevcut Fiyat Vurgu Şeridi */}
            {fillWidthPct > 0.2 && (
              <div
                style={{
                  position: "absolute",
                  left: `${fillLeftPct}%`,
                  width: `${fillWidthPct}%`,
                  height: "100%",
                  borderRadius: 999,
                  background: fillColor,
                  opacity: 0.78
                }}
              />
            )}

            {/* 5 Kart Merkezi İçin Referans Noktaları (%10, %30, %50, %70, %90) */}
            {PIVOT_ANCHORS.map((anchor) => {
              const isPivot = anchor.key === "pivot";
              return (
                <div
                  key={anchor.key}
                  title={`${anchor.label} (%${anchor.pct})`}
                  style={{
                    position: "absolute",
                    left: `${anchor.pct}%`,
                    top: isPivot ? -4 : -2,
                    transform: "translateX(-50%)",
                    width: isPivot ? 2.5 : 2,
                    height: isPivot ? 16 : 12,
                    borderRadius: 999,
                    background: isPivot ? "var(--accent-primary)" : "var(--border-prominent)",
                    opacity: isPivot ? 0.95 : 0.8
                  }}
                />
              );
            })}

            {/* Fiyat İşaretçisi Üst Etiketi (Tooltip / Rozet) */}
            <div
              style={{
                position: "absolute",
                left: `${tooltipLeftPct}%`,
                top: -30,
                transform: "translateX(-50%)",
                background: "var(--bg-elevated)",
                border: "1px solid var(--border-prominent)",
                borderRadius: 6,
                padding: "2px 8px",
                fontSize: "0.73rem",
                fontWeight: 600,
                color: "var(--text-primary)",
                whiteSpace: "nowrap",
                fontVariantNumeric: "tabular-nums",
                pointerEvents: "none"
              }}
            >
              <strong>{data.current_price.toFixed(2)} TL</strong>
              <span style={{ color: "var(--text-secondary)", marginLeft: 5 }}>· {pivotPos.zoneLabel}</span>
            </div>

            {/* Mevcut Fiyat İşaretçisi (Turuncu Halka) */}
            <div
              title={`${data.current_price.toFixed(2)} TL · ${pivotPos.zoneLabel} (%${pricePosPct.toFixed(1)})`}
              style={{
                position: "absolute",
                left: `${pricePosPct}%`,
                top: -6,
                transform: "translateX(-50%)",
                width: 20,
                height: 20,
                borderRadius: "50%",
                background: "var(--bg-surface)",
                border: "3px solid var(--accent-primary)",
                boxShadow: "0 0 0 2px rgba(0, 0, 0, 0.28)",
                cursor: "default"
              }}
            />
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(5, minmax(0, 1fr))",
              gap: 10,
              marginTop: 16,
              fontVariantNumeric: "tabular-nums"
            }}
          >
            {(
              [
                ["S2", "Destek 2", data.pivot.s2, "var(--bull)"],
                ["S1", "Destek 1", data.pivot.s1, "var(--bull)"],
                ["Pivot", "Denge", data.pivot.pivot, "var(--accent-primary)"],
                ["R1", "Direnç 1", data.pivot.r1, "var(--bear)"],
                ["R2", "Direnç 2", data.pivot.r2, "var(--bear)"]
              ] as Array<[string, string, number | null, string]>
            ).map(([code, sub, val, accent]) => (
              <div
                key={code}
                style={{
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border-subtle)",
                  borderTop: `2px solid ${accent}`,
                  borderRadius: 10,
                  padding: "9px 11px",
                  display: "flex",
                  flexDirection: "column",
                  gap: 3
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span style={{ fontSize: "0.78rem", fontWeight: 700, color: accent, letterSpacing: "0.02em" }}>
                    {code}
                  </span>
                  <span style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
                    {val !== null ? pctDiff(val, data.current_price) : sub}
                  </span>
                </div>
                <div style={{ fontSize: "1.02rem", fontWeight: 700, color: "var(--text-primary)" }}>
                  {val !== null ? `${val.toFixed(2)} TL` : "—"}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="grid-3" data-tour-id="risk-groups">
        <div className="card stack" style={{ gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h3 className="card-title">Trend Gücü & İvme</h3>
            <span className={`pill-badge ${isGolden ? "pill-bull" : "pill-bear"}`}>
              {isGolden ? "Golden Cross" : "Death Cross"}
            </span>
          </div>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.82rem", marginBottom: 5 }}>
              <span>ADX (14): <strong>{data.trend.adx ?? "—"}</strong></span>
              <span style={{ color: "var(--accent-primary)", fontWeight: 700 }}>{data.trend.trend_strength}</span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${Math.min(100, ((data.trend.adx ?? 20) / 50) * 100)}%`, background: "var(--accent-primary)" }}
              />
            </div>
          </div>
          <div className="kpi-sub">SMA 50: <strong>{data.trend.sma_50} TL</strong> ({pctDiff(data.trend.sma_50, data.current_price)})</div>
          <div className="kpi-sub">SMA 200: <strong>{data.trend.sma_200} TL</strong> ({pctDiff(data.trend.sma_200, data.current_price)})</div>
        </div>

        <div className="card stack" style={{ gap: 7 }}>
          <h3 className="card-title">Pivot Destek & Direnç</h3>
          {(
            [
              ["Direnç 2 (R2)", data.pivot.r2, "var(--bear)"],
              ["Direnç 1 (R1)", data.pivot.r1, "var(--bear)"],
              ["Pivot (P)", data.pivot.pivot, "var(--accent-primary)"],
              ["Destek 1 (S1)", data.pivot.s1, "var(--bull)"],
              ["Destek 2 (S2)", data.pivot.s2, "var(--bull)"]
            ] as Array<[string, number | null, string]>
          ).map(([lbl, val, col]) => (
            <div key={lbl} style={{ display: "flex", justifyContent: "space-between", fontSize: "0.83rem", fontVariantNumeric: "tabular-nums" }}>
              <span style={{ color: "var(--text-secondary)" }}>{lbl}</span>
              <strong style={{ color: col }}>
                {val !== null ? `${val.toFixed(2)} TL` : "—"} ({pctDiff(val, data.current_price)})
              </strong>
            </div>
          ))}
        </div>

        <div className="card stack" style={{ gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h3 className="card-title">Risk / Ödül & Fibonacci</h3>
            <span className={`pill-badge ${rrPill}`}>{data.risk_reward.label}</span>
          </div>
          <div className="kpi-value" style={{ fontSize: "1.26rem", margin: 0 }}>
            1 : {data.risk_reward.ratio ?? "—"}
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.80rem", fontVariantNumeric: "tabular-nums" }}>
            <span style={{ color: "var(--bull)", fontWeight: 700 }}>Ödül (R1): +{data.risk_reward.upside_tl} TL</span>
            <span style={{ color: "var(--bear)", fontWeight: 700 }}>Risk (S1): {data.risk_reward.downside_tl} TL</span>
          </div>
          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 9, fontSize: "0.79rem", color: "var(--text-secondary)", fontVariantNumeric: "tabular-nums" }}>
            Fib %38.2: <strong>{data.fibonacci.fib_382}</strong> · %50: <strong>{data.fibonacci.fib_500}</strong> · %61.8: <strong>{data.fibonacci.fib_618}</strong>
          </div>
        </div>
      </section>

      {data.atr_exits && (
        <section className="grid-3" data-tour-id="risk-atr">
          <div className="card">
            <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
              <span className="status-dot dot-bear" />
              <span className="kpi-label">ZARAR KES (1.5× ATR · {data.atr_exits.atr_14} TL)</span>
            </div>
            <div className="kpi-value">{data.atr_exits.stop_loss.toFixed(2)} TL</div>
            <SignedMetric value={data.atr_exits.stop_loss_pct} explanation="Koruma eşiği" />
          </div>
          <div className="card">
            <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
              <span className="status-dot dot-bull" />
              <span className="kpi-label">KÂR AL 1 (2.0× ATR)</span>
            </div>
            <div className="kpi-value">{data.atr_exits.tp1.toFixed(2)} TL</div>
            <SignedMetric value={data.atr_exits.tp1_pct} explanation="İlk kâr realizasyonu" />
          </div>
          <div className="card">
            <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
              <span className="status-dot dot-bull" />
              <span className="kpi-label">KÂR AL 2 (3.0× ATR)</span>
            </div>
            <div className="kpi-value">{data.atr_exits.tp2.toFixed(2)} TL</div>
            <SignedMetric value={data.atr_exits.tp2_pct} explanation="Trend sürme hedefi" />
          </div>
        </section>
      )}

      <section className="grid-3" data-tour-id="risk-kelly">
        <div className="card stack" style={{ gap: 9 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h3 className="card-title">Kelly Sermaye Tahsisi</h3>
            <span className="pill-badge pill-neutral">{data.kelly.risk_level}</span>
          </div>
          <div className="kpi-value" style={{ color: "var(--accent-primary)", margin: 0 }}>
            %{data.kelly.recommended_pct}
          </div>
          <div className="progress-track">
            <div
              className="progress-fill"
              style={{ width: `${Math.min(100, data.kelly.recommended_pct * 4)}%`, background: "var(--accent-primary)" }}
            />
          </div>
          <div className="kpi-sub"><HighlightedText text={data.kelly.rationale} /></div>
        </div>

        <div className="card stack" style={{ gap: 8 }}>
          <h3 className="card-title">Mum Formasyonları</h3>
          {data.patterns.length === 0 ? (
            <div className="kpi-sub">Son mumlarda belirgin dönüş formasyonu tespit edilmedi.</div>
          ) : (
            data.patterns.map((p, i) => (
              <div key={i} style={{ fontSize: "0.82rem", borderBottom: "1px solid var(--border-subtle)", paddingBottom: 6 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{p.name}</strong>
                  <span className="pill-badge pill-neutral">{p.signal}</span>
                </div>
                <div className="kpi-sub" style={{ marginTop: 2 }}><HighlightedText text={p.description} /></div>
              </div>
            ))
          )}
        </div>

        <div className="card stack" style={{ gap: 10 }}>
          <h3 className="card-title">Makro Piyasa Göstergeleri</h3>
          {data.macro.xu100 && (
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong>BIST 100 (XU100)</strong>
              <SignedMetric value={data.macro.xu100.change_pct} explanation={`${data.macro.xu100.close}`} />
            </div>
          )}
          {data.macro.usdtry && (
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong>USD / TRY</strong>
              <SignedMetric value={data.macro.usdtry.change_pct} explanation={`${data.macro.usdtry.close} TL`} />
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
