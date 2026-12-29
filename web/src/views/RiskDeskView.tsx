import { useEffect, useState } from "react";
import { apiGet } from "../api/client";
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

export function RiskDeskView({ ticker }: { ticker: string }) {
  const [data, setData] = useState<RiskDeskPayload | null>(null);

  useEffect(() => {
    apiGet<RiskDeskPayload>(`/api/v1/ticker/${ticker}/risk-desk`).then(setData);
  }, [ticker]);

  if (!data) return <div className="card">Risk masası hesaplanıyor...</div>;

  return (
    <div className="stack">
      <section className="grid-3" data-tour-id="risk-groups">
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8 }}>Trend Gücü & İvme</h3>
          <div style={{ fontSize: "0.85rem", lineHeight: 1.7 }}>
            <div>ADX (14): <strong>{data.trend.adx ?? "—"}</strong> ({data.trend.trend_strength})</div>
            <div>Kesişim: <strong>{data.trend.cross_status}</strong></div>
            <div>SMA 50 / 200: <strong>{data.trend.sma_50} / {data.trend.sma_200} TL</strong></div>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8 }}>Destek & Direnç (Pivot)</h3>
          <div style={{ fontSize: "0.85rem", lineHeight: 1.7 }}>
            <div>R2 / R1: <strong>{data.pivot.r2} / {data.pivot.r1} TL</strong></div>
            <div>Pivot (P): <strong>{data.pivot.pivot} TL</strong></div>
            <div>S1 / S2: <strong>{data.pivot.s1} / {data.pivot.s2} TL</strong></div>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8 }}>Risk / Ödül (R:R) & Fibonacci</h3>
          <div style={{ fontSize: "0.85rem", lineHeight: 1.7 }}>
            <div>R:R Oranı: <strong>{data.risk_reward.label} (1 : {data.risk_reward.ratio ?? "—"})</strong></div>
            <div>Potansiyel Kâr / Risk: <strong>+{data.risk_reward.upside_tl} / {data.risk_reward.downside_tl} TL</strong></div>
            <div>Fib %38.2 / %50 / %61.8: <strong>{data.fibonacci.fib_382} · {data.fibonacci.fib_500} · {data.fibonacci.fib_618}</strong></div>
          </div>
        </div>
      </section>

      {data.atr_exits && (
        <section className="grid-3" data-tour-id="risk-atr">
          <div className="card" style={{ borderLeft: "4px solid var(--bear)" }}>
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>ZARAR KES (1.5× ATR)</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, margin: "6px 0" }}>{data.atr_exits.stop_loss.toFixed(2)} TL</div>
            <SignedMetric value={data.atr_exits.stop_loss_pct} explanation="Koruma eşiği" />
          </div>
          <div className="card" style={{ borderLeft: "4px solid var(--bull)" }}>
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>KÂR AL 1 (2.0× ATR)</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, margin: "6px 0" }}>{data.atr_exits.tp1.toFixed(2)} TL</div>
            <SignedMetric value={data.atr_exits.tp1_pct} explanation="İlk kâr realizasyonu" />
          </div>
          <div className="card" style={{ borderLeft: "4px solid var(--accent-secondary)" }}>
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 700 }}>KÂR AL 2 (3.0× ATR)</div>
            <div style={{ fontSize: "1.35rem", fontWeight: 800, margin: "6px 0" }}>{data.atr_exits.tp2.toFixed(2)} TL</div>
            <SignedMetric value={data.atr_exits.tp2_pct} explanation="Trend sürme hedefi" />
          </div>
        </section>
      )}

      <section className="grid-2" data-tour-id="risk-kelly">
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8 }}>Kelly Pozisyon Boyutlandırma</h3>
          <div style={{ fontSize: "1.35rem", fontWeight: 800, color: "var(--accent-primary)" }}>
            Önerilen Pay: %{data.kelly.recommended_pct}
          </div>
          <div style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginTop: 6 }}>
            Risk Düzeyi: <strong>{data.kelly.risk_level}</strong> · {data.kelly.rationale}
          </div>
        </div>
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 8 }}>Makro Göstergeler</h3>
          <div className="stack" style={{ gap: 8 }}>
            {data.macro.xu100 && (
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <strong>BIST 100 (XU100)</strong>
                <SignedMetric value={data.macro.xu100.change_pct} explanation={`${data.macro.xu100.close}`} />
              </div>
            )}
            {data.macro.usdtry && (
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <strong>USD / TRY</strong>
                <SignedMetric value={data.macro.usdtry.change_pct} explanation={`${data.macro.usdtry.close} TL`} />
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
