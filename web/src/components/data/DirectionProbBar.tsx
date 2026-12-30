export type SignalDirection = "UP" | "DOWN" | "NEUTRAL" | "SHOCK";

export interface FormattedDirectionProb {
  headline: string;
  colorVar: string;
  upPct: number;
  downPct: number;
}

export function formatDirectionProbability(
  probUpPct: number,
  direction: SignalDirection
): FormattedDirectionProb {
  const clampedUp = Math.min(100, Math.max(0, Number.isFinite(probUpPct) ? probUpPct : 50));
  const upPct = Number(clampedUp.toFixed(1));
  const downPct = Number((100 - upPct).toFixed(1));

  if (direction === "UP") {
    return {
      headline: `%${upPct.toFixed(1)} ihtimalle yükseliş`,
      colorVar: "var(--bull)",
      upPct,
      downPct
    };
  }
  if (direction === "DOWN") {
    return {
      headline: `%${downPct.toFixed(1)} ihtimalle düşüş`,
      colorVar: "var(--bear)",
      upPct,
      downPct
    };
  }
  if (direction === "SHOCK") {
    return {
      headline: "Şok Koruması · Nakit",
      colorVar: "var(--bear)",
      upPct,
      downPct
    };
  }
  return {
    headline: "Yön belirsiz · Dengeli",
    colorVar: "var(--warn)",
    upPct,
    downPct
  };
}

export function DirectionProbBar({
  probUpPct,
  direction,
  compact = false
}: {
  probUpPct: number;
  direction: SignalDirection;
  compact?: boolean;
}) {
  const info = formatDirectionProbability(probUpPct, direction);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 7, margin: compact ? "8px 0 10px" : "8px 0 8px" }}>
      <div
        style={{
          fontSize: compact ? "1.02rem" : "1.12rem",
          fontWeight: 800,
          color: info.colorVar,
          fontVariantNumeric: "tabular-nums",
          lineHeight: 1.25
        }}
      >
        {info.headline}
      </div>

      <div className="dual-prob-track" aria-label={`Yükseliş %${info.upPct.toFixed(1)}, Düşüş %${info.downPct.toFixed(1)}`}>
        <div className="dual-prob-up" style={{ width: `${info.upPct}%` }} />
        <div className="dual-prob-down" style={{ width: `${info.downPct}%` }} />
      </div>

      <div className="dual-prob-labels">
        <span style={{ color: "var(--bull)", fontWeight: 700 }}>
          Yükseliş %{info.upPct.toFixed(1)}
        </span>
        <span style={{ color: "var(--bear)", fontWeight: 700 }}>
          Düşüş %{info.downPct.toFixed(1)}
        </span>
      </div>
    </div>
  );
}
