import React from "react";
import { RotateCcw } from "lucide-react";

export const RECHARTS_TOOLTIP_STYLE: React.CSSProperties = {
  backgroundColor: "var(--bg-surface)",
  border: "1px solid var(--border-prominent)",
  borderRadius: "9px",
  color: "var(--text-primary)",
  fontSize: "0.80rem",
  boxShadow: "0 10px 24px rgba(0,0,0,0.38)"
};

export const RECHARTS_CURSOR_STYLE = {
  fill: "var(--chart-hover)",
  stroke: "var(--border-prominent)",
  strokeWidth: 1
};

export const RECHARTS_LEGEND_STYLE: React.CSSProperties = {
  fontSize: "0.78rem",
  paddingTop: 8
};

export function formatPct(val: number): string {
  if (!Number.isFinite(val)) return "0%";
  return `${val > 0 ? "+" : ""}${val.toFixed(1)}%`;
}

export function formatTL(val: number): string {
  if (!Number.isFinite(val)) return "0 TL";
  if (Math.abs(val) >= 1_000_000) return `${(val / 1_000_000).toFixed(2)}M TL`;
  if (Math.abs(val) >= 10_000) return `${(val / 1_000).toFixed(0)}B TL`;
  return `${Math.round(val).toLocaleString("tr-TR")} TL`;
}

export function formatCompactVolume(val: number): string {
  if (!Number.isFinite(val) || val <= 0) return "0";
  if (val >= 1_000_000_000) return `${(val / 1_000_000_000).toFixed(2)}Mr`;
  if (val >= 1_000_000) return `${(val / 1_000_000).toFixed(1)}M`;
  if (val >= 1_000) return `${(val / 1_000).toFixed(0)}B`;
  return String(Math.round(val));
}

export type TooltipValueFormat = "pct" | "signedPct" | "tl" | "points" | "ratioPct" | "raw";

interface TooltipPayloadItem {
  name?: string;
  value?: number;
  color?: string;
}

export function CustomChartTooltip({
  active,
  label,
  payload,
  valueFormat = "raw"
}: {
  active?: boolean;
  label?: string | number;
  payload?: TooltipPayloadItem[];
  valueFormat?: TooltipValueFormat;
}) {
  if (!active || !payload || payload.length === 0) return null;

  const formatVal = (v: number): string => {
    if (!Number.isFinite(v)) return "—";
    if (valueFormat === "tl") return `${Math.round(v).toLocaleString("tr-TR")} TL`;
    if (valueFormat === "pct") return `%${v.toFixed(2)}`;
    if (valueFormat === "signedPct") return `${v > 0 ? "+" : ""}${v.toFixed(2)}%`;
    if (valueFormat === "points") return `${v > 0 ? "+" : ""}${v.toFixed(2)} puan`;
    if (valueFormat === "ratioPct") return `%${(v * 100).toFixed(1)}`;
    return v.toFixed(3);
  };

  return (
    <div
      style={{
        background: "var(--bg-surface)",
        border: "1px solid var(--border-prominent)",
        borderRadius: 10,
        padding: "9px 12px",
        boxShadow: "0 12px 28px rgba(0,0,0,0.42)",
        fontSize: "0.79rem",
        minWidth: 165
      }}
    >
      {label !== undefined && label !== "" && (
        <div
          style={{
            fontWeight: 700,
            color: "var(--text-primary)",
            marginBottom: 6,
            paddingBottom: 5,
            borderBottom: "1px solid var(--border-subtle)"
          }}
        >
          {typeof label === "number" && valueFormat === "ratioPct"
            ? `Tahmin: %${(label * 100).toFixed(0)}`
            : String(label)}
        </div>
      )}
      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        {payload.map((entry, idx) => (
          <div
            key={idx}
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 14,
              fontVariantNumeric: "tabular-nums"
            }}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "var(--text-secondary)" }}>
              <span
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: "50%",
                  background: entry.color || "var(--accent-primary)",
                  display: "inline-block"
                }}
              />
              {entry.name}
            </span>
            <strong style={{ color: "var(--text-primary)" }}>
              {formatVal(Number(entry.value ?? 0))}
            </strong>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ChartCard({
  title,
  subtitle,
  onReset,
  extra,
  children,
  tourId
}: {
  title: string;
  subtitle?: string;
  onReset?: () => void;
  extra?: React.ReactNode;
  children: React.ReactNode;
  tourId?: string;
}) {
  return (
    <div className="card" data-tour-id={tourId}>
      <div className="card-header">
        <div>
          <h3 className="card-title">{title}</h3>
          {subtitle && <div className="card-subtitle">{subtitle}</div>}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          {extra}
          {onReset && (
            <button type="button" className="btn btn-compact" onClick={onReset}>
              <RotateCcw size={13} />
              Sıfırla
            </button>
          )}
        </div>
      </div>
      {children}
    </div>
  );
}
