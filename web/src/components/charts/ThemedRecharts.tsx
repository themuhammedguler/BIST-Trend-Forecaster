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
  paddingTop: 6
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
