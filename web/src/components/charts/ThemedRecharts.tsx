import React from "react";
import { RotateCcw } from "lucide-react";

export const RECHARTS_TOOLTIP_STYLE: React.CSSProperties = {
  backgroundColor: "var(--bg-surface)",
  border: "1px solid var(--border-prominent)",
  borderRadius: "8px",
  color: "var(--text-primary)",
  fontSize: "0.80rem",
  boxShadow: "0 8px 20px rgba(0,0,0,0.35)"
};

export const RECHARTS_CURSOR_STYLE = {
  fill: "var(--chart-hover)",
  stroke: "var(--border-prominent)",
  strokeWidth: 1
};

export function ChartCard({
  title,
  onReset,
  extra,
  children,
  tourId
}: {
  title: string;
  onReset?: () => void;
  extra?: React.ReactNode;
  children: React.ReactNode;
  tourId?: string;
}) {
  return (
    <div className="card" data-tour-id={tourId}>
      <div className="card-header">
        <h3 className="card-title">{title}</h3>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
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
