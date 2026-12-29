interface SignedMetricProps {
  value: number;
  suffix?: string;
  prefix?: string;
  decimals?: number;
  explanation?: string;
}

export function SignedMetric({
  value,
  suffix = "%",
  prefix = "",
  decimals = 2,
  explanation
}: SignedMetricProps) {
  const safe = Number.isFinite(value) ? value : 0;
  const tone = safe > 0 ? "signed-pos" : safe < 0 ? "signed-neg" : "signed-zero";
  const sign = safe > 0 ? "+" : "";
  const formatted = `${prefix}${sign}${safe.toFixed(decimals)}${suffix}`;

  return (
    <span className="signed-metric">
      <span className={`signed-badge ${tone}`}>{formatted}</span>
      {explanation && <span className="signed-note">{explanation}</span>}
    </span>
  );
}
