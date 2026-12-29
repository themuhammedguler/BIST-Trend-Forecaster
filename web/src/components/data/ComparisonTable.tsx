export type CellTone = "bad" | "leader" | "neutral";

export interface MetricRule {
  threshold: number;
  higherIsBetter?: boolean;
}

/**
 * Akıllı 3-durumlu kıyaslama renklendirmesi:
 * - Eşik altı kötü değer -> 'bad' (kırmızı)
 * - Eşik üstü ve grubun en iyisi (lider) -> 'leader' (yeşil)
 * - Eşik üstü iyi ama lider değil -> 'neutral' (renksiz)
 */
export function classifyComparisonCell(
  value: number | null | undefined,
  allValues: Array<number | null | undefined>,
  rule: MetricRule
): CellTone {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "neutral";
  }
  const higher = rule.higherIsBetter !== false;
  const isPassing = higher ? value >= rule.threshold : value <= rule.threshold;
  if (!isPassing) {
    return "bad";
  }
  const passingValues = allValues.filter(
    (v): v is number =>
      v !== null &&
      v !== undefined &&
      Number.isFinite(v) &&
      (higher ? v >= rule.threshold : v <= rule.threshold)
  );
  if (passingValues.length === 0) {
    return "neutral";
  }
  const best = higher ? Math.max(...passingValues) : Math.min(...passingValues);
  return Math.abs(value - best) < 1e-9 ? "leader" : "neutral";
}

export interface ComparisonColumn<T> {
  key: string;
  label: string;
  render: (row: T) => string;
  numericValue?: (row: T) => number | null | undefined;
  rule?: MetricRule;
}

export function ComparisonTable<T extends Record<string, unknown>>({
  rows,
  columns
}: {
  rows: T[];
  columns: ComparisonColumn<T>[];
}) {
  return (
    <div className="data-table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col.key}>{col.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rIdx) => (
            <tr key={rIdx}>
              {columns.map((col) => {
                let tone: CellTone = "neutral";
                if (col.numericValue && col.rule) {
                  const allVals = rows.map((r) => col.numericValue!(r));
                  tone = classifyComparisonCell(col.numericValue(row), allVals, col.rule);
                }
                const cls =
                  tone === "bad"
                    ? "cell-bad"
                    : tone === "leader"
                      ? "cell-leader"
                      : "cell-neutral";
                return (
                  <td key={col.key}>
                    <span className={cls} style={{ padding: tone === "neutral" ? 0 : "2px 7px" }}>
                      {col.render(row)}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
