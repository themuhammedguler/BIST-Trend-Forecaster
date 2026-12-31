export interface PivotLevelsInput {
  s2: number | null;
  s1: number | null;
  pivot: number | null;
  r1: number | null;
  r2: number | null;
}

export interface PivotPositionResult {
  posPct: number;
  zoneLabel: string;
  abovePivot: boolean | null;
}

export const PIVOT_ANCHORS = [
  { key: "s2", label: "S2", pct: 10 },
  { key: "s1", label: "S1", pct: 30 },
  { key: "pivot", label: "Pivot", pct: 50 },
  { key: "r1", label: "R1", pct: 70 },
  { key: "r2", label: "R2", pct: 90 }
] as const;

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

/**
 * 5 eşit genişlikli kartın merkezlerine (S2=%10, S1=%30, Pivot=%50, R1=%70, R2=%90)
 * göre parçalı (piecewise) fiyat konum haritalaması yapar.
 */
export function computePiecewisePivotPosition(
  price: number,
  levels: PivotLevelsInput
): PivotPositionResult {
  const { s2, s1, pivot, r1, r2 } = levels;
  const abovePivot = pivot !== null && Number.isFinite(pivot) ? price >= pivot : null;

  const validPoints: Array<{ label: string; pct: number; val: number }> = [];
  for (const a of PIVOT_ANCHORS) {
    const val = levels[a.key];
    if (val !== null && Number.isFinite(val)) {
      validPoints.push({ label: a.label, pct: a.pct, val });
    }
  }

  if (validPoints.length < 2 || !Number.isFinite(price)) {
    return { posPct: 50, zoneLabel: "Pivot Bölgesi", abovePivot };
  }

  // Sıralı seviye kontrolü (S2 <= S1 <= Pivot <= R1 <= R2)
  const pts = [...validPoints].sort((a, b) => a.val - b.val);
  const first = pts[0];
  const last = pts[pts.length - 1];

  // Alt uç (price < S2)
  if (price < first.val) {
    const refStep =
      s2 !== null && s1 !== null && Math.abs(s1 - s2) > 1e-9
        ? Math.abs(s1 - s2)
        : Math.max(0.01, Math.abs(last.val - first.val) / 4);
    const ratio = (first.val - price) / refStep;
    const posPct = clamp(first.pct - ratio * (first.pct - 2), 2, first.pct);
    return {
      posPct: Number(posPct.toFixed(2)),
      zoneLabel: `${first.label} altı`,
      abovePivot
    };
  }

  // Üst uç (price > R2)
  if (price > last.val) {
    const refStep =
      r2 !== null && r1 !== null && Math.abs(r2 - r1) > 1e-9
        ? Math.abs(r2 - r1)
        : Math.max(0.01, Math.abs(last.val - first.val) / 4);
    const ratio = (price - last.val) / refStep;
    const posPct = clamp(last.pct + ratio * (98 - last.pct), last.pct, 98);
    return {
      posPct: Number(posPct.toFixed(2)),
      zoneLabel: `${last.label} üstü`,
      abovePivot
    };
  }

  // İç parçalı aralıklar [L_i, L_{i+1}]
  for (let i = 0; i < pts.length - 1; i++) {
    const lo = pts[i];
    const hi = pts[i + 1];
    if (price >= lo.val && price <= hi.val) {
      const span = hi.val - lo.val;
      if (Math.abs(span) < 1e-9) {
        return {
          posPct: Number(((lo.pct + hi.pct) / 2).toFixed(2)),
          zoneLabel: `${lo.label} — ${hi.label} arası`,
          abovePivot
        };
      }
      const posPct = lo.pct + ((price - lo.val) / span) * (hi.pct - lo.pct);
      return {
        posPct: Number(posPct.toFixed(2)),
        zoneLabel: `${lo.label} — ${hi.label} arası`,
        abovePivot
      };
    }
  }

  return { posPct: 50, zoneLabel: "Pivot Bölgesi", abovePivot };
}
