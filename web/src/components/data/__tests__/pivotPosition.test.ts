import { describe, expect, it } from "vitest";
import { computePiecewisePivotPosition } from "../pivotPosition";

describe("computePiecewisePivotPosition", () => {
  const sample = {
    s2: 129.83,
    s1: 136.47,
    pivot: 140.33,
    r1: 146.97,
    r2: 150.83
  };

  it("maps 143.10 between Pivot (140.33) and R1 (146.97) to 58.3%", () => {
    const res = computePiecewisePivotPosition(143.1, sample);
    expect(res.posPct).toBeCloseTo(58.34, 1);
    expect(Number(res.posPct.toFixed(1))).toBe(58.3);
    expect(res.zoneLabel).toBe("Pivot — R1 arası");
    expect(res.abovePivot).toBe(true);
  });

  it("hits exact card centers at S2, S1, Pivot, R1, R2", () => {
    expect(computePiecewisePivotPosition(129.83, sample).posPct).toBe(10);
    expect(computePiecewisePivotPosition(136.47, sample).posPct).toBe(30);
    expect(computePiecewisePivotPosition(140.33, sample).posPct).toBe(50);
    expect(computePiecewisePivotPosition(146.97, sample).posPct).toBe(70);
    expect(computePiecewisePivotPosition(150.83, sample).posPct).toBe(90);
  });

  it("clamps out-of-bounds prices safely into [2%, 10%] and [90%, 98%]", () => {
    const low = computePiecewisePivotPosition(110.0, sample);
    expect(low.posPct).toBe(2);
    expect(low.zoneLabel).toBe("S2 altı");
    expect(low.abovePivot).toBe(false);

    const high = computePiecewisePivotPosition(175.0, sample);
    expect(high.posPct).toBe(98);
    expect(high.zoneLabel).toBe("R2 üstü");
    expect(high.abovePivot).toBe(true);
  });

  it("guards against zero division when adjacent levels are identical", () => {
    const flat = { s2: 50, s1: 50, pivot: 50, r1: 50, r2: 50 };
    const res = computePiecewisePivotPosition(50, flat);
    expect(Number.isFinite(res.posPct)).toBe(true);
  });
});
