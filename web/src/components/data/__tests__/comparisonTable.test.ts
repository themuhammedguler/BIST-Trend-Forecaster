import { describe, expect, it } from "vitest";
import { classifyComparisonCell } from "../ComparisonTable";

describe("classifyComparisonCell (3-state smart coloring)", () => {
  it("marks below threshold as bad, leader above threshold as leader, and other good values as neutral", () => {
    const values = [28.4, 19.2, 6.5];
    const rule = { threshold: 10, higherIsBetter: true };

    expect(classifyComparisonCell(28.4, values, rule)).toBe("leader");
    expect(classifyComparisonCell(19.2, values, rule)).toBe("neutral");
    expect(classifyComparisonCell(6.5, values, rule)).toBe("bad");
  });

  it("supports lowerIsBetter metrics such as Log Loss or Drawdown", () => {
    const values = [0.6903, 0.6916, 0.72];
    const rule = { threshold: 0.695, higherIsBetter: false };

    expect(classifyComparisonCell(0.6903, values, rule)).toBe("leader");
    expect(classifyComparisonCell(0.6916, values, rule)).toBe("neutral");
    expect(classifyComparisonCell(0.72, values, rule)).toBe("bad");
  });

  it("marks all bad when no value passes threshold", () => {
    const values = [0.4, 0.8];
    const rule = { threshold: 1.8, higherIsBetter: true };

    expect(classifyComparisonCell(0.4, values, rule)).toBe("bad");
    expect(classifyComparisonCell(0.8, values, rule)).toBe("bad");
  });
});
