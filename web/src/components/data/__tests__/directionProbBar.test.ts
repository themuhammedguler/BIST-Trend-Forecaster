import { describe, expect, it } from "vitest";
import { formatDirectionProbability } from "../DirectionProbBar";

describe("formatDirectionProbability", () => {
  it("shows rise probability when direction is UP", () => {
    const res = formatDirectionProbability(56.2, "UP");
    expect(res.headline).toBe("%56.2 ihtimalle yükseliş");
    expect(res.upPct).toBe(56.2);
    expect(res.downPct).toBe(43.8);
  });

  it("shows complement (100 - probUp) when direction is DOWN", () => {
    const res = formatDirectionProbability(46.3, "DOWN");
    expect(res.headline).toBe("%53.7 ihtimalle düşüş");
    expect(res.upPct).toBe(46.3);
    expect(res.downPct).toBe(53.7);
  });

  it("shows balanced neutral copy when direction is NEUTRAL", () => {
    const res = formatDirectionProbability(50.8, "NEUTRAL");
    expect(res.headline).toBe("Yön belirsiz · Dengeli");
    expect(res.upPct).toBe(50.8);
    expect(res.downPct).toBe(49.2);
  });

  it("shows shock guard copy when direction is SHOCK", () => {
    const res = formatDirectionProbability(54.0, "SHOCK");
    expect(res.headline).toBe("Şok Koruması · Nakit");
  });
});
