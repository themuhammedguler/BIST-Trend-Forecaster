import { describe, expect, it } from "vitest";
import { filterTickers } from "../TickerCombobox";
import type { TickerItem } from "../AppShell";

const SAMPLE: TickerItem[] = [
  { code: "AKBNK", full_code: "AKBNK.IS", sector: "Bankacılık" },
  { code: "THYAO", full_code: "THYAO.IS", sector: "Ulaştırma & Havacılık" },
  { code: "TUPRS", full_code: "TUPRS.IS", sector: "Enerji & Rafineri" },
  { code: "ASELS", full_code: "ASELS.IS", sector: "Savunma Sanayi" },
  { code: "PGSUS", full_code: "PGSUS.IS", sector: "Ulaştırma & Havacılık" }
];

describe("filterTickers", () => {
  it("returns all tickers when query is empty", () => {
    expect(filterTickers(SAMPLE, "   ")).toHaveLength(SAMPLE.length);
  });

  it("ranks prefix code matches before substring and sector matches", () => {
    const res = filterTickers(SAMPLE, "t");
    expect(res[0].code).toBe("THYAO");
    expect(res[1].code).toBe("TUPRS");
  });

  it("matches by sector case-insensitively", () => {
    const res = filterTickers(SAMPLE, "havacılık");
    expect(res.map((r) => r.code)).toEqual(["THYAO", "PGSUS"]);
  });
});
