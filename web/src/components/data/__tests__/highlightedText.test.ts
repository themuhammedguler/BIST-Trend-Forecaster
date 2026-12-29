import { describe, expect, it } from "vitest";
import { tokenizeSummary } from "../HighlightedText";

describe("tokenizeSummary", () => {
  it("highlights positive terms and signed gains as bull", () => {
    const tokens = tokenizeSummary("Güçlü büyüme ve +%18.5 yükseliş trendi.");
    const bullTexts = tokens.filter((t) => t.tone === "bull").map((t) => t.text);
    expect(bullTexts).toContain("Güçlü");
    expect(bullTexts).toContain("büyüme");
    expect(bullTexts).toContain("+%18.5");
    expect(bullTexts).toContain("yükseliş");
  });

  it("highlights negative terms and signed losses as bear", () => {
    const tokens = tokenizeSummary("Marjda -%4.2 daralma ve borç riski mevcut.");
    const bearTexts = tokens.filter((t) => t.tone === "bear").map((t) => t.text);
    expect(bearTexts).toContain("-%4.2");
    expect(bearTexts).toContain("daralma");
    expect(bearTexts).toContain("riski");
  });

  it("highlights key ratios and metrics as accent", () => {
    const tokens = tokenizeSummary("F/K 8.4x ve ROE %21.5 seviyesinde.");
    const accentTexts = tokens.filter((t) => t.tone === "accent").map((t) => t.text);
    expect(accentTexts).toContain("F/K");
    expect(accentTexts).toContain("8.4x");
    expect(accentTexts).toContain("ROE");
    expect(accentTexts).toContain("%21.5");
  });
});
