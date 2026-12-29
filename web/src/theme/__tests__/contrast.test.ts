import { describe, expect, it } from "vitest";
import { SANZO_WADA_THEMES } from "../sanzoWadaThemes";

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  const num = parseInt(clean, 16);
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(fg: string, bg: string): number {
  const l1 = relativeLuminance(fg);
  const l2 = relativeLuminance(bg);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

describe("Sanzo Wada 6-Theme Engine WCAG AA Contrast", () => {
  it("defines exactly 6 themes (4 dark + 2 light)", () => {
    expect(SANZO_WADA_THEMES).toHaveLength(6);
    expect(SANZO_WADA_THEMES.filter((t) => t.mode === "dark")).toHaveLength(4);
    expect(SANZO_WADA_THEMES.filter((t) => t.mode === "light")).toHaveLength(2);
  });

  for (const theme of SANZO_WADA_THEMES) {
    it(`meets WCAG AA (>= 4.5:1) for all semantic text pairs in theme #${theme.id}`, () => {
      const c = theme.colors;
      const pairs: Array<[string, string, string]> = [
        ["textPrimary/bgCanvas", c.textPrimary, c.bgCanvas],
        ["textPrimary/bgSurface", c.textPrimary, c.bgSurface],
        ["textSecondary/bgSurface", c.textSecondary, c.bgSurface],
        ["textMuted/bgSurface", c.textMuted, c.bgSurface],
        ["accentPrimary/bgSurface", c.accentPrimary, c.bgSurface],
        ["accentSecondary/bgSurface", c.accentSecondary, c.bgSurface],
        ["bull/bgSurface", c.bull, c.bgSurface],
        ["bear/bgSurface", c.bear, c.bgSurface],
        ["warn/bgSurface", c.warn, c.bgSurface]
      ];
      for (const [label, fg, bg] of pairs) {
        const ratio = contrastRatio(fg, bg);
        expect(ratio, `${theme.id} ${label} (${fg} on ${bg}) = ${ratio.toFixed(2)}`).toBeGreaterThanOrEqual(4.5);
      }
    });
  }
});
