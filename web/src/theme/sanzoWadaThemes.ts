export type ThemeMode = "dark" | "light";

export interface SanzoWadaTheme {
  id: "294" | "172" | "145" | "063" | "318" | "089" | "219";
  name: string;
  mode: ThemeMode;
  swatches: [string, string, string];
  colors: {
    bgCanvas: string;
    bgSurface: string;
    bgElevated: string;
    borderSubtle: string;
    borderProminent: string;
    textPrimary: string;
    textSecondary: string;
    textMuted: string;
    accentPrimary: string;
    accentSecondary: string;
    bull: string;
    bear: string;
    warn: string;
    bullBg: string;
    bearBg: string;
    warnBg: string;
    accentBg: string;
    chartGrid: string;
    chartHover: string;
  };
}

export const SANZO_WADA_THEMES: SanzoWadaTheme[] = [
  {
    id: "294",
    name: "#294 Çivit & Okr",
    mode: "dark",
    swatches: ["#0E141B", "#E0A960", "#75BCC2"],
    colors: {
      bgCanvas: "#0E141B",
      bgSurface: "#161F28",
      bgElevated: "#1F2B37",
      borderSubtle: "#2D3E4E",
      borderProminent: "#4C6A82",
      textPrimary: "#F2EDE4",
      textSecondary: "#D6CFC2",
      textMuted: "#A5B2AD",
      accentPrimary: "#E0A960",
      accentSecondary: "#75BCC2",
      bull: "#6AC092",
      bear: "#F08375",
      warn: "#E8B45A",
      bullBg: "rgba(106, 192, 146, 0.16)",
      bearBg: "rgba(240, 131, 117, 0.16)",
      warnBg: "rgba(232, 180, 90, 0.16)",
      accentBg: "rgba(224, 169, 96, 0.16)",
      chartGrid: "#22303D",
      chartHover: "rgba(117, 188, 194, 0.16)"
    }
  },
  {
    id: "172",
    name: "#172 Sumi & Zinober",
    mode: "dark",
    swatches: ["#121316", "#EA856C", "#7BC2A0"],
    colors: {
      bgCanvas: "#121316",
      bgSurface: "#1A1C21",
      bgElevated: "#23262D",
      borderSubtle: "#323640",
      borderProminent: "#545B6B",
      textPrimary: "#F3EFEA",
      textSecondary: "#D2CCC3",
      textMuted: "#A6AAB3",
      accentPrimary: "#EA856C",
      accentSecondary: "#7BC2A0",
      bull: "#7BC2A0",
      bear: "#F28778",
      warn: "#E7B765",
      bullBg: "rgba(123, 194, 160, 0.16)",
      bearBg: "rgba(242, 135, 120, 0.16)",
      warnBg: "rgba(231, 183, 101, 0.16)",
      accentBg: "rgba(234, 133, 108, 0.16)",
      chartGrid: "#262A32",
      chartHover: "rgba(234, 133, 108, 0.16)"
    }
  },
  {
    id: "145",
    name: "#145 Gece Ormanı",
    mode: "dark",
    swatches: ["#0D1614", "#E2B666", "#6FC2B6"],
    colors: {
      bgCanvas: "#0D1614",
      bgSurface: "#14221F",
      bgElevated: "#1C2F2B",
      borderSubtle: "#2A433D",
      borderProminent: "#466E64",
      textPrimary: "#F0EFE9",
      textSecondary: "#CCD5CE",
      textMuted: "#9DB5AD",
      accentPrimary: "#E2B666",
      accentSecondary: "#6FC2B6",
      bull: "#72C89C",
      bear: "#F0887C",
      warn: "#E8BA67",
      bullBg: "rgba(114, 200, 156, 0.16)",
      bearBg: "rgba(240, 136, 124, 0.16)",
      warnBg: "rgba(232, 186, 103, 0.16)",
      accentBg: "rgba(226, 182, 102, 0.16)",
      chartGrid: "#1F3530",
      chartHover: "rgba(111, 194, 182, 0.16)"
    }
  },
  {
    id: "063",
    name: "#063 Gece Eriği",
    mode: "dark",
    swatches: ["#13101B", "#E6B566", "#7CC0CC"],
    colors: {
      bgCanvas: "#13101B",
      bgSurface: "#1C1727",
      bgElevated: "#262035",
      borderSubtle: "#382F4D",
      borderProminent: "#5B4D7A",
      textPrimary: "#F3EEF7",
      textSecondary: "#D4CBE0",
      textMuted: "#ABA1BC",
      accentPrimary: "#E6B566",
      accentSecondary: "#7CC0CC",
      bull: "#73C59B",
      bear: "#F2878D",
      warn: "#EBB968",
      bullBg: "rgba(115, 197, 155, 0.16)",
      bearBg: "rgba(242, 135, 141, 0.16)",
      warnBg: "rgba(235, 185, 104, 0.16)",
      accentBg: "rgba(230, 181, 102, 0.16)",
      chartGrid: "#292238",
      chartHover: "rgba(124, 192, 204, 0.16)"
    }
  },
  {
    id: "318",
    name: "#318 Lacivert Mercan",
    mode: "dark",
    swatches: ["#0E1521", "#EC986E", "#6CC09A"],
    colors: {
      bgCanvas: "#0E1521",
      bgSurface: "#162030",
      bgElevated: "#1F2D42",
      borderSubtle: "#2E415C",
      borderProminent: "#4E6C94",
      textPrimary: "#F0F2F5",
      textSecondary: "#CBD4E1",
      textMuted: "#A0AFC4",
      accentPrimary: "#EC986E",
      accentSecondary: "#6CC09A",
      bull: "#6CC09A",
      bear: "#F28579",
      warn: "#EBB864",
      bullBg: "rgba(108, 192, 154, 0.16)",
      bearBg: "rgba(242, 133, 121, 0.16)",
      warnBg: "rgba(235, 184, 100, 0.16)",
      accentBg: "rgba(236, 152, 110, 0.16)",
      chartGrid: "#223147",
      chartHover: "rgba(236, 152, 110, 0.16)"
    }
  },
  {
    id: "089",
    name: "#089 Washi Kâğıdı (Açık)",
    mode: "light",
    swatches: ["#F6F2E9", "#965A16", "#1F656D"],
    colors: {
      bgCanvas: "#F6F2E9",
      bgSurface: "#FFFFFF",
      bgElevated: "#EDE7DA",
      borderSubtle: "#D4CBB8",
      borderProminent: "#80735D",
      textPrimary: "#1B2632",
      textSecondary: "#3A4652",
      textMuted: "#535C66",
      accentPrimary: "#8F5412",
      accentSecondary: "#1D6169",
      bull: "#186743",
      bear: "#A62B20",
      warn: "#875408",
      bullBg: "rgba(24, 103, 67, 0.11)",
      bearBg: "rgba(166, 43, 32, 0.11)",
      warnBg: "rgba(135, 84, 8, 0.11)",
      accentBg: "rgba(143, 84, 18, 0.12)",
      chartGrid: "#E4DDD0",
      chartHover: "rgba(29, 97, 105, 0.10)"
    }
  },
  {
    id: "219",
    name: "#219 Mineral Sis (Açık)",
    mode: "light",
    swatches: ["#EEF3F1", "#8A5218", "#1C646B"],
    colors: {
      bgCanvas: "#EEF3F1",
      bgSurface: "#FFFFFF",
      bgElevated: "#E1EAE6",
      borderSubtle: "#C2D1CB",
      borderProminent: "#637C73",
      textPrimary: "#142320",
      textSecondary: "#314540",
      textMuted: "#485C57",
      accentPrimary: "#8A5016",
      accentSecondary: "#1B6168",
      bull: "#186642",
      bear: "#A52B23",
      warn: "#865209",
      bullBg: "rgba(24, 102, 66, 0.11)",
      bearBg: "rgba(165, 43, 35, 0.11)",
      warnBg: "rgba(134, 82, 9, 0.11)",
      accentBg: "rgba(138, 80, 22, 0.12)",
      chartGrid: "#D7E2DD",
      chartHover: "rgba(27, 97, 104, 0.10)"
    }
  }
];

export const DEFAULT_THEME_ID: SanzoWadaTheme["id"] = "294";

export function getThemeById(id: string | null | undefined): SanzoWadaTheme {
  return SANZO_WADA_THEMES.find((t) => t.id === id) ?? SANZO_WADA_THEMES[0];
}
