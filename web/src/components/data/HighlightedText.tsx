import React from "react";

export type HighlightTone = "plain" | "bull" | "bear" | "accent" | "emphasis";

export interface HighlightToken {
  text: string;
  tone: HighlightTone;
}

const BULL_TERMS = [
  "güvenli bölge",
  "golden cross",
  "yükseliş",
  "güçlü",
  "pozitif",
  "artış",
  "büyüme",
  "genişleyen",
  "kârlı",
  "karlı",
  "cazip",
  "lider",
  "destekliyor",
  "üzerinde",
  "alım",
  "sağlıklı",
  "iskontolu",
  "dirençli",
  "iyimser"
];

const BEAR_TERMS = [
  "death cross",
  "aşırı alım",
  "yüksek borç",
  "stres bölgesi",
  "düşüş",
  "zayıf",
  "negatif",
  "azalış",
  "daralma",
  "baskı",
  "stres",
  "risk",
  "gerisinde",
  "kırılgan",
  "zarar",
  "şok",
  "temkinli",
  "pahalı",
  "satış"
];

const METRIC_TERMS = [
  "BIST 100",
  "Altman Z",
  "SMA 200",
  "SMA 50",
  "PD/DD",
  "F/K",
  "FAVÖK",
  "EBITDA",
  "ROE",
  "ROA",
  "DCF",
  "RSI",
  "MACD",
  "PPF"
];

const EMPHASIS_PHRASES = [
  "belirgin bir yön teyidi bulunmuyor\\.?"
];

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

const COMBINED_REGEX = new RegExp(
  [
    // Explicit underlined bold emphasis phrases
    `(?<emphasis>(?:${EMPHASIS_PHRASES.join("|")}))`,
    // Signed numbers / percentages: +%18.5, +12.4%, -%5.4, -3.2%
    "(?<signed>[+-](?:%\\d+(?:[.,]\\d+)?|\\d+(?:[.,]\\d+)?%))",
    // Unsigned percentages, TL amounts, multipliers: %21.8, 18.5%, 145.20 TL, 1.90x
    "(?<num>%\\d+(?:[.,]\\d+)?|\\d+(?:[.,]\\d+)?%|\\d+(?:[.,]\\d+)?\\s*(?:Milyon\\s+TL|M\\s+TL|TL|x)\\b)",
    // Bullish Turkish cues
    `(?<bull>(?:${BULL_TERMS.map(escapeRegex).join("|")})[a-zçğıöşüA-ZÇĞİÖŞÜ]*)`,
    // Bearish Turkish cues
    `(?<bear>(?:${BEAR_TERMS.map(escapeRegex).join("|")})[a-zçğıöşüA-ZÇĞİÖŞÜ]*)`,
    // Key financial acronyms
    `(?<metric>\\b(?:${METRIC_TERMS.map(escapeRegex).join("|")})\\b)`
  ].join("|"),
  "gi"
);

export function tokenizeSummary(text: string): HighlightToken[] {
  if (!text) return [];
  const tokens: HighlightToken[] = [];
  let lastIndex = 0;

  for (const match of text.matchAll(COMBINED_REGEX)) {
    const start = match.index ?? 0;
    const raw = match[0];
    if (start > lastIndex) {
      tokens.push({ text: text.slice(lastIndex, start), tone: "plain" });
    }
    const groups = match.groups ?? {};
    let tone: HighlightTone = "plain";
    if (groups.emphasis) {
      tone = "emphasis";
    } else if (groups.signed) {
      tone = raw.startsWith("+") ? "bull" : "bear";
    } else if (groups.bull) {
      tone = "bull";
    } else if (groups.bear) {
      tone = "bear";
    } else if (groups.num || groups.metric) {
      tone = "accent";
    }
    tokens.push({ text: raw, tone });
    lastIndex = start + raw.length;
  }

  if (lastIndex < text.length) {
    tokens.push({ text: text.slice(lastIndex), tone: "plain" });
  }
  return tokens;
}

const TONE_STYLE: Record<Exclude<HighlightTone, "plain">, React.CSSProperties> = {
  bull: { color: "var(--bull)", fontWeight: 700 },
  bear: { color: "var(--bear)", fontWeight: 700 },
  accent: { color: "var(--accent-primary)", fontWeight: 700 },
  emphasis: {
    color: "var(--text-primary)",
    fontWeight: 700,
    textDecoration: "underline",
    textUnderlineOffset: "3px"
  }
};

export function HighlightedText({ text, className }: { text: string; className?: string }) {
  const tokens = tokenizeSummary(text);
  return (
    <span className={className}>
      {tokens.map((tok, i) =>
        tok.tone === "plain" ? (
          <React.Fragment key={i}>{tok.text}</React.Fragment>
        ) : (
          <strong key={i} style={TONE_STYLE[tok.tone]}>
            {tok.text}
          </strong>
        )
      )}
    </span>
  );
}
