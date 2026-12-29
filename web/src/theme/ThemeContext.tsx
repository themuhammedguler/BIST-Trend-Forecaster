import React, { createContext, useContext, useEffect, useMemo, useState } from "react";
import {
  DEFAULT_THEME_ID,
  getThemeById,
  SANZO_WADA_THEMES,
  type SanzoWadaTheme
} from "./sanzoWadaThemes";

interface ThemeContextValue {
  theme: SanzoWadaTheme;
  themes: SanzoWadaTheme[];
  setThemeId: (id: SanzoWadaTheme["id"]) => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);
const STORAGE_KEY = "bist_theme_id";

function applyThemeCssVars(theme: SanzoWadaTheme): void {
  const root = document.documentElement;
  root.dataset.theme = theme.id;
  root.dataset.mode = theme.mode;
  const c = theme.colors;
  root.style.setProperty("--bg-canvas", c.bgCanvas);
  root.style.setProperty("--bg-surface", c.bgSurface);
  root.style.setProperty("--bg-elevated", c.bgElevated);
  root.style.setProperty("--border-subtle", c.borderSubtle);
  root.style.setProperty("--border-prominent", c.borderProminent);
  root.style.setProperty("--text-primary", c.textPrimary);
  root.style.setProperty("--text-secondary", c.textSecondary);
  root.style.setProperty("--text-muted", c.textMuted);
  root.style.setProperty("--accent-primary", c.accentPrimary);
  root.style.setProperty("--accent-secondary", c.accentSecondary);
  root.style.setProperty("--bull", c.bull);
  root.style.setProperty("--bear", c.bear);
  root.style.setProperty("--warn", c.warn);
  root.style.setProperty("--bull-bg", c.bullBg);
  root.style.setProperty("--bear-bg", c.bearBg);
  root.style.setProperty("--warn-bg", c.warnBg);
  root.style.setProperty("--accent-bg", c.accentBg);
  root.style.setProperty("--chart-grid", c.chartGrid);
  root.style.setProperty("--chart-hover", c.chartHover);

  const metaTheme = document.querySelector('meta[name="theme-color"]');
  if (metaTheme) {
    metaTheme.setAttribute("content", c.bgCanvas);
  }
}

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [themeId, setThemeIdState] = useState<SanzoWadaTheme["id"]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return getThemeById(saved).id;
    } catch {
      return DEFAULT_THEME_ID;
    }
  });

  const theme = useMemo(() => getThemeById(themeId), [themeId]);

  useEffect(() => {
    applyThemeCssVars(theme);
    try {
      localStorage.setItem(STORAGE_KEY, theme.id);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const value = useMemo(
    () => ({
      theme,
      themes: SANZO_WADA_THEMES,
      setThemeId: setThemeIdState
    }),
    [theme]
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used within ThemeProvider");
  }
  return ctx;
}
