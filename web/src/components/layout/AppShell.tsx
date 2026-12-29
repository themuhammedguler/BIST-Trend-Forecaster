import React, { useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Compass,
  FlaskConical,
  HelpCircle,
  Menu,
  Newspaper,
  Scale,
  ShieldAlert,
  X
} from "lucide-react";
import { useTheme } from "../../theme/ThemeContext";
import type { WorkspaceId } from "../tour/tourSteps";
import { TickerCombobox } from "./TickerCombobox";

export interface TickerItem {
  code: string;
  full_code: string;
  sector: string;
}

interface AppShellProps {
  tickers: TickerItem[];
  selectedTicker: string;
  onSelectTicker: (ticker: string) => void;
  activeView: WorkspaceId;
  onSelectView: (view: WorkspaceId) => void;
  tourStepCount: number;
  onStartTour: () => void;
  children: React.ReactNode;
}

const NAV_GROUPS: Array<{
  label: string;
  items: Array<{ id: WorkspaceId; title: string; icon: React.ReactNode }>;
}> = [
  {
    label: "PİYASA & SİNYAL",
    items: [
      { id: "technical", title: "Teknik Analiz", icon: <BarChart3 size={16} /> },
      { id: "scanner", title: "Fırsat Radarı", icon: <Compass size={16} /> },
      { id: "risk-desk", title: "Risk Masası", icon: <ShieldAlert size={16} /> }
    ]
  },
  {
    label: "TEMEL & KANTİTATİF",
    items: [
      { id: "fundamental", title: "Kantitatif Karne", icon: <BookOpen size={16} /> },
      { id: "peer", title: "Rakip Kıyaslama", icon: <Scale size={16} /> },
      { id: "kap", title: "KAP & Duygu", icon: <Newspaper size={16} /> }
    ]
  },
  {
    label: "SİMÜLASYON & MLOPS",
    items: [
      { id: "simulation", title: "Simülasyon", icon: <FlaskConical size={16} /> },
      { id: "mlops", title: "Model & MLOps", icon: <Activity size={16} /> }
    ]
  }
];

const VIEW_TITLES: Record<WorkspaceId, string> = {
  technical: "Teknik Analiz",
  scanner: "BIST 100 Fırsat Radarı",
  "risk-desk": "Risk Masası",
  fundamental: "Kantitatif Karne & Bilanço",
  peer: "Rakip Kıyaslama Matrisi",
  kap: "KAP Haberleri & Duygu Analizi",
  simulation: "Simülasyon Merkezi",
  mlops: "Model Doğrulama & MLOps"
};

export function AppShell({
  tickers,
  selectedTicker,
  onSelectTicker,
  activeView,
  onSelectView,
  tourStepCount,
  onStartTour,
  children
}: AppShellProps) {
  const { theme, themes, setThemeId } = useTheme();
  const [drawerOpen, setDrawerOpen] = useState(false);

  const activeTickerObj = useMemo(
    () => tickers.find((t) => t.code === selectedTicker),
    [tickers, selectedTicker]
  );

  const renderSidebarContent = (idPrefix: string, onAfterSelect?: () => void) => (
    <>
      <div className="brand-row">
        <img src="/brand/avatar.png" alt="BIST Forecaster" className="brand-avatar" />
        <div>
          <div className="brand-title">BIST Forecaster</div>
          <div className="brand-sub">BIST 100 Kantitatif Terminal</div>
        </div>
      </div>

      <div className="sidebar-block">
        <label htmlFor={`${idPrefix}-ticker-combobox`} className="kpi-label">
          Hisse Seçimi
        </label>
        <TickerCombobox
          id={`${idPrefix}-ticker-combobox`}
          tickers={tickers}
          value={selectedTicker}
          onSelect={(code) => {
            onSelectTicker(code);
            onAfterSelect?.();
          }}
        />
      </div>

      <nav className="sidebar-nav" aria-label="Ana menü">
        {NAV_GROUPS.map((grp) => (
          <div key={grp.label}>
            <div className="nav-group-label">{grp.label}</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              {grp.items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`nav-btn ${activeView === item.id ? "active" : ""}`}
                  onClick={() => {
                    onSelectView(item.id);
                    onAfterSelect?.();
                  }}
                >
                  <span className="nav-icon">{item.icon}</span>
                  <span>{item.title}</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </nav>

      <div className="sidebar-footer">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <label htmlFor={`${idPrefix}-theme-select`} className="kpi-label">
            Tema Seçimi
          </label>
          <div className="swatch-row">
            {theme.swatches.map((hex, i) => (
              <span key={i} className="swatch-dot" style={{ backgroundColor: hex }} />
            ))}
          </div>
        </div>
        <select
          id={`${idPrefix}-theme-select`}
          className="select-prominent"
          value={theme.id}
          onChange={(e) => setThemeId(e.target.value as typeof theme.id)}
        >
          {themes.map((t) => (
            <option key={t.id} value={t.id}>
              {t.name}
            </option>
          ))}
        </select>
      </div>
    </>
  );

  return (
    <div className="app-layout">
      <aside className="sidebar">{renderSidebarContent("desktop")}</aside>

      <main className="main-area">
        <div className="main-inner">
          <header className="topbar">
            <h1>{VIEW_TITLES[activeView]}</h1>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span className="pill-badge pill-neutral">
                <strong>{selectedTicker}</strong>
                {activeTickerObj?.sector && (
                  <span style={{ color: "var(--text-muted)", fontWeight: 500 }}>
                    · {activeTickerObj.sector}
                  </span>
                )}
              </span>
              {tourStepCount > 0 && (
                <button type="button" className="btn btn-compact" onClick={onStartTour}>
                  <HelpCircle size={14} />
                  <span>İpucu</span>
                </button>
              )}
            </div>
          </header>

          {children}
        </div>
      </main>

      <nav className="mobile-bottom-nav" aria-label="Mobil navigasyon">
        <button
          type="button"
          className={`mobile-nav-item ${activeView === "technical" ? "active" : ""}`}
          onClick={() => onSelectView("technical")}
        >
          <BarChart3 size={18} />
          <span>Teknik</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-item ${activeView === "scanner" ? "active" : ""}`}
          onClick={() => onSelectView("scanner")}
        >
          <Compass size={18} />
          <span>Radar</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-item ${activeView === "risk-desk" ? "active" : ""}`}
          onClick={() => onSelectView("risk-desk")}
        >
          <ShieldAlert size={18} />
          <span>Risk</span>
        </button>
        <button
          type="button"
          className={`mobile-nav-item ${activeView === "simulation" ? "active" : ""}`}
          onClick={() => onSelectView("simulation")}
        >
          <FlaskConical size={18} />
          <span>Simülasyon</span>
        </button>
        <button type="button" className="mobile-nav-item" onClick={() => setDrawerOpen(true)}>
          <Menu size={18} />
          <span>Menü</span>
        </button>
      </nav>

      {drawerOpen && (
        <div className="mobile-drawer-backdrop" onClick={() => setDrawerOpen(false)}>
          <div className="mobile-drawer" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => setDrawerOpen(false)}
                aria-label="Menüyü kapat"
              >
                <X size={16} />
              </button>
            </div>
            {renderSidebarContent("mobile", () => setDrawerOpen(false))}
          </div>
        </div>
      )}
    </div>
  );
}
