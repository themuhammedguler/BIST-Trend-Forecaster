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
  Search,
  ShieldAlert,
  X
} from "lucide-react";
import { useTheme } from "../../theme/ThemeContext";
import type { WorkspaceId } from "../tour/tourSteps";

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

const QUICK_TICKERS = ["THYAO", "ASELS", "AKBNK", "TUPRS", "GARAN"];

const NAV_GROUPS: Array<{
  label: string;
  items: Array<{ id: WorkspaceId; title: string; icon: React.ReactNode }>;
}> = [
  {
    label: "PİYASA & SİNYAL",
    items: [
      { id: "technical", title: "Teknik Tahmin & Grafikler", icon: <BarChart3 size={15} /> },
      { id: "scanner", title: "BIST 100 Fırsat Radarı", icon: <Compass size={15} /> },
      { id: "risk-desk", title: "Risk Masası & Teknik Detaylar", icon: <ShieldAlert size={15} /> }
    ]
  },
  {
    label: "TEMEL & KANTİTATİF",
    items: [
      { id: "fundamental", title: "Kantitatif Karne & Rakip Analizi", icon: <BookOpen size={15} /> },
      { id: "kap", title: "KAP Haberleri & Duygu Analizi", icon: <Newspaper size={15} /> }
    ]
  },
  {
    label: "SİMÜLASYON & MLOPS",
    items: [
      { id: "simulation", title: "Simülasyon & Strateji Merkezi", icon: <FlaskConical size={15} /> },
      { id: "mlops", title: "Model Doğrulama & MLOps", icon: <Activity size={15} /> }
    ]
  }
];

const VIEW_TITLES: Record<WorkspaceId, string> = {
  technical: "Teknik Tahmin & Grafikler",
  scanner: "BIST 100 Fırsat Radarı",
  "risk-desk": "Risk Masası & Teknik Detaylar",
  fundamental: "Kantitatif Karne & Rakip Analizi",
  kap: "KAP Haberleri & Duygu Analizi",
  simulation: "Simülasyon & Strateji Merkezi",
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
  const [searchQuery, setSearchQuery] = useState("");

  const activeTickerObj = useMemo(
    () => tickers.find((t) => t.code === selectedTicker),
    [tickers, selectedTicker]
  );

  const filteredTickers = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return tickers;
    const matches = tickers.filter(
      (t) => t.code.toLowerCase().includes(q) || t.sector.toLowerCase().includes(q)
    );
    return matches.length > 0 ? matches : tickers;
  }, [tickers, searchQuery]);

  const renderSidebarContent = (onAfterSelect?: () => void) => (
    <>
      <div className="brand-row">
        <img src="/brand/avatar.png" alt="BIST Forecaster" className="brand-avatar" />
        <div>
          <div className="brand-title">BIST Forecaster</div>
          <div className="brand-sub">BIST 100 Kantitatif Terminal</div>
        </div>
      </div>

      <div className="sidebar-section-card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <label htmlFor="ticker-select" className="kpi-label">
            Hisse Seçimi
          </label>
          <span style={{ fontSize: "0.70rem", color: "var(--text-muted)" }}>
            {tickers.length} hisse
          </span>
        </div>

        <div className="sidebar-search-box">
          <Search size={14} className="sidebar-search-icon" />
          <input
            type="text"
            className="sidebar-search-input"
            placeholder="Kod veya sektör ara..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && filteredTickers.length > 0) {
                onSelectTicker(filteredTickers[0].code);
                onAfterSelect?.();
              }
            }}
          />
          {searchQuery && (
            <button
              type="button"
              className="sidebar-search-clear"
              onClick={() => setSearchQuery("")}
              aria-label="Aramayı temizle"
            >
              <X size={13} />
            </button>
          )}
        </div>

        <select
          id="ticker-select"
          className="select-prominent"
          value={selectedTicker}
          onChange={(e) => {
            onSelectTicker(e.target.value);
            onAfterSelect?.();
          }}
        >
          {filteredTickers.map((t) => (
            <option key={t.code} value={t.code}>
              {t.code} · {t.sector}
            </option>
          ))}
        </select>

        <div className="quick-ticker-chips">
          {QUICK_TICKERS.map((sym) => (
            <button
              key={sym}
              type="button"
              className={`quick-chip ${selectedTicker === sym ? "active" : ""}`}
              onClick={() => {
                onSelectTicker(sym);
                onAfterSelect?.();
              }}
            >
              {sym}
            </button>
          ))}
        </div>
      </div>

      <nav style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        {NAV_GROUPS.map((grp) => (
          <div key={grp.label}>
            <div className="nav-group-label">{grp.label}</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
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
                  <span className="nav-icon-wrap">{item.icon}</span>
                  <span>{item.title}</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </nav>

      <div className="theme-picker-card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <label htmlFor="theme-select" className="kpi-label">
            Tema Seçimi
          </label>
          <div className="swatch-row">
            {theme.swatches.map((hex, i) => (
              <span key={i} className="swatch-dot" style={{ backgroundColor: hex }} />
            ))}
          </div>
        </div>
        <select
          id="theme-select"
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
      <aside className="sidebar">{renderSidebarContent()}</aside>

      <main className="main-area">
        <header className="topbar">
          <h1>{VIEW_TITLES[activeView]}</h1>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span className="pill-badge pill-neutral">
              <strong>{selectedTicker}</strong>
              {activeTickerObj?.sector && (
                <span style={{ color: "var(--text-muted)", fontWeight: 500 }}>
                  · {activeTickerObj.sector}
                </span>
              )}
            </span>
            {tourStepCount > 0 && (
              <button type="button" className="btn btn-primary" onClick={onStartTour}>
                <HelpCircle size={15} />
                <span>İpucu (1/{tourStepCount})</span>
              </button>
            )}
          </div>
        </header>

        {children}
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
            {renderSidebarContent(() => setDrawerOpen(false))}
          </div>
        </div>
      )}
    </div>
  );
}
