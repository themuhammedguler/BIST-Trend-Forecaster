import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Compass,
  ExternalLink,
  FlaskConical,
  HelpCircle,
  Menu,
  Newspaper,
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
  chatbotUrl: string;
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
      { id: "technical", title: "Teknik Tahmin & Grafikler", icon: <BarChart3 size={16} /> },
      { id: "scanner", title: "BIST 100 Fırsat Radarı", icon: <Compass size={16} /> },
      { id: "risk-desk", title: "Risk Masası & Teknik Detaylar", icon: <ShieldAlert size={16} /> }
    ]
  },
  {
    label: "TEMEL & KANTİTATİF",
    items: [
      { id: "fundamental", title: "Kantitatif Karne & Rakip Analizi", icon: <BookOpen size={16} /> },
      { id: "kap", title: "KAP Haberleri & Duygu Analizi", icon: <Newspaper size={16} /> }
    ]
  },
  {
    label: "SİMÜLASYON & MLOPS",
    items: [
      { id: "simulation", title: "Simülasyon & Strateji Merkezi", icon: <FlaskConical size={16} /> },
      { id: "mlops", title: "Model Doğrulama & MLOps", icon: <Activity size={16} /> }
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
  chatbotUrl,
  tourStepCount,
  onStartTour,
  children
}: AppShellProps) {
  const { theme, themes, setThemeId } = useTheme();
  const [drawerOpen, setDrawerOpen] = useState(false);

  const deepLink = `${chatbotUrl.replace(/\/$/, "")}/?ticker=${selectedTicker}`;

  const renderSidebarContent = (onAfterSelect?: () => void) => (
    <>
      <div className="brand-row">
        <img src="/brand/avatar.png" alt="BIST Forecaster" className="brand-avatar" />
        <div>
          <div className="brand-title">BIST Forecaster</div>
          <div className="brand-sub">BIST 100 Yapay Zeka Terminali</div>
        </div>
      </div>

      <div>
        <label
          htmlFor="ticker-select"
          style={{ display: "block", fontSize: "0.72rem", fontWeight: 700, color: "var(--text-muted)", marginBottom: 5 }}
        >
          HİSSE SEÇİMİ
        </label>
        <select
          id="ticker-select"
          className="select-prominent"
          value={selectedTicker}
          onChange={(e) => {
            onSelectTicker(e.target.value);
            onAfterSelect?.();
          }}
        >
          {tickers.map((t) => (
            <option key={t.code} value={t.code}>
              {t.code} · {t.sector}
            </option>
          ))}
        </select>
      </div>

      <nav style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        {NAV_GROUPS.map((grp) => (
          <div key={grp.label}>
            <div className="nav-group-label">{grp.label}</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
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
                  {item.icon}
                  <span>{item.title}</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </nav>

      <div>
        <label
          htmlFor="theme-select"
          style={{ display: "block", fontSize: "0.72rem", fontWeight: 700, color: "var(--text-muted)", marginBottom: 5 }}
        >
          Tema Seçimi
        </label>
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

      <a href={deepLink} target="_blank" rel="noopener noreferrer" className="chatbot-cta">
        <span>Finans Chatbot&apos;umuza Git</span>
        <ExternalLink size={14} />
      </a>
    </>
  );

  return (
    <div className="app-layout">
      <aside className="sidebar">{renderSidebarContent()}</aside>

      <main className="main-area">
        <header className="topbar">
          <h1>{VIEW_TITLES[activeView]}</h1>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span
              style={{
                padding: "5px 10px",
                borderRadius: 7,
                background: "var(--bg-surface)",
                border: "1px solid var(--border-subtle)",
                fontSize: "0.80rem",
                fontWeight: 700
              }}
            >
              {selectedTicker}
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
