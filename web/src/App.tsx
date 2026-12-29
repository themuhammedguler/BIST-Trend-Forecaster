import { useCallback, useEffect, useState } from "react";
import { apiGet, trackPageView } from "./api/client";
import { AppShell, type TickerItem } from "./components/layout/AppShell";
import { SpotlightGuide } from "./components/tour/SpotlightGuide";
import { WORKSPACE_TOUR_STEPS, type WorkspaceId } from "./components/tour/tourSteps";
import { ThemeProvider } from "./theme/ThemeContext";
import { AdminAnalyticsView } from "./views/AdminAnalyticsView";
import { FundamentalView } from "./views/FundamentalView";
import { KapNewsView } from "./views/KapNewsView";
import { MlopsView } from "./views/MlopsView";
import { RiskDeskView } from "./views/RiskDeskView";
import { ScannerView } from "./views/ScannerView";
import { SimulationHubView } from "./views/SimulationHubView";
import { TechnicalView } from "./views/TechnicalView";

interface MetaResponse {
  tickers: TickerItem[];
}

function TerminalApp() {
  const [tickers, setTickers] = useState<TickerItem[]>([
    { code: "THYAO", full_code: "THYAO.IS", sector: "Ulaştırma & Havacılık" }
  ]);
  const [selectedTicker, setSelectedTicker] = useState("THYAO");
  const [activeView, setActiveView] = useState<WorkspaceId>("technical");
  const [tourIndex, setTourIndex] = useState<number | null>(null);
  const [isAdminRoute, setIsAdminRoute] = useState(() => window.location.hash === "#analytics");

  const [techTab, setTechTab] = useState("overview");
  const [scanTab, setScanTab] = useState("table");
  const [fundTab, setFundTab] = useState("quant");
  const [simTab, setSimTab] = useState("paper");
  const [mlopsTab, setMlopsTab] = useState("health");

  useEffect(() => {
    apiGet<MetaResponse>("/api/v1/meta/tickers")
      .then((meta) => {
        if (meta.tickers.length > 0) {
          setTickers(meta.tickers);
          const params = new URLSearchParams(window.location.search);
          const fromUrl = params.get("ticker")?.toUpperCase();
          if (fromUrl && meta.tickers.some((t) => t.code === fromUrl)) {
            setSelectedTicker(fromUrl);
          } else if (meta.tickers.some((t) => t.code === "THYAO")) {
            setSelectedTicker("THYAO");
          } else {
            setSelectedTicker(meta.tickers[0].code);
          }
        }
      })
      .catch(() => {
        // fallback already set
      });
  }, []);

  useEffect(() => {
    const onHash = () => setIsAdminRoute(window.location.hash === "#analytics");
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    if (!isAdminRoute) {
      trackPageView(activeView);
    }
  }, [activeView, isAdminRoute]);

  const handleActivateSubTab = useCallback(
    (subTab: string) => {
      if (activeView === "technical") setTechTab(subTab);
      if (activeView === "scanner") setScanTab(subTab);
      if (activeView === "fundamental") setFundTab(subTab);
      if (activeView === "simulation") setSimTab(subTab);
      if (activeView === "mlops") setMlopsTab(subTab);
    },
    [activeView]
  );

  if (isAdminRoute) {
    return (
      <AdminAnalyticsView
        onExit={() => {
          window.location.hash = "";
          setIsAdminRoute(false);
        }}
      />
    );
  }

  const tourSteps = WORKSPACE_TOUR_STEPS[activeView] ?? [];

  return (
    <>
      <AppShell
        tickers={tickers}
        selectedTicker={selectedTicker}
        onSelectTicker={(t) => {
          setSelectedTicker(t);
          setTourIndex(null);
          try {
            const url = new URL(window.location.href);
            url.searchParams.set("ticker", t);
            window.history.replaceState({}, "", url.toString());
          } catch {
            // ignore
          }
        }}
        activeView={activeView}
        onSelectView={(v) => {
          setActiveView(v);
          setTourIndex(null);
        }}
        tourStepCount={tourSteps.length}
        onStartTour={() => setTourIndex(0)}
      >
        {activeView === "technical" && (
          <TechnicalView ticker={selectedTicker} activeTab={techTab} onChangeTab={setTechTab} />
        )}
        {activeView === "scanner" && (
          <ScannerView
            activeTab={scanTab}
            onChangeTab={setScanTab}
            onOpenTicker={(t) => {
              setSelectedTicker(t);
              setActiveView("technical");
            }}
          />
        )}
        {activeView === "risk-desk" && <RiskDeskView ticker={selectedTicker} />}
        {activeView === "fundamental" && (
          <FundamentalView
            ticker={selectedTicker}
            tickers={tickers}
            activeTab={fundTab}
            onChangeTab={setFundTab}
          />
        )}
        {activeView === "kap" && <KapNewsView ticker={selectedTicker} />}
        {activeView === "simulation" && (
          <SimulationHubView ticker={selectedTicker} activeTab={simTab} onChangeTab={setSimTab} />
        )}
        {activeView === "mlops" && (
          <MlopsView ticker={selectedTicker} activeTab={mlopsTab} onChangeTab={setMlopsTab} />
        )}
      </AppShell>

      <SpotlightGuide
        steps={tourSteps}
        activeIndex={tourIndex}
        onChangeIndex={setTourIndex}
        onActivateSubTab={handleActivateSubTab}
      />
    </>
  );
}

export function App() {
  return (
    <ThemeProvider>
      <TerminalApp />
    </ThemeProvider>
  );
}
