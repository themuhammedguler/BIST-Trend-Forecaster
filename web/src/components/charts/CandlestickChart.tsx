import { useEffect, useMemo, useRef, useState } from "react";
import {
  AreaSeries,
  CandlestickSeries,
  ColorType,
  createChart,
  HistogramSeries,
  LineSeries,
  LineStyle,
  type IChartApi
} from "lightweight-charts";
import { Eye, EyeOff, RotateCcw } from "lucide-react";
import { useTheme } from "../../theme/ThemeContext";
import { formatCompactVolume } from "./ThemedRecharts";

export interface CandlePoint {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

export interface LinePoint {
  time: string;
  value: number;
}

export interface ChartLevels {
  r1: number | null;
  pivot: number | null;
  s1: number | null;
  stop_loss: number | null;
  stop_loss_pct: number | null;
  take_profit_1: number | null;
  take_profit_1_pct: number | null;
}

interface CandlestickChartProps {
  title: string;
  candles: CandlePoint[];
  sma50: LinePoint[];
  sma200: LinePoint[];
  levels?: ChartLevels;
  height?: number;
}

type RangeKey = "1M" | "3M" | "6M" | "1Y" | "3Y" | "ALL";
type ChartMode = "candle" | "area";

function formatDateDMY(iso: string): string {
  const parts = iso.split("-");
  if (parts.length === 3) {
    return `${parts[2]}-${parts[1]}-${parts[0]}`;
  }
  return iso;
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "").trim();
  if (clean.length !== 6) return `rgba(148, 163, 184, ${alpha})`;
  const num = parseInt(clean, 16);
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function CandlestickChart({
  title,
  candles,
  sma50,
  sma200,
  levels,
  height = 440
}: CandlestickChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const { theme } = useTheme();

  const [range, setRange] = useState<RangeKey>("6M");
  const [mode, setMode] = useState<ChartMode>("candle");
  const [showSma50, setShowSma50] = useState(true);
  const [showSma200, setShowSma200] = useState(true);
  const [showVolume, setShowVolume] = useState(true);
  const [showLevels, setShowLevels] = useState(false);

  const sliced = useMemo(() => {
    const count =
      range === "1M"
        ? 22
        : range === "3M"
          ? 65
          : range === "6M"
            ? 130
            : range === "1Y"
              ? 252
              : range === "3Y"
                ? 756
                : candles.length;
    const start = Math.max(0, candles.length - count);
    return {
      candles: candles.slice(start),
      sma50: sma50.slice(start),
      sma200: sma200.slice(start)
    };
  }, [candles, sma50, sma200, range]);

  const latestInfo = useMemo<{
    time: string;
    open: number;
    high: number;
    low: number;
    close: number;
    volume?: number;
    chg: number;
    s50: number | null;
    s200: number | null;
  } | null>(() => {
    const last = sliced.candles[sliced.candles.length - 1];
    const prev = sliced.candles[sliced.candles.length - 2];
    const s50: number | null = sliced.sma50[sliced.sma50.length - 1]?.value ?? null;
    const s200: number | null = sliced.sma200[sliced.sma200.length - 1]?.value ?? null;
    if (!last) return null;
    const chg = prev && prev.close > 0 ? ((last.close - prev.close) / prev.close) * 100 : 0;
    return { ...last, chg, s50, s200 };
  }, [sliced]);

  const [hoverInfo, setHoverInfo] = useState(latestInfo);

  useEffect(() => {
    setHoverInfo(latestInfo);
  }, [latestInfo]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || sliced.candles.length === 0) return;

    const c = theme.colors;
    const chart = createChart(el, {
      width: el.clientWidth,
      height,
      layout: {
        attributionLogo: false,
        background: {
          type: ColorType.VerticalGradient,
          topColor: c.bgSurface,
          bottomColor: c.bgCanvas
        },
        textColor: c.textMuted,
        fontFamily: '"Inter", "Segoe UI", system-ui, sans-serif',
        fontSize: 11
      },
      localization: {
        locale: "tr-TR",
        dateFormat: "dd-MM-yyyy",
        priceFormatter: (price: number) => `${price.toFixed(2)} ₺`
      },
      grid: {
        vertLines: { visible: false },
        horzLines: { color: hexToRgba(c.borderSubtle, 0.45), style: LineStyle.Dotted }
      },
      crosshair: {
        vertLine: {
          color: hexToRgba(c.borderProminent, 0.7),
          style: LineStyle.Dashed,
          labelBackgroundColor: c.bgElevated
        },
        horzLine: {
          color: hexToRgba(c.borderProminent, 0.7),
          style: LineStyle.Dashed,
          labelBackgroundColor: c.bgElevated
        }
      },
      rightPriceScale: {
        borderVisible: false,
        scaleMargins: { top: 0.08, bottom: showVolume ? 0.24 : 0.08 }
      },
      timeScale: {
        borderVisible: false,
        rightOffset: 8,
        barSpacing: 8,
        timeVisible: false
      }
    });
    chartRef.current = chart;

    const mainSeries =
      mode === "candle"
        ? chart.addSeries(CandlestickSeries, {
            upColor: c.bull,
            downColor: c.bear,
            borderVisible: true,
            borderUpColor: c.bull,
            borderDownColor: c.bear,
            wickUpColor: c.bull,
            wickDownColor: c.bear
          })
        : chart.addSeries(AreaSeries, {
            lineColor: c.accentPrimary,
            lineWidth: 2,
            topColor: hexToRgba(c.accentPrimary, 0.34),
            bottomColor: hexToRgba(c.accentPrimary, 0.01),
            crosshairMarkerRadius: 4
          });

    if (mode === "candle") {
      mainSeries.setData(sliced.candles);
    } else {
      mainSeries.setData(sliced.candles.map((pt) => ({ time: pt.time, value: pt.close })));
    }

    if (showVolume) {
      const volSeries = chart.addSeries(HistogramSeries, {
        priceFormat: { type: "volume" },
        priceScaleId: "vol",
        lastValueVisible: false,
        priceLineVisible: false
      });
      chart.priceScale("vol").applyOptions({
        scaleMargins: { top: 0.80, bottom: 0.01 }
      });
      volSeries.setData(
        sliced.candles.map((pt) => ({
          time: pt.time,
          value: pt.volume ?? 0,
          color: pt.close >= pt.open ? hexToRgba(c.bull, 0.34) : hexToRgba(c.bear, 0.34)
        }))
      );
    }

    if (showSma50 && sliced.sma50.length > 0) {
      const s50 = chart.addSeries(LineSeries, {
        color: c.accentSecondary,
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false
      });
      s50.setData(sliced.sma50);
    }

    if (showSma200 && sliced.sma200.length > 0) {
      const s200 = chart.addSeries(LineSeries, {
        color: c.accentPrimary,
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false
      });
      s200.setData(sliced.sma200);
    }

    if (showLevels && levels) {
      if (levels.r1) {
        mainSeries.createPriceLine({
          price: levels.r1,
          color: hexToRgba(c.bear, 0.85),
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "Direnç R1"
        });
      }
      if (levels.pivot) {
        mainSeries.createPriceLine({
          price: levels.pivot,
          color: hexToRgba(c.accentSecondary, 0.85),
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: "Pivot"
        });
      }
      if (levels.s1) {
        mainSeries.createPriceLine({
          price: levels.s1,
          color: hexToRgba(c.bull, 0.85),
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "Destek S1"
        });
      }
    }

    const byTime = new Map<string, { pt: CandlePoint; idx: number }>();
    sliced.candles.forEach((pt, idx) => byTime.set(pt.time, { pt, idx }));
    const s50Map = new Map(sliced.sma50.map((p) => [p.time, p.value]));
    const s200Map = new Map(sliced.sma200.map((p) => [p.time, p.value]));

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || typeof param.time !== "string") {
        setHoverInfo(latestInfo);
        return;
      }
      const found = byTime.get(param.time);
      if (!found) {
        setHoverInfo(latestInfo);
        return;
      }
      const prev = found.idx > 0 ? sliced.candles[found.idx - 1] : null;
      const chg = prev && prev.close > 0 ? ((found.pt.close - prev.close) / prev.close) * 100 : 0;
      setHoverInfo({
        ...found.pt,
        chg,
        s50: s50Map.get(param.time) ?? null,
        s200: s200Map.get(param.time) ?? null
      });
    });

    chart.timeScale().fitContent();

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          chart.applyOptions({ width: entry.contentRect.width });
        }
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [sliced, mode, showSma50, showSma200, showVolume, levels, showLevels, height, theme, latestInfo]);

  const handleReset = () => {
    const chart = chartRef.current;
    if (!chart) return;
    chart.timeScale().fitContent();
    chart.priceScale("right").applyOptions({ autoScale: true });
  };

  return (
    <div className="card">
      <div className="card-header">
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <h3 className="card-title">{title}</h3>
          <div className="seg-group" role="group" aria-label="Grafik türü">
            <button
              type="button"
              className={`seg-btn ${mode === "candle" ? "active" : ""}`}
              onClick={() => setMode("candle")}
            >
              Mum
            </button>
            <button
              type="button"
              className={`seg-btn ${mode === "area" ? "active" : ""}`}
              onClick={() => setMode("area")}
            >
              Alan
            </button>
          </div>
          <div className="seg-group" role="group" aria-label="Zaman aralığı">
            {(
              [
                ["1M", "1A"],
                ["3M", "3A"],
                ["6M", "6A"],
                ["1Y", "1Y"],
                ["3Y", "3Y"],
                ["ALL", "Tümü"]
              ] as Array<[RangeKey, string]>
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                className={`seg-btn ${range === k ? "active" : ""}`}
                onClick={() => setRange(k)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <button
            type="button"
            className={`btn btn-compact ${showVolume ? "btn-primary" : ""}`}
            onClick={() => setShowVolume((v) => !v)}
          >
            Hacim
          </button>
          <button
            type="button"
            className={`btn btn-compact ${showLevels ? "btn-primary" : ""}`}
            onClick={() => setShowLevels((v) => !v)}
            title="Grafik üzerinde Destek / Pivot / Direnç çizgilerini aç veya kapat"
          >
            {showLevels ? <Eye size={13} /> : <EyeOff size={13} />}
            Seviyeler
          </button>
          <button
            type="button"
            className="btn btn-compact"
            onClick={handleReset}
            title="Grafik yakınlaştırmasını sıfırla"
          >
            <RotateCcw size={13} />
            Sıfırla
          </button>
        </div>
      </div>

      {hoverInfo && (
        <div className="chart-legend-strip">
          <span style={{ color: "var(--text-muted)", fontWeight: 700 }}>
            {formatDateDMY(hoverInfo.time)}
          </span>
          <span>Açılış: <strong>{hoverInfo.open.toFixed(2)}</strong></span>
          <span>Yüksek: <strong>{hoverInfo.high.toFixed(2)}</strong></span>
          <span>Düşük: <strong>{hoverInfo.low.toFixed(2)}</strong></span>
          <span>
            Kapanış: <strong>{hoverInfo.close.toFixed(2)} ₺</strong>{" "}
            <span style={{ color: hoverInfo.chg >= 0 ? "var(--bull)" : "var(--bear)", fontWeight: 700 }}>
              ({hoverInfo.chg >= 0 ? "+" : ""}{hoverInfo.chg.toFixed(2)}%)
            </span>
          </span>
          {hoverInfo.volume !== undefined && hoverInfo.volume > 0 && (
            <span style={{ color: "var(--text-muted)" }}>
              Hacim: <strong style={{ color: "var(--text-secondary)" }}>{formatCompactVolume(hoverInfo.volume)}</strong>
            </span>
          )}
          <span style={{ marginLeft: "auto", display: "inline-flex", alignItems: "center", gap: 10 }}>
            {hoverInfo.s50 !== null && (
              <button
                type="button"
                onClick={() => setShowSma50((v) => !v)}
                style={{
                  background: "transparent",
                  border: "none",
                  padding: 0,
                  cursor: "pointer",
                  color: showSma50 ? "var(--accent-secondary)" : "var(--text-muted)",
                  opacity: showSma50 ? 1 : 0.45,
                  fontWeight: 700,
                  fontSize: "0.77rem"
                }}
              >
                ● SMA 50: {hoverInfo.s50.toFixed(2)}
              </button>
            )}
            {hoverInfo.s200 !== null && (
              <button
                type="button"
                onClick={() => setShowSma200((v) => !v)}
                style={{
                  background: "transparent",
                  border: "none",
                  padding: 0,
                  cursor: "pointer",
                  color: showSma200 ? "var(--accent-primary)" : "var(--text-muted)",
                  opacity: showSma200 ? 1 : 0.45,
                  fontWeight: 700,
                  fontSize: "0.77rem"
                }}
              >
                ● SMA 200: {hoverInfo.s200.toFixed(2)}
              </button>
            )}
          </span>
        </div>
      )}

      <div
        style={{
          border: "1px solid var(--border-subtle)",
          borderRadius: 10,
          overflow: "hidden"
        }}
      >
        <div ref={containerRef} style={{ width: "100%", height }} />
      </div>

      {levels && (levels.s1 || levels.pivot || levels.r1 || levels.stop_loss || levels.take_profit_1) && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: 14,
            marginTop: 10,
            paddingTop: 10,
            borderTop: "1px solid var(--border-subtle)",
            fontSize: "0.79rem",
            color: "var(--text-secondary)",
            fontVariantNumeric: "tabular-nums"
          }}
        >
          {levels.s1 && (
            <span>Destek S1: <strong style={{ color: "var(--bull)" }}>{levels.s1.toFixed(2)} ₺</strong></span>
          )}
          {levels.pivot && (
            <span>Pivot: <strong style={{ color: "var(--accent-secondary)" }}>{levels.pivot.toFixed(2)} ₺</strong></span>
          )}
          {levels.r1 && (
            <span>Direnç R1: <strong style={{ color: "var(--bear)" }}>{levels.r1.toFixed(2)} ₺</strong></span>
          )}
          {levels.stop_loss && (
            <span>Stop-Loss: <strong style={{ color: "var(--bear)" }}>{levels.stop_loss.toFixed(2)} ₺</strong></span>
          )}
          {levels.take_profit_1 && (
            <span>Hedef 1: <strong style={{ color: "var(--bull)" }}>{levels.take_profit_1.toFixed(2)} ₺</strong></span>
          )}
        </div>
      )}
    </div>
  );
}
