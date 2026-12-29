import { useEffect, useMemo, useRef, useState } from "react";
import {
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

export function CandlestickChart({
  title,
  candles,
  sma50,
  sma200,
  levels,
  height = 430
}: CandlestickChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const { theme } = useTheme();

  const [range, setRange] = useState<RangeKey>("6M");
  const [showLevels, setShowLevels] = useState(true);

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
        background: { type: ColorType.Solid, color: c.bgSurface },
        textColor: c.textSecondary
      },
      grid: {
        vertLines: { color: c.chartGrid },
        horzLines: { color: c.chartGrid }
      },
      crosshair: {
        vertLine: { color: c.borderProminent, labelBackgroundColor: c.bgElevated },
        horzLine: { color: c.borderProminent, labelBackgroundColor: c.bgElevated }
      },
      rightPriceScale: {
        borderColor: c.borderSubtle,
        scaleMargins: { top: 0.06, bottom: 0.22 }
      },
      timeScale: {
        borderColor: c.borderSubtle,
        timeVisible: false
      }
    });
    chartRef.current = chart;

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: c.bull,
      downColor: c.bear,
      borderVisible: false,
      wickUpColor: c.bull,
      wickDownColor: c.bear
    });
    candleSeries.setData(sliced.candles);

    const volSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "vol"
    });
    chart.priceScale("vol").applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 }
    });
    volSeries.setData(
      sliced.candles.map((pt) => ({
        time: pt.time,
        value: pt.volume ?? 0,
        color: pt.close >= pt.open ? c.bullBg : c.bearBg
      }))
    );

    if (sliced.sma50.length > 0) {
      const s50 = chart.addSeries(LineSeries, {
        color: c.accentSecondary,
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false
      });
      s50.setData(sliced.sma50);
    }

    if (sliced.sma200.length > 0) {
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
        candleSeries.createPriceLine({
          price: levels.r1,
          color: c.bear,
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: `R1 ${levels.r1.toFixed(2)}`
        });
      }
      if (levels.pivot) {
        candleSeries.createPriceLine({
          price: levels.pivot,
          color: c.accentSecondary,
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: `Pivot ${levels.pivot.toFixed(2)}`
        });
      }
      if (levels.s1) {
        candleSeries.createPriceLine({
          price: levels.s1,
          color: c.bull,
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: `S1 ${levels.s1.toFixed(2)}`
        });
      }
      if (levels.stop_loss) {
        candleSeries.createPriceLine({
          price: levels.stop_loss,
          color: c.bear,
          lineWidth: 1,
          lineStyle: LineStyle.SparseDotted,
          axisLabelVisible: true,
          title: `Stop ${levels.stop_loss.toFixed(2)}`
        });
      }
      if (levels.take_profit_1) {
        candleSeries.createPriceLine({
          price: levels.take_profit_1,
          color: c.bull,
          lineWidth: 1,
          lineStyle: LineStyle.SparseDotted,
          axisLabelVisible: true,
          title: `Hedef ${levels.take_profit_1.toFixed(2)}`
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
  }, [sliced, levels, showLevels, height, theme, latestInfo]);

  const handleReset = () => {
    const chart = chartRef.current;
    if (!chart) return;
    chart.timeScale().fitContent();
    chart.priceScale("right").applyOptions({ autoScale: true });
  };

  return (
    <div className="card">
      <div className="card-header">
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <h3 className="card-title">{title}</h3>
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

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <button
            type="button"
            className="btn btn-compact"
            onClick={() => setShowLevels((v) => !v)}
            title="Destek/Direnç ve ATR seviyelerini aç/kapat"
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
          <span style={{ color: "var(--text-muted)", fontWeight: 700 }}>{hoverInfo.time}</span>
          <span>A: <strong>{hoverInfo.open.toFixed(2)}</strong></span>
          <span>Y: <strong>{hoverInfo.high.toFixed(2)}</strong></span>
          <span>D: <strong>{hoverInfo.low.toFixed(2)}</strong></span>
          <span>
            K: <strong>{hoverInfo.close.toFixed(2)} TL</strong>{" "}
            <span style={{ color: hoverInfo.chg >= 0 ? "var(--bull)" : "var(--bear)", fontWeight: 700 }}>
              ({hoverInfo.chg >= 0 ? "+" : ""}{hoverInfo.chg.toFixed(2)}%)
            </span>
          </span>
          {hoverInfo.volume !== undefined && hoverInfo.volume > 0 && (
            <span style={{ color: "var(--text-muted)" }}>
              Hacim: <strong style={{ color: "var(--text-secondary)" }}>{formatCompactVolume(hoverInfo.volume)}</strong>
            </span>
          )}
          {hoverInfo.s50 !== null && (
            <span style={{ color: "var(--accent-secondary)", fontWeight: 700 }}>
              ● SMA 50: {hoverInfo.s50.toFixed(2)}
            </span>
          )}
          {hoverInfo.s200 !== null && (
            <span style={{ color: "var(--accent-primary)", fontWeight: 700 }}>
              ● SMA 200: {hoverInfo.s200.toFixed(2)}
            </span>
          )}
        </div>
      )}

      <div ref={containerRef} style={{ width: "100%", height }} />
    </div>
  );
}
