import { useEffect, useRef } from "react";
import {
  CandlestickSeries,
  ColorType,
  createChart,
  LineSeries,
  LineStyle,
  type IChartApi
} from "lightweight-charts";
import { RotateCcw } from "lucide-react";
import { useTheme } from "../../theme/ThemeContext";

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

export function CandlestickChart({
  title,
  candles,
  sma50,
  sma200,
  levels,
  height = 380
}: CandlestickChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const { theme } = useTheme();

  useEffect(() => {
    const el = containerRef.current;
    if (!el || candles.length === 0) return;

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
        borderColor: c.borderSubtle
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
    candleSeries.setData(candles);

    if (sma50.length > 0) {
      const s50 = chart.addSeries(LineSeries, {
        color: c.accentSecondary,
        lineWidth: 2,
        title: "SMA 50"
      });
      s50.setData(sma50);
    }

    if (sma200.length > 0) {
      const s200 = chart.addSeries(LineSeries, {
        color: c.accentPrimary,
        lineWidth: 2,
        title: "SMA 200"
      });
      s200.setData(sma200);
    }

    if (levels?.r1) {
      candleSeries.createPriceLine({
        price: levels.r1,
        color: c.bear,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `R1 ${levels.r1.toFixed(2)}`
      });
    }
    if (levels?.pivot) {
      candleSeries.createPriceLine({
        price: levels.pivot,
        color: c.accentSecondary,
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: true,
        title: `Pivot ${levels.pivot.toFixed(2)}`
      });
    }
    if (levels?.s1) {
      candleSeries.createPriceLine({
        price: levels.s1,
        color: c.bull,
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `S1 ${levels.s1.toFixed(2)}`
      });
    }
    if (levels?.stop_loss) {
      candleSeries.createPriceLine({
        price: levels.stop_loss,
        color: c.bear,
        lineWidth: 1,
        lineStyle: LineStyle.SparseDotted,
        axisLabelVisible: true,
        title: `Stop ${levels.stop_loss.toFixed(2)}`
      });
    }
    if (levels?.take_profit_1) {
      candleSeries.createPriceLine({
        price: levels.take_profit_1,
        color: c.bull,
        lineWidth: 1,
        lineStyle: LineStyle.SparseDotted,
        axisLabelVisible: true,
        title: `Hedef ${levels.take_profit_1.toFixed(2)}`
      });
    }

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
  }, [candles, sma50, sma200, levels, height, theme]);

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
          <span style={{ fontSize: "0.75rem", color: "var(--accent-secondary)", fontWeight: 700 }}>
            ● SMA 50
          </span>
          <span style={{ fontSize: "0.75rem", color: "var(--accent-primary)", fontWeight: 700 }}>
            ● SMA 200 (Tam Boy)
          </span>
        </div>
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
      <div ref={containerRef} style={{ width: "100%", height }} />
    </div>
  );
}
