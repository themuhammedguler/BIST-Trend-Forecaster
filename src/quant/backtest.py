# src/quant/backtest.py - model sinyalleriyle basit al/nakit stratejisinin geçmiş performansı
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.quant import risk_sizing

TRADING_DAYS_PER_YEAR = 252


def strategy_returns(close, positions, cost=0.0):
    """
    Günlük strateji ve al-tut getirilerini hesaplar.

    positions[t], t günü kapanışında alınan pozisyondur (1: hissede, 0: nakitte)
    ve t -> t+1 kapanışları arasındaki getiriyi kazanır. Getiriler gerçekleştikleri
    güne (t+1) yazılır; son günün pozisyonu henüz sonuçlanmadığından kullanılmaz.
    Strateji nakitte başlar; her pozisyon değişikliğinde `cost` oranında maliyet düşülür.
    """
    close = pd.Series(close, dtype=float)
    positions = pd.Series(np.asarray(positions, dtype=float), index=close.index)

    asset = close.pct_change(fill_method=None)
    held = positions.shift(1)
    trades = positions.diff().abs()
    trades.iloc[0] = abs(positions.iloc[0])  # nakitten ilk giriş
    strategy = held * asset - cost * trades.shift(1)

    return pd.DataFrame({"strategy": strategy, "buy_hold": asset}).iloc[1:]


def cumulative_returns(returns):
    """Bileşik kümülatif getiri: (1 + r).cumprod() - 1."""
    return (1 + returns).cumprod() - 1


def max_drawdown(returns):
    """Başlangıç sermayesi dahil, en yüksek seviyeden en büyük düşüş (negatif oran)."""
    equity = (1 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    return float(min((equity / peak - 1).min(), 0.0))


def sharpe_ratio(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Yıllıklandırılmış Sharpe oranı (risksiz faiz 0). Oynaklık yoksa tanımsızdır (NaN)."""
    std = returns.std(ddof=1)
    if not std > 0:
        return float("nan")
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Yıllıklandırılmış Sortino oranı (yalnızca negatif sapma volatilitesine göre)."""
    r = pd.Series(returns, dtype=float).dropna()
    if len(r) == 0:
        return float("nan")
    downside = np.minimum(r.to_numpy(dtype=float), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    if not downside_dev > 0:
        return float("nan")
    return float(r.mean() / downside_dev * np.sqrt(periods_per_year))


def cagr(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Yıllıklandırılmış bileşik büyüme oranı (CAGR)."""
    r = pd.Series(returns, dtype=float).dropna()
    n = len(r)
    if n == 0:
        return 0.0
    equity = float((1.0 + r).prod())
    if equity <= 0.0:
        return -1.0
    return float(equity ** (periods_per_year / n) - 1.0)


def calmar_ratio(returns, periods_per_year=TRADING_DAYS_PER_YEAR):
    """Calmar oranı: CAGR / |Maksimum Düşüş|. Düşüş 0 ise tanımsızdır (NaN)."""
    mdd = abs(max_drawdown(returns))
    if not mdd > 0:
        return float("nan")
    return float(cagr(returns, periods_per_year=periods_per_year) / mdd)


def win_rate(returns):
    """İşlem yapılan (sıfırdan farklı) günlerde pozitif getiri oranı. Aktif gün yoksa 0.0."""
    returns = pd.Series(returns, dtype=float).dropna()
    active = returns[returns != 0.0]
    if len(active) == 0:
        return 0.0
    return float((active > 0).mean())


def profit_factor(returns):
    """Toplam kazanç / toplam kayıp oranı (gains / abs(losses)). Kayıp yoksa inf döner."""
    returns = pd.Series(returns, dtype=float).dropna()
    gains = float(returns[returns > 0].sum())
    losses = float(abs(returns[returns < 0].sum()))
    if losses == 0.0:
        return float("inf") if gains > 0.0 else 0.0
    return float(gains / losses)


def summarize(returns):
    """Toplam getiri, CAGR, Sharpe, Sortino, Calmar, maks. düşüş, isabet ve kâr faktörü."""
    if len(returns) == 0:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe": float("nan"),
            "sortino": float("nan"),
            "calmar": float("nan"),
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
        }
    return {
        "total_return": float(cumulative_returns(returns).iloc[-1]),
        "cagr": cagr(returns),
        "sharpe": sharpe_ratio(returns),
        "sortino": sortino_ratio(returns),
        "calmar": calmar_ratio(returns),
        "max_drawdown": max_drawdown(returns),
        "win_rate": win_rate(returns),
        "profit_factor": profit_factor(returns),
    }


@dataclass
class BacktestResult:
    returns: pd.DataFrame  # gerçekleşen günlük getiriler (strategy, buy_hold)
    curve: pd.DataFrame  # ilk günden itibaren kümülatif getiri eğrileri (0'dan başlar)
    strategy: dict
    buy_hold: dict
    exposure: float  # hissede geçirilen gün oranı
    trades: int  # pozisyon değişikliği sayısı (nakitten ilk giriş dahil)
    cost: float = 0.0  # işlem başına komisyon ve kayma oranı
    sizing: str = "binary"  # "binary" veya "kelly" (#71)
    mean_position_size: float = 0.0  # ortalama sermaye tahsis oranı (#71)


def run_backtest(
    frame,
    probs,
    threshold,
    cost=0.0,
    sizing="binary",
    fraction=0.5,
    target_vol=0.25,
):
    """
    Yükseliş olasılığı `threshold` ve üzerindeyse hissede kalır, değilse nakde geçer.
    `sizing="kelly"` durumunda dinamik pozisyon boyutlandırma uygular (#71).

    frame: 'Date' ve 'close' sütunlu, tarihe göre sıralı veri; probs: her satır için
    modelin yükseliş olasılığı (o günün kapanışındaki özniteliklerden).
    """
    if len(frame) < 2:
        raise ValueError("Backtest için en az 2 işlem günü gereklidir.")

    dates = pd.DatetimeIndex(frame["Date"])
    close = pd.Series(frame["close"].to_numpy(dtype=float), index=dates)

    if sizing == "kelly":
        probs_arr = np.asarray(probs, dtype=float)
        vols = (
            frame["volatility"].to_numpy(dtype=float)
            if "volatility" in frame.columns
            else np.full(len(frame), 0.25)
        )
        pos_values = [
            risk_sizing.calculate_position_size(
                p,
                vol,
                min_threshold=threshold,
                fraction=fraction,
                target_volatility=target_vol,
            )
            for p, vol in zip(probs_arr, vols)
        ]
        positions = pd.Series(pos_values, index=dates)
    else:
        positions = pd.Series((np.asarray(probs) >= threshold).astype(float), index=dates)

    returns = strategy_returns(close, positions, cost=cost)
    start = pd.DataFrame({"strategy": [0.0], "buy_hold": [0.0]}, index=dates[:1])
    curve = pd.concat([start, cumulative_returns(returns)])

    realised = positions.iloc[:-1]
    trades = int(realised.diff().abs().fillna(realised.iloc[0]).gt(0.001).sum())

    return BacktestResult(
        returns=returns,
        curve=curve,
        strategy=summarize(returns["strategy"]),
        buy_hold=summarize(returns["buy_hold"]),
        exposure=float((realised > 0.0).mean()),
        trades=trades,
        cost=cost,
        sizing=sizing,
        mean_position_size=float(realised.mean()),
    )


def recent_window(frame, months=6):
    """Son `months` aylık dönemi döndürür (son tarihe göre)."""
    start = frame["Date"].max() - pd.DateOffset(months=months)
    return frame[frame["Date"] > start].reset_index(drop=True)


def sweep_confidence_thresholds(
    frame: pd.DataFrame,
    probs,
    thresholds=(0.50, 0.52, 0.54, 0.56, 0.58, 0.60),
    cost: float = 0.001,
    sizing: str = "binary",
) -> pd.DataFrame:
    """Farklı güven eşiklerinde net getiri, Sharpe, Sortino ve işlem sayısını karşılaştırır."""
    rows = []
    for thr in thresholds:
        res = run_backtest(frame, probs, threshold=float(thr), cost=cost, sizing=sizing)
        s = res.strategy
        rows.append(
            {
                "Eşik": round(float(thr), 2),
                "İşlem Sayısı": int(res.trades),
                "Pozisyon Oranı (%)": round(res.exposure * 100.0, 1),
                "İsabet (%)": round(s["win_rate"] * 100.0, 1),
                "Net Getiri (%)": round(s["total_return"] * 100.0, 2),
                "Sharpe": round(s["sharpe"], 2) if np.isfinite(s["sharpe"]) else None,
                "Sortino": round(s["sortino"], 2) if np.isfinite(s["sortino"]) else None,
                "Maks. Düşüş (%)": round(s["max_drawdown"] * 100.0, 2),
                "Kâr Faktörü": (
                    round(s["profit_factor"], 2) if np.isfinite(s["profit_factor"]) else None
                ),
            }
        )
    return pd.DataFrame(rows)


@dataclass
class PortfolioBacktestResult:
    """Çoklu hisse (BIST 100) örneklem dışı Walk-Forward portföy backtest sonucu."""

    daily_returns: pd.DataFrame  # strategy, equal_weight_bist100, (opsiyonel) xu100
    curve: pd.DataFrame  # kümülatif getiri eğrileri
    strategy: dict
    equal_weight: dict
    xu100: dict | None
    avg_positions: float
    active_day_ratio: float
    total_turnover: float
    threshold: float
    top_k: int
    cost: float


def run_portfolio_backtest(
    df_scored: pd.DataFrame,
    prob_col: str = "prob",
    threshold: float = 0.54,
    top_k: int = 5,
    cost: float = 0.0015,
    xu100_returns: pd.Series | None = None,
) -> PortfolioBacktestResult:
    """Örneklem dışı BIST 100 skorlarından günlük maliyetli Top-K portföy backtesti yürütür.

    t günü kapanışında `prob >= threshold` koşulunu sağlayan en yüksek olasılıklı en fazla
    `top_k` hisseye eşit ağırlıkla girilir; t -> t+1 getirisi kazanılır ve günlük portföy
    devir hızı (turnover = sum(|w_t - w_{t-1}|)) üzerinden `cost` oranında işlem maliyeti düşülür.
    """
    required = {"Date", "ticker", "close", prob_col}
    missing = required - set(df_scored.columns)
    if missing:
        raise ValueError(f"Portföy backtesti için eksik sütunlar: {', '.join(sorted(missing))}")

    df = df_scored.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["ticker", "Date"]).reset_index(drop=True)
    # Her hisse için ertesi günün gerçekleşen getirisi: close[t+1]/close[t] - 1 (look-ahead yok)
    df["next_ret"] = df.groupby("ticker")["close"].shift(-1) / df["close"] - 1.0
    df = df.dropna(subset=["next_ret"]).copy()

    dates = sorted(df["Date"].unique())
    if len(dates) < 2:
        raise ValueError("Portföy backtesti için en az 2 işlem günü gereklidir.")

    prev_weights: dict[str, float] = {}
    strat_rets = []
    ew_rets = []
    pos_counts = []
    turnovers = []

    grouped = {d: grp for d, grp in df.groupby("Date", sort=False)}
    for d in dates:
        day = grouped[d]
        ew_rets.append(float(day["next_ret"].mean()))

        eligible = day[day[prob_col] >= threshold].sort_values(prob_col, ascending=False)
        selected = eligible.head(max(1, int(top_k)))
        if len(selected) > 0:
            w = 1.0 / len(selected)
            curr_weights = {str(t): w for t in selected["ticker"]}
        else:
            curr_weights = {}

        all_tickers = set(prev_weights) | set(curr_weights)
        turnover = sum(
            abs(curr_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers
        )
        ret_map = dict(zip(day["ticker"].astype(str), day["next_ret"].astype(float)))
        gross_ret = sum(weight * ret_map.get(t, 0.0) for t, weight in curr_weights.items())
        net_ret = gross_ret - float(cost) * turnover

        strat_rets.append(net_ret)
        pos_counts.append(len(curr_weights))
        turnovers.append(turnover)
        prev_weights = curr_weights

    idx = pd.DatetimeIndex(dates)
    daily_df = pd.DataFrame(
        {"strategy": strat_rets, "equal_weight_bist100": ew_rets},
        index=idx,
    )
    xu_summary = None
    if xu100_returns is not None and len(xu100_returns) > 0:
        xu_s = pd.Series(xu100_returns, dtype=float)
        xu_s.index = pd.to_datetime(xu_s.index)
        aligned_xu = xu_s.reindex(idx).fillna(0.0)
        daily_df["xu100"] = aligned_xu.to_numpy(dtype=float)
        xu_summary = summarize(daily_df["xu100"])

    curve_df = cumulative_returns(daily_df)
    return PortfolioBacktestResult(
        daily_returns=daily_df,
        curve=curve_df,
        strategy=summarize(daily_df["strategy"]),
        equal_weight=summarize(daily_df["equal_weight_bist100"]),
        xu100=xu_summary,
        avg_positions=float(np.mean(pos_counts)),
        active_day_ratio=float(np.mean([c > 0 for c in pos_counts])),
        total_turnover=float(np.sum(turnovers)),
        threshold=float(threshold),
        top_k=int(top_k),
        cost=float(cost),
    )
