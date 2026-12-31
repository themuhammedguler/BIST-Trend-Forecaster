# src/data/ingestion.py
import argparse
import glob
import os
import sys
from datetime import date, timedelta

import pandas as pd

try:
    from src.core import config, network
    from src.data import validation as data_validation
except ImportError:
    from src.core import config, network
    from src.data import validation as data_validation


def load_dataset(path: str | None = None) -> pd.DataFrame:
    """Tarihsel OHLCV veri setini tek CSV dosyasından veya yıl bazlı CSV klasöründen yükler."""
    target = path or config.DATA_PATH
    if os.path.isdir(target):
        parts = sorted(glob.glob(os.path.join(target, "*.csv")))
        if not parts:
            raise FileNotFoundError(f"Veri dizininde CSV dosyası bulunamadı: {target}")
        frames = [pd.read_csv(p) for p in parts]
        return pd.concat(frames, ignore_index=True)
    return pd.read_csv(target)


def save_dataset(df: pd.DataFrame, path: str | None = None) -> str:
    """Tarihsel OHLCV veri setini yıl bazlı düz metin CSV parçaları veya tek CSV olarak kaydeder."""
    target = path or config.DATA_PATH
    is_single_file = target.lower().endswith((".csv", ".gz")) and not os.path.isdir(target)
    if is_single_file:
        out_dir = os.path.dirname(target)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        df.to_csv(target, index=False, float_format="%.4f")
        return target

    os.makedirs(target, exist_ok=True)
    years = pd.to_datetime(df["Date"]).dt.year
    for yr, grp in df.groupby(years, sort=True):
        out_file = os.path.join(target, f"{int(yr)}.csv")
        grp.sort_values(by=["Date", "ticker"]).to_csv(out_file, index=False, float_format="%.4f")
    return target


def dataset_mtime(path: str | None = None) -> float:
    """Veri seti dosyasının veya dizindeki en güncel CSV parçasının mtime değerini döndürür."""
    target = path or config.DATA_PATH
    if os.path.isdir(target):
        parts = glob.glob(os.path.join(target, "*.csv"))
        if parts:
            return max(os.path.getmtime(p) for p in parts)
    return os.path.getmtime(target)


def _download_ticker_frames(start, end, include_macro=True):
    all_data = []
    tickers = list(config.TICKERS)
    if include_macro:
        macro_tickers = getattr(config, "MACRO_TICKERS", [])
        fetch_list = tickers + [t for t in macro_tickers if t not in tickers]
    else:
        fetch_list = tickers

    for ticker in fetch_list:
        try:
            # Veriyi çek (Yahoo Finance sembol değişikliği varsa eşle)
            yahoo_ticker = getattr(config, "TICKER_YAHOO_MAP", {}).get(ticker, ticker)
            df = network.download_with_retry(yahoo_ticker, start=start, end=end, progress=False)

            # Multi-index düzeltmesi (yfinance yeni versiyonları için)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # .IS veya =X uzantısını temizle
            clean_ticker = ticker.replace(".IS", "").replace("=X", "")
            df["Ticker"] = clean_ticker
            df.reset_index(inplace=True)
            all_data.append(df)
            print(f"✅ {ticker} ({clean_ticker}) çekildi. ({len(df)} satır)")
        except Exception as e:
            print(f"❌ {ticker} hatası: {e}")

    return all_data


def detect_corporate_action_jumps(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    threshold: float = 0.18,
) -> list[str]:
    """Artımlı güncellemede bedelsiz bölünme veya yüksek temettü kaynaklı fiyat uçurumlarını bulur.

    Mevcut CSV'deki son kapanış ile yeni indirilen ilk kapanış arasındaki oran `threshold`
    (varsayılan %18) değerini aşan hisseleri döner.
    """
    if existing_df.empty or new_df.empty:
        return []
    if "ticker" not in existing_df.columns or "close" not in existing_df.columns:
        return []
    if "ticker" not in new_df.columns or "close" not in new_df.columns:
        return []

    old_last = existing_df.sort_values("Date").groupby("ticker")["close"].last().to_dict()
    new_first = new_df.sort_values("Date").groupby("ticker")["close"].first().to_dict()

    flagged: list[str] = []
    for sym, new_p in new_first.items():
        old_p = old_last.get(sym)
        if old_p is None or old_p <= 0 or new_p is None or new_p <= 0:
            continue
        jump_ratio = abs(float(new_p) - float(old_p)) / float(old_p)
        if jump_ratio > threshold:
            flagged.append(str(sym))
    return sorted(flagged)


def fetch_incremental(start_date=None, end_date=None, output_path=None, include_macro=True):
    """Mevcut veri setindeki en son tarihi tespit ederek sadece eksik günleri indirir
    ve mevcut CSV'ye ekler. Dosya yoksa veya bozuksa otomatik olarak tam indirmeye döner."""
    out_path = output_path or config.DATA_PATH

    if not os.path.exists(out_path):
        print(f"Mevcut veri dosyası bulunamadı ({out_path}), tam indirmeye dönülüyor...")
        return fetch_data(
            start_date=start_date,
            end_date=end_date,
            output_path=out_path,
            include_macro=include_macro,
            incremental=False,
        )

    try:
        existing_df = load_dataset(out_path)
    except Exception as e:
        print(f"Mevcut dosya okunamadı ({e}), tam indirmeye dönülüyor...")
        return fetch_data(
            start_date=start_date,
            end_date=end_date,
            output_path=out_path,
            include_macro=include_macro,
            incremental=False,
        )

    if existing_df.empty or "Date" not in existing_df.columns:
        print("Mevcut veri setinde 'Date' sütunu bulunamadı, tam indirmeye dönülüyor...")
        return fetch_data(
            start_date=start_date,
            end_date=end_date,
            output_path=out_path,
            include_macro=include_macro,
            incremental=False,
        )

    # USDTRY gibi 24/5 işlem gören makro seriler BIST hisse tarihinden ileride olabilir;
    # bu yüzden artımlı başlangıç tarihini hisse senetlerinin son tarihine göre belirle.
    macro_clean = {
        t.replace(".IS", "").replace("=X", "") for t in getattr(config, "MACRO_TICKERS", [])
    }
    if "ticker" in existing_df.columns and macro_clean:
        equity_dates = pd.to_datetime(
            existing_df.loc[~existing_df["ticker"].isin(macro_clean), "Date"]
        )
        date_series = (
            equity_dates if not equity_dates.empty else pd.to_datetime(existing_df["Date"])
        )
    else:
        date_series = pd.to_datetime(existing_df["Date"])
    latest_date = date_series.max()
    if pd.isna(latest_date):
        print("Geçerli bir son tarih tespit edilemedi, tam indirmeye dönülüyor...")
        return fetch_data(
            start_date=start_date,
            end_date=end_date,
            output_path=out_path,
            include_macro=include_macro,
            incremental=False,
        )

    inc_start = (latest_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    inc_end = end_date or config.END_DATE
    if inc_end is None or inc_end in ("today", "latest"):
        # yfinance `end` parametresi exclusive olduğu için bugünün kapanışını da
        # dahil etmek üzere +1 gün kullanılır
        inc_end = (date.today() + timedelta(days=1)).isoformat()

    if inc_start > inc_end:
        print(
            f"Veri seti zaten güncel ({latest_date.strftime('%Y-%m-%d')}). Yeni indirme yapılmadı."
        )
        return existing_df

    print(f"Mevcut veri setinin son tarihi: {latest_date.strftime('%Y-%m-%d')}")
    print(f"Eksik aralık için artımlı indirme başlatılıyor: {inc_start} -> {inc_end}")

    new_data = _download_ticker_frames(inc_start, inc_end, include_macro=include_macro)
    if not new_data:
        print("Yeni veri indirilemedi, mevcut veri seti korundu.")
        return existing_df

    new_df = pd.concat(new_data, ignore_index=True)
    new_df.columns = [c.lower() for c in new_df.columns]
    new_df.rename(columns={"date": "Date"}, inplace=True)
    canonical_cols = ["Date", "close", "high", "low", "open", "volume", "ticker"]
    new_df = new_df[[c for c in canonical_cols if c in new_df.columns]]
    if "Date" in new_df.columns and not new_df.empty:
        new_df["Date"] = pd.to_datetime(new_df["Date"]).dt.strftime("%Y-%m-%d")
    price_cols = [c for c in ("open", "high", "low", "close") if c in new_df.columns]
    if price_cols:
        new_df = new_df.dropna(subset=price_cols)
    if new_df.empty:
        print("Yeni geçerli fiyat satırı bulunamadı, mevcut veri seti korundu.")
        return existing_df
    if "volume" in new_df.columns:
        new_df["volume"] = new_df["volume"].fillna(0.0)

    # Bedelsiz bölünme / yüksek temettü fiyat uçurumu kontrolü (Training-Serving Skew koruması)
    split_tickers = detect_corporate_action_jumps(existing_df, new_df)
    if split_tickers:
        print(f"⚠️ Bölünme/temettü fiyat farkı tespit edildi ({', '.join(split_tickers)}).")
        existing_df = existing_df[~existing_df["ticker"].isin(split_tickers)].copy()
        new_df = new_df[~new_df["ticker"].isin(split_tickers)].copy()
        full_start = start_date or config.START_DATE
        rebuilt_frames = []
        for sym in split_tickers:
            t_full = f"{sym}.IS" if not sym.endswith((".IS", "=X")) else sym
            yahoo_t = getattr(config, "TICKER_YAHOO_MAP", {}).get(t_full, t_full)
            try:
                rdf = network.download_with_retry(
                    yahoo_t, start=full_start, end=inc_end, progress=False
                )
                if isinstance(rdf.columns, pd.MultiIndex):
                    rdf.columns = rdf.columns.get_level_values(0)
                rdf["ticker"] = sym
                rdf.reset_index(inplace=True)
                rdf.columns = [c.lower() for c in rdf.columns]
                rdf.rename(columns={"date": "Date"}, inplace=True)
                rdf["Date"] = pd.to_datetime(rdf["Date"]).dt.strftime("%Y-%m-%d")
                rebuilt_frames.append(rdf)
            except Exception as exc:
                print(f"❌ {sym} temiz yeniden indirme başarısız: {exc}")
        if rebuilt_frames:
            new_df = pd.concat([new_df] + rebuilt_frames, ignore_index=True)

    # Mevcut veriyi ve yeni veriyi yalnızca kanonik OHLCV sütunlarıyla birleştir
    existing_clean = existing_df[[c for c in canonical_cols if c in existing_df.columns]]
    new_clean = new_df[[c for c in canonical_cols if c in new_df.columns]]
    combined_df = pd.concat([existing_clean, new_clean], ignore_index=True)
    if price_cols:
        combined_df = combined_df.dropna(subset=price_cols)
    if "volume" in combined_df.columns:
        combined_df["volume"] = combined_df["volume"].fillna(0.0)
    # Tarih ve ticker bazında mükerrer kayıtları temizle (yeni gelen geçerli)
    combined_df.drop_duplicates(subset=["Date", "ticker"], keep="last", inplace=True)
    combined_df.sort_values(by=["Date", "ticker"], inplace=True)
    data_validation.validate_ohlcv_frame(combined_df, context="data_ingestion_incremental")

    save_dataset(combined_df, out_path)
    added_rows = len(combined_df) - len(existing_df)
    print(f"\n🎉 Veri seti güncellendi: {out_path}")
    print(f"Eklenen yeni satır sayısı: {added_rows}")
    print(f"Toplam Satır Sayısı: {len(combined_df)}")
    return combined_df


def fetch_data(
    start_date=None,
    end_date=None,
    output_path=None,
    include_macro=True,
    incremental=False,
):
    if incremental:
        return fetch_incremental(
            start_date=start_date,
            end_date=end_date,
            output_path=output_path,
            include_macro=include_macro,
        )

    start = start_date or config.START_DATE
    end = end_date or config.END_DATE
    if end is None or end in ("today", "latest"):
        end = (date.today() + timedelta(days=1)).isoformat()
    out_path = output_path or config.DATA_PATH

    print(f"Veri çekme işlemi başladı ({start} - {end})... Bu işlem biraz sürebilir.")
    all_data = _download_ticker_frames(start, end, include_macro=include_macro)

    if not all_data:
        print("Hiçbir hisse verisi çekilemedi.")
        return pd.DataFrame()

    # Tüm hisseleri alt alta birleştir
    final_df = pd.concat(all_data, ignore_index=True)

    # Sütun isimlerini düzenle
    final_df.columns = [c.lower() for c in final_df.columns]
    final_df.rename(columns={"date": "Date"}, inplace=True)
    final_df["Date"] = pd.to_datetime(final_df["Date"]).dt.strftime("%Y-%m-%d")
    price_cols = [c for c in ("open", "high", "low", "close") if c in final_df.columns]
    if price_cols:
        final_df = final_df.dropna(subset=price_cols)
    if "volume" in final_df.columns:
        final_df["volume"] = final_df["volume"].fillna(0.0)
    final_df.sort_values(by=["Date", "ticker"], inplace=True)
    data_validation.validate_ohlcv_frame(final_df, context="data_ingestion_full")

    # Kaydet
    save_dataset(final_df, out_path)
    print(f"\n🎉 Veri seti oluşturuldu: {out_path}")
    print(f"Toplam Satır Sayısı: {len(final_df)}")
    return final_df


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="BIST 100 veri seti indirme aracı")
    parser.add_argument("--start-date", default=None, help="Başlangıç tarihi (YYYY-MM-DD)")
    parser.add_argument(
        "--end-date",
        default="today",
        help="Bitiş tarihi (YYYY-MM-DD) veya 'today' / 'latest' (varsayılan: today)",
    )
    parser.add_argument("--output-path", default=None, help="Çıktı CSV dosya yolu")
    parser.add_argument(
        "--no-macro",
        action="store_true",
        help="Endeks ve kur verilerini indirme",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Mevcut veri setini sadece eksik günlerle güncelle",
    )
    args = parser.parse_args()

    end_d = args.end_date
    if end_d in ("today", "latest"):
        end_d = (date.today() + timedelta(days=1)).isoformat()

    fetch_data(
        start_date=args.start_date,
        end_date=end_d,
        output_path=args.output_path,
        include_macro=not args.no_macro,
        incremental=args.incremental,
    )
