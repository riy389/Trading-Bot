#!/usr/bin/env python3
"""Unduh data 14 koin (Binance perp USDT): klines 1m (OHLCV, jumlah trade, taker beli; bulanan) dan metrics 5m (OI, L/S, taker; harian).
Cache bertahap di cache1m/ (run ulang hanya mengunduh yang kurang). 5m/15m/1h dibuat dengan resample saat tes. Hanya unduh + laporan."""
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

import backtest as bt
import derivtree as dt

dt.CACHE = "cache1m"
SYMS = "BTC ETH BNB SOL XRP ADA AVAX LINK DOT LTC BCH TRX ATOM NEAR".split()
LIMIT = 300 * 60  # berhenti rapi setelah 5 jam supaya cache tetap tersimpan, lalu run lagi


def parse_k1m(r):
    r = r[r[0].str.fullmatch(r"\d+", na=False)].copy()
    ot = r[0].astype("int64")
    idx = pd.to_datetime(ot, unit="us" if ot.max() > 1e14 else "ms")
    cols = (("open", 1), ("high", 2), ("low", 3), ("close", 4), ("volume", 5), ("count", 8), ("taker_buy_volume", 9))
    return pd.DataFrame({k: pd.to_numeric(r[i], errors="coerce").to_numpy() for k, i in cols}, index=idx)


def main():
    t0 = time.time()
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    days = [(dt.START + timedelta(days=i)).isoformat() for i in range((end - dt.START).days + 1)]
    months = sorted({d[:7] for d in days})[:-1]
    mk, dk = (lambda t: t.strftime("%Y-%m")), (lambda t: t.date().isoformat())
    rows = []
    for s in SYMS:
        p = s + "USDT"
        for nm, tpl, fn, keys, ko, step in (
            ("klines1m", f"{dt.B}/monthly/klines/{p}/1m/{p}-1m-{{d}}.zip", parse_k1m, months, mk, "1min"),
            ("metrics5m", f"{dt.B}/daily/metrics/{p}/{p}-metrics-{{d}}.zip", dt.parse_m, days, dk, "5min"),
        ):
            if time.time() - t0 > LIMIT:
                rows.append({"koin": s, "data": nm, "awal": "DILEWATI (batas waktu), jalankan lagi"})
                continue
            try:
                df = dt.load_set(f"{s}_{nm}", tpl, fn, keys, ko).dropna(how="all")
                n = (df.index[-1] - df.index[0]) / pd.Timedelta(step) + 1
                rows.append({"koin": s, "data": nm, "awal": str(df.index[0])[:10], "akhir": str(df.index[-1])[:10],
                             "baris": len(df), "bolong%": round((1 - len(df) / n) * 100, 1)})
            except Exception as e:
                rows.append({"koin": s, "data": nm, "awal": f"GAGAL: {e}"[:60]})
    f = "`" * 3
    bt._emit("\n### Cek data 1m/5m 14 koin (Binance perp). Klines 1m sampai akhir bulan lalu, metrics 5m sampai kemarin\n"
             + f + "\n" + pd.DataFrame(rows).to_string(index=False) + "\n" + f)


if __name__ == "__main__":
    main()
