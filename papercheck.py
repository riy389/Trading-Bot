#!/usr/bin/env python3
"""
CEK PAPER TRADE UT 4h: semua sinyal UT sejak paper mulai (2026-11-23 04:00) dan lolos atau terblokir kenapa.
Aturan sama dengan papertrade.py (EMA200 4h, open tidak boleh melewati garis UT). Hanya baca, tidak mengubah state.
"""
import ccxt
import numpy as np
import pandas as pd

import backtest as bt
from datacoins import SYMS
from papertrade import H4, candles
from utswing4h import MAIN, ut

START = pd.Timestamp("2026-11-23 04:00")


def main():
    ex = ccxt.bitget({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    now = pd.Timestamp.now("UTC").tz_localize(None)
    rows, lastc = [], {}
    for s in SYMS:
        d = candles(ex, s)
        cl = d[d["ts"] + H4 <= now].reset_index(drop=True)
        nxt = d[d["ts"] == cl["ts"].iloc[-1] + H4]
        jmax = len(cl) - 1 if len(nxt) else len(cl) - 2
        o = np.r_[cl["o"].to_numpy(float), nxt["o"].to_numpy(float)]
        h, l, c = (cl[x].to_numpy(float) for x in ("h", "l", "c"))
        stop, nl, sig = ut(c, h, l, MAIN)
        ema = pd.Series(c).ewm(span=200, adjust=False).mean().to_numpy()
        lastc[s] = str(cl["ts"].iloc[jmax])
        for j in range(jmax + 1):
            dr = int(sig[j])
            if cl["ts"].iloc[j] <= START or dr == 0:
                continue
            ema_ok = (dr > 0 and c[j] > ema[j]) or (dr < 0 and c[j] < ema[j])
            gate_ok = not (dr > 0 and o[j + 1] <= stop[j]) and not (dr < 0 and o[j + 1] >= stop[j])
            rows.append({"coin": s, "candle": str(cl["ts"].iloc[j]), "arah": "LONG" if dr > 0 else "SHORT", "EMA200_ok": ema_ok, "open_ok": gate_ok,
                         "VONIS": "LOLOS" if ema_ok and gate_ok else ("blok EMA200" if not ema_ok else "blok open")})
    T = pd.DataFrame(rows)
    f = chr(96) * 3
    ringkas = T["VONIS"].value_counts().to_dict() if len(T) else "tidak ada sinyal"
    bt._emit(f"\n### Cek paper UT 4h, sinyal sejak {START}. Ringkas: {ringkas}. Candle terakhir dipakai: {sorted(set(lastc.values()))}\n" + f + "\n"
             + (T.to_string(index=False) if len(T) else "kosong") + "\n" + f)


if __name__ == "__main__":
    main()
