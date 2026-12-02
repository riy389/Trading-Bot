#!/usr/bin/env python3
"""BATCH 1 (N_TRIED 46-48). 14 koin satu portofolio, data Binance (cache1m), keputusan sampai 2026-04-30 (holdout tidak disentuh).
I3 reversal lintas koin: tiap 00:00 UTC long 2 koin return 24 jam terlemah, short 2 terkuat, tahan 24 jam.
I4 funding lintas koin: tiap 00:00 UTC long 2 funding terendah, short 2 tertinggi, tahan 24 jam.
I1 OI flush: return 4 jam <= -3 x ATR(14,1h) dan OI 4 jam <= persentil 5 dari 720 jam sebelumnya -> long, SL 3 x ATR, maks 12 jam, 1 posisi per koin.
Semua: keputusan di close, entry 1 jam sesudahnya di open candle 1h. R = 2 x ATR(14) harian. Biaya 0,22% + funding. Gate: gates.py."""
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import backtest as bt
import derivtree as dt
from gates import run_gates

dt.CACHE = "cache1m"
SYMS = "BTC ETH BNB SOL XRP ADA AVAX LINK DOT LTC BCH TRX ATOM NEAR".split()
END = pd.Timestamp("2026-04-30")
FEE, MIN_COINS, H = 0.0022, 6, pd.Timedelta(hours=1)
N_I3, N_I4, N_I1 = 46, 47, 48


def ensure_funding():
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    months = sorted({(dt.START + timedelta(days=i)).isoformat()[:7] for i in range((end - dt.START).days + 1)})[:-1]
    for s in SYMS:
        p = s + "USDT"
        dt.load_set(f"{s}_funding", f"{dt.B}/monthly/fundingRate/{p}/{p}-fundingRate-{{d}}.zip", dt.parse_f, months, lambda t: t.strftime("%Y-%m"))


def load_coin(s):
    for nm in ("klines1m", "metrics5m", "funding"):
        if not os.path.exists(f"cache1m/bn_{s}_{nm}.csv.gz"):
            raise SystemExit(f"cache1m/bn_{s}_{nm}.csv.gz tidak ada: jalankan Run DataAll dulu (atau cache hilang)")
    k = pd.read_csv(f"cache1m/bn_{s}_klines1m.csv.gz", index_col="t", parse_dates=True, usecols=["t", "open", "high", "low", "close"])
    h = k.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    h = h.reindex(pd.date_range(h.index[0], h.index[-1], freq="1h"))
    c = h["close"].ffill()
    h = h.assign(open=h["open"].fillna(c), high=h["high"].fillna(c), low=h["low"].fillna(c), close=c)
    m = pd.read_csv(f"cache1m/bn_{s}_metrics5m.csv.gz", index_col="t", parse_dates=True, usecols=["t", "sum_open_interest"])["sum_open_interest"]
    f = pd.read_csv(f"cache1m/bn_{s}_funding.csv.gz", index_col="t", parse_dates=True)["rate"]
    return h, m, f


def true_range(d):
    pc = d["close"].shift(1)
    return pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)


def atr_daily(h):
    d = h.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return (true_range(d).rolling(14).mean() / d["close"]).shift(1)  # dikenal di awal hari


def coin_panel(h, f, D):
    cl, op, cf = h["close"], h["open"], f.cumsum()
    return pd.DataFrame({
        "ret": cl.reindex(D - H).to_numpy() / cl.reindex(D - 25 * H).to_numpy() - 1,
        "fr": f.asof(D).to_numpy(),
        "en": op.reindex(D + H).to_numpy(),
        "ex": op.reindex(D + 25 * H).to_numpy(),
        "atr": atr_daily(h).reindex(D).to_numpy(),
        "fs": cf.asof(D + 25 * H).to_numpy() - cf.asof(D + H).to_numpy(),
    }, index=D)


def trade(t, s, d, en, ex, atr, fs):
    rp = 2 * atr
    return {"t": t, "coin": s, "dir": d, "g": d * (ex / en - 1) / rp, "c": (FEE + d * fs) / rp}


def cross(W, sig):
    S = W[sig]
    ok = S.notna() & W["en"].notna() & W["ex"].notna() & W["atr"].notna() & W["fs"].notna()
    rows = []
    for D in S.index:
        o = ok.loc[D]
        if o.sum() < MIN_COINS:
            continue
        srt = S.loc[D][o].sort_values(kind="stable").index.tolist()
        for s, d in ((srt[0], 1), (srt[1], 1), (srt[-1], -1), (srt[-2], -1)):
            rows.append(trade(D + H, s, d, W["en"].at[D, s], W["ex"].at[D, s], W["atr"].at[D, s], W["fs"].at[D, s]))
    return pd.DataFrame(rows)


def oi_flush(h, m, f, s):
    t, n = h.index, len(h)
    o, lo = h["open"].to_numpy(float), h["low"].to_numpy(float)
    atr_pct = (true_range(h).rolling(14).mean() / h["close"]).shift(1)
    ret4 = h["close"].shift(1) / h["close"].shift(5) - 1
    lag = m[~m.index.duplicated()].sort_index()
    lag.index = lag.index + pd.Timedelta(minutes=5)
    oi = lag.reindex(t, method="ffill", tolerance=pd.Timedelta("30min"))
    oi4 = oi / oi.shift(4) - 1
    q5 = oi4.shift(1).rolling(720, min_periods=500).quantile(0.05)
    atrd = atr_daily(h).reindex(t.normalize()).to_numpy()
    sig = ((ret4 <= -3 * atr_pct) & (oi4 <= q5)).to_numpy() & np.isfinite(atrd)
    ap, cf, rows, free = atr_pct.to_numpy(), f.cumsum(), [], -1
    for i in np.flatnonzero(sig):
        e = i + 1
        if e < free:
            continue
        if e + 12 >= n or t[e + 12] > END:
            break
        entry = o[e]
        sl = entry * (1 - 3 * ap[i])
        x, xi = o[e + 12], e + 12
        for j in range(e, e + 12):
            if lo[j] <= sl:
                x, xi = min(sl, o[j]), j
                break
        rows.append(trade(t[e], s, 1, entry, x, atrd[i], cf.asof(t[xi]) - cf.asof(t[e])))
        free = xi
    return pd.DataFrame(rows)


def report(res):
    out, per = [], {}
    for name, N, T in res:
        if T is None or len(T) < 50:
            out.append({"ide": name, "N_TRIED": N, "trade": 0 if T is None else len(T)})
            continue
        T = T.sort_values("t", kind="stable").reset_index(drop=True)
        g, c = T["g"].to_numpy(), T["c"].to_numpy()
        net, k, r = g - c, int(len(T) * 0.6), run_gates(g, c, N)
        out.append({"ide": name, "N_TRIED": N, "trade": len(T), "gross_R": round(g.mean(), 4), "biaya_R": round(c.mean(), 4),
                    "net_R": round(net.mean(), 4), "net_IS": round(net[:k].mean(), 4), "net_OOS": round(net[k:].mean(), 4),
                    "gross_long": round(T.loc[T["dir"] == 1, "g"].mean(), 4), "gross_short": round(T.loc[T["dir"] == -1, "g"].mean(), 4)
                    if (T["dir"] == -1).any() else None,
                    "p_IS": r["p_IS"], "p_OOS": r["p_OOS"], "fold": r["fold_pos"], "LOLOS": r["LOLOS"]})
        per[name] = pd.Series(net).groupby(T["t"].dt.year.to_numpy()).sum().round(1)
    f = "`" * 3
    bt._emit("\n### BATCH 1 (N_TRIED 46-48), 14 koin Binance, sampai 2026-04-30, biaya 0,22% + funding, R = 2 x ATR harian. "
             "LOLOS = p_IS dan p_OOS < 0,01/N_TRIED dan minimal 3 dari 4 fold net positif (kriteria dikunci)\n"
             + f + "\n" + pd.DataFrame(out).to_string(index=False) + "\n" + f)
    if per:
        bt._emit("\n### Net R total per tahun\n" + f + "\n" + pd.DataFrame(per).fillna(0).to_string() + "\n" + f)


def main():
    ensure_funding()
    D = pd.date_range("2020-09-02", END - 25 * H, freq="1D")
    P, T1 = {}, []
    for s in SYMS:
        h, m, f = load_coin(s)
        P[s] = coin_panel(h, f, D)
        T1.append(oi_flush(h, m, f, s))
        print(f"  {s}: {len(h)} candle 1h, trade I1 {len(T1[-1])}")
    W = {k: pd.DataFrame({s: P[s][k] for s in SYMS}) for k in ("ret", "fr", "en", "ex", "atr", "fs")}
    T1 = [x for x in T1 if len(x)]
    report([("I3 reversal lintas koin 24j", N_I3, cross(W, "ret")),
            ("I4 funding lintas koin 24j", N_I4, cross(W, "fr")),
            ("I1 OI flush long 12j", N_I1, pd.concat(T1) if T1 else None)])


if __name__ == "__main__":
    main()
