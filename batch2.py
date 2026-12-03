#!/usr/bin/env python3
"""BATCH 2 (N_TRIED 49-50). Data Binance (cache1m) jadi candle 1h, keputusan sampai 2026-04-30 (holdout tidak disentuh).
I7 mean reversion RANGE, 14 koin: RANGE = ER(30) < 0,20. Long jika close < Bollinger bawah (SMA20, 2 sigma), short jika close > atas.
   Exit: close kembali ke SMA20, SL 2 x ATR(14), time-stop 24 candle. 1R = jarak SL. 1 posisi per koin.
I8 pairs ETH/BTC: z spread ln(ETH)-ln(BTC) vs 240 jam. z > 2 short ETH long BTC, z < -2 sebaliknya.
   Exit |z| < 0,5, stop z searah > 4, time-stop 72 jam. 1R = 2 x sigma spread. Biaya 2 kaki.
Keputusan di close candle i, entry open candle i+1. Biaya taker 0,22% per kaki + funding. Info: maker 0,08% per kaki.
LOLOS = gates.py (kriteria dikunci) dan PF OOS > 1."""
import numpy as np
import pandas as pd

import backtest as bt
import batch1 as b1
from gates import run_gates

END, SYMS = b1.END, b1.SYMS
FEE, FEE_M = 0.0022, 0.0008
N_I7, N_I8 = 49, 50


def cfa(cf, ts):
    v = cf.asof(ts)
    return 0.0 if pd.isna(v) else float(v)


def mk(t, coin, d, gp, fund, rp, nleg):
    fee, fee_m = FEE * nleg, FEE_M * nleg
    return {"t": t, "coin": coin, "dir": d, "gp": gp, "fund": fund, "fee": fee, "fee_m": fee_m,
            "g": gp / rp, "c": (fee + fund) / rp}


def meanrev(h, f, s):
    t, n = h.index, len(h)
    o, hg, lw, c = (h[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    cl = h["close"]
    atrp = (b1.true_range(h).rolling(14).mean() / cl).to_numpy(float)
    er = (cl - cl.shift(30)).abs() / cl.diff().abs().rolling(30).sum()
    sma, sd = cl.rolling(20).mean(), cl.rolling(20).std(ddof=0)
    rg = er < 0.2
    sig = np.where(((cl < sma - 2 * sd) & rg).to_numpy(), 1, np.where(((cl > sma + 2 * sd) & rg).to_numpy(), -1, 0))
    smav = sma.to_numpy(float)
    sig = np.where(np.isfinite(atrp) & np.isfinite(smav), sig, 0)
    cf, rows, free = f.cumsum(), [], -1
    for i in np.flatnonzero(sig):
        e = i + 1
        if e < free:
            continue
        if e + 25 >= n or t[e + 24] > END:
            break
        d, entry, rp = int(sig[i]), o[e], 2 * atrp[i]
        sl = entry * (1 - d * rp)
        xi = e + 24
        x = o[xi]
        for j in range(e, e + 24):
            if d == 1:
                if lw[j] <= sl:
                    x, xi = min(sl, o[j]), j
                    break
                if c[j] >= smav[j]:
                    x, xi = o[j + 1], j + 1
                    break
            else:
                if hg[j] >= sl:
                    x, xi = max(sl, o[j]), j
                    break
                if c[j] <= smav[j]:
                    x, xi = o[j + 1], j + 1
                    break
        fund = d * (cfa(cf, t[xi]) - cfa(cf, t[e]))
        rows.append(mk(t[e], s, d, d * (x / entry - 1), fund, rp, 1))
        free = xi
    return pd.DataFrame(rows)


def pairs(hE, fE, hB, fB):
    idx = hE.index.intersection(hB.index)
    E, B = hE.reindex(idx), hB.reindex(idx)
    sp = np.log(E["close"]) - np.log(B["close"])
    mu, sd = sp.rolling(240).mean(), sp.rolling(240).std(ddof=0)
    z, sdv = ((sp - mu) / sd).to_numpy(float), sd.to_numpy(float)
    eo, bo = E["open"].to_numpy(float), B["open"].to_numpy(float)
    cE, cB = fE.cumsum(), fB.cumsum()
    t, n, rows, free = idx, len(idx), [], -1
    for i in np.flatnonzero(np.abs(z) > 2):
        e = i + 1
        if e < free:
            continue
        if e + 73 >= n or t[e + 72] > END:
            break
        sg = 1 if z[i] > 0 else -1
        xi = e + 72
        for j in range(e, e + 72):
            if abs(z[j]) < 0.5 or z[j] * sg > 4:
                xi = j + 1
                break
        ds = -sg
        pnl = ds * ((eo[xi] / eo[e] - 1) - (bo[xi] / bo[e] - 1))
        fund = ds * ((cfa(cE, t[xi]) - cfa(cE, t[e])) - (cfa(cB, t[xi]) - cfa(cB, t[e])))
        rows.append(mk(t[e], "ETH/BTC", ds, pnl, fund, 2 * sdv[i], 2))
        free = xi
    return pd.DataFrame(rows)


def pf(x):
    w, l = x[x > 0].sum(), -x[x < 0].sum()
    return round(w / l, 3) if l > 0 else float("inf")


def report(res):
    out, per = {}, {}
    for name, N, T in res:
        if T is None or len(T) < 50:
            out[name] = {"N_TRIED": N, "trade": 0 if T is None else len(T)}
            continue
        T = T.sort_values("t", kind="stable").reset_index(drop=True)
        g, c = T["g"].to_numpy(), T["c"].to_numpy()
        net, k = g - c, int(len(T) * 0.6)
        r = run_gates(g, c, N)
        pfo = pf(net[k:])
        L, S = T["dir"] == 1, T["dir"] == -1
        out[name] = {
            "N_TRIED": N, "trade": len(T), "hit_net%": round((net > 0).mean() * 100, 1),
            "gross_%": round(T["gp"].mean() * 100, 4),
            "gross_%_long": round(T.loc[L, "gp"].mean() * 100, 4) if L.any() else None,
            "gross_%_short": round(T.loc[S, "gp"].mean() * 100, 4) if S.any() else None,
            "gross_R": round(g.mean(), 4), "net_R": round(net.mean(), 4),
            "net_%_taker": round((T["gp"] - T["fee"] - T["fund"]).mean() * 100, 4),
            "net_%_maker": round((T["gp"] - T["fee_m"] - T["fund"]).mean() * 100, 4),
            "net_R_IS": round(net[:k].mean(), 4), "net_R_OOS": round(net[k:].mean(), 4),
            "PF_IS": pf(net[:k]), "PF_OOS": pfo,
            "p_IS": r["p_IS"], "p_OOS": r["p_OOS"], "fold": r["fold_pos"],
            "LOLOS": bool(r["LOLOS"] and pfo > 1)}
        per[name] = pd.Series(net).groupby(T["t"].dt.year.to_numpy()).sum().round(1)
    f = "`" * 3
    bt._emit("\n### BATCH 2 (N_TRIED 49-50), Binance 1h, sampai 2026-04-30. Biaya taker 0,22% per kaki + funding (maker 0,08% hanya info). "
             "LOLOS = p_IS dan p_OOS < 0,01/N_TRIED, minimal 3 dari 4 fold net positif, PF OOS > 1 (kriteria dikunci)\n"
             + f + "\n" + pd.DataFrame(out).to_string() + "\n" + f)
    if per:
        bt._emit("\n### Net R total per tahun\n" + f + "\n" + pd.DataFrame(per).fillna(0).to_string() + "\n" + f)


def main():
    b1.ensure_funding()
    T7, keep = [], {}
    for s in SYMS:
        h, m, f = b1.load_coin(s)
        T7.append(meanrev(h, f, s))
        if s in ("BTC", "ETH"):
            keep[s] = (h, f)
        print(f"  {s}: {len(h)} candle 1h, trade I7 {len(T7[-1])}")
    T7 = [x for x in T7 if len(x)]
    report([("I7 meanrev RANGE 1h", N_I7, pd.concat(T7) if T7 else None),
            ("I8 pairs ETH/BTC 1h", N_I8, pairs(*keep["ETH"], *keep["BTC"]))])


if __name__ == "__main__":
    main()
