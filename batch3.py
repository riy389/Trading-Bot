#!/usr/bin/env python3
"""BATCH 3 (N_TRIED 51). Data Binance (cache1m) jadi candle 1h, 14 koin satu portofolio, sampai 2026-04-30 (holdout tidak disentuh).
I6 squeeze breakout searah tren 4h. Tren: close 4h vs EMA50 4h (hanya candle 4h yang sudah close). Squeeze: lebar Bollinger (SMA20, 2 sigma)
di candle sebelum breakout < persentil 20 dari 720 jam sebelumnya. Breakout: close > high 20 candle sebelumnya (long, hanya tren naik)
atau < low 20 candle (short, hanya tren turun). Entry open candle berikutnya. SL awal 2 x ATR(14), 1R = jarak SL.
Exit: close menembus low 10 candle sebelumnya (long) / high 10 candle (short), tanpa TP tetap. Time-stop 72 jam. 1 posisi per koin.
Biaya taker 0,22% + funding (maker 0,08% hanya info). LOLOS = gates.py (kriteria dikunci) dan PF OOS > 1."""
import numpy as np
import pandas as pd

import backtest as bt
import batch1 as b1
import batch2 as b2
from gates import run_gates

END, SYMS = b1.END, b1.SYMS
N_I6 = 51


def squeeze(h, f, s):
    t, n = h.index, len(h)
    o, hg, lw, c = (h[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    cl = h["close"]
    atrp = (b1.true_range(h).rolling(14).mean() / cl).to_numpy(float)
    sma, sd = cl.rolling(20).mean(), cl.rolling(20).std(ddof=0)
    bw = 4 * sd / sma
    sq = (bw.shift(1) < bw.shift(2).rolling(720, min_periods=500).quantile(0.2)).to_numpy()
    hh20, ll20 = h["high"].shift(1).rolling(20).max(), h["low"].shift(1).rolling(20).min()
    xl = h["low"].shift(1).rolling(10).min().to_numpy(float)
    xh = h["high"].shift(1).rolling(10).max().to_numpy(float)
    h4 = h.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    c4 = h4["close"]
    s4 = pd.Series(np.sign(c4 - c4.ewm(span=50, adjust=False).mean()).to_numpy(), index=h4.index + pd.Timedelta(hours=4))
    tr = s4.reindex(h.index + pd.Timedelta(hours=1), method="ffill").fillna(0).to_numpy()
    lg = sq & (cl > hh20).to_numpy() & (tr == 1)
    st = sq & (cl < ll20).to_numpy() & (tr == -1)
    sig = np.where(lg, 1, np.where(st, -1, 0))
    sig = np.where(np.isfinite(atrp), sig, 0)
    cf, rows, free = f.cumsum(), [], -1
    for i in np.flatnonzero(sig):
        e = i + 1
        if e < free:
            continue
        if e + 73 >= n or t[e + 72] > END:
            break
        d, entry, rp = int(sig[i]), o[e], 2 * atrp[i]
        sl = entry * (1 - d * rp)
        xi = e + 72
        x = o[xi]
        for j in range(e, e + 72):
            if d == 1:
                if lw[j] <= sl:
                    x, xi = min(sl, o[j]), j
                    break
                if c[j] < xl[j]:
                    x, xi = o[j + 1], j + 1
                    break
            else:
                if hg[j] >= sl:
                    x, xi = max(sl, o[j]), j
                    break
                if c[j] > xh[j]:
                    x, xi = o[j + 1], j + 1
                    break
        fund = d * (b2.cfa(cf, t[xi]) - b2.cfa(cf, t[e]))
        rows.append(b2.mk(t[e], s, d, d * (x / entry - 1), fund, rp, 1))
        free = xi
    return pd.DataFrame(rows)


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
        pfo = b2.pf(net[k:])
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
            "PF_IS": b2.pf(net[:k]), "PF_OOS": pfo,
            "p_IS": r["p_IS"], "p_OOS": r["p_OOS"], "fold": r["fold_pos"],
            "LOLOS": bool(r["LOLOS"] and pfo > 1)}
        per[name] = pd.Series(net).groupby(T["t"].dt.year.to_numpy()).sum().round(1)
    f = "`" * 3
    bt._emit("\n### BATCH 3 (N_TRIED 51), Binance 1h, sampai 2026-04-30. Biaya taker 0,22% + funding (maker 0,08% hanya info). "
             "LOLOS = p_IS dan p_OOS < 0,01/N_TRIED, minimal 3 dari 4 fold net positif, PF OOS > 1 (kriteria dikunci)\n"
             + f + "\n" + pd.DataFrame(out).to_string() + "\n" + f)
    if per:
        bt._emit("\n### Net R total per tahun\n" + f + "\n" + pd.DataFrame(per).fillna(0).to_string() + "\n" + f)


def main():
    b1.ensure_funding()
    T = []
    for s in SYMS:
        h, m, f = b1.load_coin(s)
        T.append(squeeze(h, f, s))
        print(f"  {s}: {len(h)} candle 1h, trade I6 {len(T[-1])}")
    T = [x for x in T if len(x)]
    report([("I6 squeeze breakout 1h + tren 4h", N_I6, pd.concat(T) if T else None)])


if __name__ == "__main__":
    main()
