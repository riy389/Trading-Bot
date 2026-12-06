#!/usr/bin/env python3
"""
UJI SISI TREND PRICE ACTION 5m: JANGAN ENTRY DI PUCUK, TUNGGU PULLBACK MEMBENTUK HIGHER LOW (LOWER HIGH), LALU 1 CANDLE KONFIRMASI.
Aturan beku, tidak di-tune. Data, swing, struktur dan biaya sama dengan pa5m.py (candle 5m Binance sebelum 2026-05-01, swing n=3 plateau n=2 dan n=4,
13 koin selain BTC = portofolio, BTC referensi, entry market taker, SL taker, TP limit maker, funding nyata).
TREND NAIK = dua swing high terakhir naik dan dua swing low terakhir naik, dan bukan range (range = kedua selisih <= 25% tinggi range, aturan pa5m).
TREND TURUN = kebalikannya. Bentuk lain tidak di-trade.
Entry long: pada candle i di mana swing low baru terkonfirmasi (itu higher low), trend naik, dan candle i bullish (close > open) -> entry market di open
candle berikutnya. SL = low higher low itu. Short = cermin (lower high, candle bearish). Satu posisi per koin. R = jarak entry ke SL.
Gap melewati SL di open = keluar di open. SL dan TP satu candle = SL dulu.
Varian A TRAIL: SL naik ke higher low berikutnya yang terbentuk sesudah entry (short: lower high). Tanpa TP. N_TRIED=58.
Varian B TP: target tetap 3R (limit), SL tetap. N_TRIED=59.
LULUS (dikunci sebelum lihat hasil), per varian: gate LOLOS, PF net >= 1,2 dan net/trade > 0 di IS dan OOS, >= 30 trade per paruh,
dan net/trade > 0 juga di n=2 dan n=4. Sensitivitas slippage x2 dan jumlah trade per bulan hanya dilaporkan.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

import backtest as bt
import gates
import pa5m
from datacoins import SYMS
from utswing4h import pf, summ

VARS = [("A", 2.0, 58), ("B", 3.0, 59)]


def sim_trend(o, h, l, c, swh, swl, n, mode):
    o, h, l, c, swh, swl = (a.tolist() for a in (o, h, l, c, swh, swl))
    N, out, nsig = len(c), [], 0
    H, L = [], []
    state = d = jin = 0
    stp = tp = r = e = 0.0
    for i in range(N):
        if state == 3:
            e, state, jin = o[i], 2, i
            r = abs(e - stp)
            tp = e + d * pa5m.TPR * r
            if r <= 0 or (d > 0 and e <= stp) or (d < 0 and e >= stp):
                state = 0
        if state == 2:
            x = kd = None
            if (d > 0 and o[i] <= stp) or (d < 0 and o[i] >= stp):
                x, kd = o[i], "sl"
            elif (d > 0 and l[i] <= stp) or (d < 0 and h[i] >= stp):
                x, kd = stp, "sl"
            elif mode == "B" and i >= jin and ((d > 0 and h[i] > tp) or (d < 0 and l[i] < tp)):
                x, kd = (max(tp, o[i]) if d > 0 else min(tp, o[i])), "tp"
            if x is not None:
                out.append((jin, i, d, e, x, r, kd))
                state = 0
        j = i - n
        if j >= 0:
            nh, nl = swh[j], swl[j]
            if nh:
                H = (H + [h[j]])[-2:]
            if nl:
                L = (L + [l[j]])[-2:]
            if state == 2 and mode == "A" and j >= jin:
                if d > 0 and nl and l[j] > stp:
                    stp = l[j]
                elif d < 0 and nh and h[j] < stp:
                    stp = h[j]
            elif state == 0 and i >= pa5m.WARM and i < N - 1 and len(H) == 2 and len(L) == 2 and (nh or nl):
                w = max(H) - min(L)
                dh, dl = H[1] - H[0], L[1] - L[0]
                if w > 0 and not (abs(dh) <= pa5m.ALIGN * w and abs(dl) <= pa5m.ALIGN * w):
                    if dh > 0 and dl > 0 and nl and c[i] > o[i]:
                        state, d, stp, nsig = 3, 1, L[1], nsig + 1
                    elif dh < 0 and dl < 0 and nh and c[i] < o[i]:
                        state, d, stp, nsig = 3, -1, H[1], nsig + 1
    if state == 2:
        out.append((jin, N - 1, d, e, c[-1], r, "end"))
    return out, nsig


def main():
    months = pd.period_range("2020-09", "2026-04", freq="M").strftime("%Y-%m").tolist()
    D = {s: pa5m.load(s, months) for s in SYMS}
    core = [s for s in SYMS if s != "BTC"]
    NS, MAIN = pa5m.NS, pa5m.MAIN
    SW = {(s, n): pa5m.swings(D[s][0], n) for s in SYMS for n in NS}
    pa5m.sim = sim_trend  # pa5m.trades memanggil sim, di sini diganti sim sisi trend
    f = "`" * 3
    for mode, tpr, nt in VARS:
        pa5m.TPR = tpr
        tr, sig = {}, {}
        for n in NS:
            tr[n] = {}
            for s in SYMS:
                tr[n][s], sig[(n, s)] = pa5m.trades(s, D[s][0], D[s][1], n, mode, SW[(s, n)])
        W = {n: pd.concat([tr[n][s] for s in core]).sort_values("t", kind="stable").reset_index(drop=True) for n in NS}
        P = {n: pa5m.costed(W[n]) for n in NS}
        half = P[MAIN]["t"].iloc[0] + (P[MAIN]["t"].iloc[-1] - P[MAIN]["t"].iloc[0]) / 2
        span = (P[MAIN]["t"].iloc[-1] - P[MAIN]["t"].iloc[0]).days / 30.4
        rows = {}
        for n in NS:
            sg = sum(sig[(n, s)] for s in core)
            rows[n] = {"n": n, "sinyal": sg, "tp%": round(100 * (P[n]["kind"] == "tp").mean(), 1), "trade/bln": round(len(P[n]) / span), **summ(P[n], half)}
        T = P[MAIN]
        gt = gates.run_gates((T["g"] - T["fund"]).to_numpy(), T["fee"].to_numpy(), nt)
        m = rows[MAIN]
        ok = (gt["LOLOS"] and all(m[k] >= 1.2 for k in ("PF_IS", "PF_OOS")) and m["net/tr IS"] > 0 and m["net/tr OOS"] > 0
              and min(m["n_IS"], m["n_OOS"]) >= 30 and rows[2]["net/tr"] > 0 and rows[4]["net/tr"] > 0)
        tab = pd.DataFrame(rows.values())
        tab.loc[tab["n"] == MAIN, ["p_IS", "p_OOS", "fold", "gate"]] = [gt["p_IS"], gt["p_OOS"], gt["fold_pos"], "LOLOS" if gt["LOLOS"] else "GUGUR"]
        x2 = summ(pa5m.costed(W[MAIN], 2.0), half)["net/tr"]
        pk = []
        for s in SYMS:
            t = pa5m.costed(tr[MAIN][s])
            nn = (t["g"] - t["fee"] - t["fund"]).to_numpy()
            pk.append({"koin": s + (" (ref)" if s == "BTC" else ""), "trade": len(t), "gross/tr": round(t["g"].mean(), 3), "fee/tr": round(t["fee"].mean(), 3),
                       "fund/tr": round(t["fund"].mean(), 3), "net/tr": round(nn.mean(), 3), "net_R": round(nn.sum(), 1), "PF": pf(nn)})
        yr = T.assign(thn=T["t"].dt.year, net=T["g"] - T["fee"] - T["fund"]).groupby("thn").agg(
            trade=("g", "size"), gross_R=("g", "sum"), fee_R=("fee", "sum"), fund_R=("fund", "sum"), net_R=("net", "sum")).round(1).reset_index()
        tag = f"trend 5m {'trailing' if mode == 'A' else 'TP3R'}"
        bt._emit(f"\n### Price action {tag}, swing n={MAIN}, N_TRIED={nt}, alpha_adj={gt['alpha_adj']:.5f}. Net/trade bila slippage x2: {x2}. "
                 f"VONIS kriteria terkunci: {'LULUS' if ok else 'GUGUR'}\n" + f + "\n" + tab.to_string(index=False) + "\n" + f)
        bt._emit(f"\n### {tag} per koin (n={MAIN}, BTC = referensi)\n" + f + "\n" + pd.DataFrame(pk).to_string(index=False) + "\n" + f)
        bt._emit(f"\n### {tag} portofolio per tahun (n={MAIN})\n" + f + "\n" + yr.to_string(index=False) + "\n" + f)


if __name__ == "__main__":
    main()
