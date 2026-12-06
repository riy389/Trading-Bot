#!/usr/bin/env python3
"""
UJI PRICE ACTION RANGE BREAKOUT DI 1h DAN 4h, exit TP 3R dan 4R. Aturan sama persis dengan pa5m.py, tidak di-tune:
range = dua swing high terakhir sejajar dan dua swing low terakhir sejajar (selisih <= 25% tinggi range); breakout = close di luar batas range;
tunggu pullback ke level, 1 candle konfirmasi (close kembali di sisi breakout dan searah), entry market di open berikutnya; SL = batas lawan range;
R = jarak entry ke SL; TP limit di 3R atau 4R (SL dulu bila satu candle menyentuh keduanya). Batal setelah 24 candle atau close melewati SL.
Swing n=3 (plateau n=2 dan n=4) dalam candle timeframe masing-masing. Candle Binance perp, 4h dari resample 1h, data setelah 2026-04-30 tidak dipakai.
Biaya sama dengan pa5m: entry taker 0,06% + setengah spread koin, exit SL sama, exit TP maker 0,02%, funding nyata. 13 koin selain BTC = portofolio, BTC referensi.
Empat varian: 1h TP3R (N_TRIED=54), 1h TP4R (55), 4h TP3R (56), 4h TP4R (57).
LULUS (dikunci sebelum lihat hasil), per varian: gate LOLOS, PF net >= 1,2 dan net/trade > 0 di IS dan OOS, >= 30 trade per paruh,
dan net/trade > 0 juga di n=2 dan n=4. Sensitivitas slippage x2 hanya dilaporkan.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

import backtest as bt
import derivtree as dt
import gates
import pa5m
from datacoins import SYMS
from utswing4h import load, pf, summ, to4h

VARS = [("1h", 3.0, 54), ("1h", 4.0, 55), ("4h", 3.0, 56), ("4h", 4.0, 57)]


def main():
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    months = sorted({(dt.START + timedelta(days=i)).isoformat()[:7] for i in range((end - dt.START).days + 1)})[:-1]
    raw = {s: load(s, months) for s in SYMS}
    D = {"1h": {s: (k[k.index < pa5m.HOLDOUT], f) for s, (k, f) in raw.items()},
         "4h": {s: (to4h(k), f) for s, (k, f) in raw.items()}}
    core = [s for s in SYMS if s != "BTC"]
    NS, MAIN = pa5m.NS, pa5m.MAIN
    SW = {(tf, s, n): pa5m.swings(D[tf][s][0], n) for tf in D for s in SYMS for n in NS}
    f = "`" * 3
    for tf, tpr, nt in VARS:
        pa5m.TPR = tpr
        tr, sig = {}, {}
        for n in NS:
            tr[n] = {}
            for s in SYMS:
                tr[n][s], sig[(n, s)] = pa5m.trades(s, D[tf][s][0], D[tf][s][1], n, "B", SW[(tf, s, n)])
        W = {n: pd.concat([tr[n][s] for s in core]).sort_values("t", kind="stable").reset_index(drop=True) for n in NS}
        P = {n: pa5m.costed(W[n]) for n in NS}
        half = P[MAIN]["t"].iloc[0] + (P[MAIN]["t"].iloc[-1] - P[MAIN]["t"].iloc[0]) / 2
        rows = {}
        for n in NS:
            sg = sum(sig[(n, s)] for s in core)
            rows[n] = {"n": n, "sinyal": sg, "isi%": round(100 * len(P[n]) / max(sg, 1), 1), "tp%": round(100 * (P[n]["kind"] == "tp").mean(), 1),
                       **summ(P[n], half)}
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
        tag = f"{tf} TP{tpr:g}R"
        bt._emit(f"\n### Price action range {tag}, swing n={MAIN}, N_TRIED={nt}, alpha_adj={gt['alpha_adj']:.5f}. Net/trade bila slippage x2: {x2}. "
                 f"VONIS kriteria terkunci: {'LULUS' if ok else 'GUGUR'}\n" + f + "\n" + tab.to_string(index=False) + "\n" + f)
        bt._emit(f"\n### {tag} per koin (n={MAIN}, BTC = referensi)\n" + f + "\n" + pd.DataFrame(pk).to_string(index=False) + "\n" + f)
        bt._emit(f"\n### {tag} portofolio per tahun (n={MAIN})\n" + f + "\n" + yr.to_string(index=False) + "\n" + f)


if __name__ == "__main__":
    main()
