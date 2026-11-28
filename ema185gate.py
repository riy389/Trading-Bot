#!/usr/bin/env python3
"""
GATE EMA185 4h LONG ONLY tanpa SL/TP (aturan video), 13 koin tanpa BTC (BTC dipakai penulis video untuk memilih parameter).
Binance, sebelum holdout. Satuan: return % per trade (bukan R). g = return kotor dikurangi funding, c = biaya 0,22%. Pooled urut waktu entry.
N_TRIED = 38 (29 + 8 varian + EMA185 video). Aturan sama dengan ema185video.py (diimpor dari sana).
LULUS (dikunci sebelum lihat hasil): gate LOLOS, PF net IS dan OOS >= 1,2, net/trade IS dan OOS > 0, >= 30 trade per paruh.
Paruh IS/OOS = 60%/40% trade berurutan waktu (sama dengan pembagian gate).
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import backtest as bt
import derivtree as dt
import ema185video as v
import gates
import utswing4h as u
from datacoins import SYMS
from derivrule1h import COST

N_TRIED = 38


def pf(x):
    w, l = x[x > 0].sum(), -x[x <= 0].sum()
    return round(float(w / l), 2) if l > 0 else float("inf")


def main():
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    months = sorted({(dt.START + timedelta(days=i)).isoformat()[:7] for i in range((end - dt.START).days + 1)})[:-1]
    T = {}
    for s in SYMS:
        k, f = u.load(s, months)
        k4 = u.to4h(k)
        T[s] = v.run(k4[k4.index < u.HOLDOUT], f)[0]
    core = [s for s in SYMS if s != "BTC"]
    P = pd.concat([T[s].assign(coin=s) for s in core]).sort_values("t", kind="stable").reset_index(drop=True)
    g = (P["g"] - P["fund"]).to_numpy()
    gt = gates.run_gates(g, np.full(len(P), COST), N_TRIED)
    net = g - COST
    k = int(len(P) * 0.6)
    a, b = net[:k], net[k:]
    ok = bool(gt["LOLOS"] and pf(a) >= 1.2 and pf(b) >= 1.2 and a.mean() > 0 and b.mean() > 0 and min(len(a), len(b)) >= 30)
    row = {"set": "13 koin", "trade": len(P), "net/tr%": round(100 * net.mean(), 2), "PF": pf(net),
           "n_IS": len(a), "n_OOS": len(b), "net/tr% IS": round(100 * a.mean(), 2), "net/tr% OOS": round(100 * b.mean(), 2),
           "PF_IS": pf(a), "PF_OOS": pf(b), "top10%": round(100 * float(np.sort(net)[::-1][:10].sum() / net.sum()), 1),
           "alpha_adj": round(gt["alpha_adj"], 5), "p_IS": gt["p_IS"], "p_OOS": gt["p_OOS"], "fold": gt["fold_pos"],
           "gate": "LOLOS" if gt["LOLOS"] else "GUGUR", "VONIS": "LULUS" if ok else "GUGUR"}
    P["net"] = net
    P["half"] = np.where(np.arange(len(P)) < k, "IS", "OOS")
    pc = P.groupby(["coin", "half"])["net"].agg(["count", "mean"]).unstack("half")
    pc = pd.DataFrame({"n_IS": pc[("count", "IS")], "net/tr% IS": (100 * pc[("mean", "IS")]).round(2),
                       "n_OOS": pc[("count", "OOS")], "net/tr% OOS": (100 * pc[("mean", "OOS")]).round(2)}).reset_index()
    f3 = "`" * 3
    bt._emit(f"\n### GATE EMA185 4h long-only tanpa SL/TP, 13 koin tanpa BTC, Binance, sebelum {u.HOLDOUT}, N_TRIED={N_TRIED}. "
             "Return % per trade setelah funding dan biaya 0,22%. top10% = porsi untung dari 10 trade terbesar\n"
             + f3 + "\n" + pd.DataFrame([row]).to_string(index=False) + "\n" + f3)
    bt._emit("\n### Per koin per paruh\n" + f3 + "\n" + pc.to_string(index=False) + "\n" + f3)


if __name__ == "__main__":
    main()
