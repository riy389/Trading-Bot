#!/usr/bin/env python3
"""
UJI PRICE ACTION RANGE FALSE BREAKOUT (mean reversion) di 5m, 1h, 4h. Aturan beku, tidak di-tune.
Range, swing, data, biaya, funding, dan gate sama persis dengan pa5m.py (swing n=3, plateau n=2 dan n=4, holdout 2026-05-01 tidak dipakai).
RANGE = dua swing high terakhir sejajar dan dua swing low terakhir sejajar (selisih <= 25% tinggi range). RH = tertinggi dua swing high, RL = terendah dua swing low.
Sinyal: close candle i di luar batas range (breakout), lalu dalam maksimal 3 candle berikutnya ada candle yang close kembali di dalam range (di antara RL dan RH).
Kalau tidak, batal (breakout beneran, dilewati). Entry market di open candle berikutnya ke arah dalam range (tembus atas = short, tembus bawah = long).
SL = ekstrem harga selama di luar range (high tertinggi / low terendah dari candle breakout sampai candle re-entry). TP = tengah range (50%), limit.
R = jarak entry ke SL. Dilewati bila open entry sudah melewati tengah range atau SL. Satu percobaan per level, satu posisi per koin.
SL dan TP satu candle = SL dulu. Gap melewati SL = keluar di open. Tanpa batas waktu posisi.
Tiga varian: 5m (N_TRIED=60), 1h (61), 4h (62).
LULUS (dikunci sebelum lihat hasil), per varian: gate LOLOS, PF net >= 1,2 dan net/trade > 0 di IS dan OOS, >= 30 trade per paruh,
net/trade > 0 juga di n=2 dan n=4, dan net/trade > 0 di >= 7 dari 13 koin. Trade per bulan dan sensitivitas slippage x2 hanya dilaporkan.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

import backtest as bt
import derivtree as dt
import gates
import pa5m
from datacoins import SYMS
from utswing4h import load, pf, summ, to4h

WAITFB = 3
VARS = [("5m", 60), ("1h", 61), ("4h", 62)]


def sim(o, h, l, c, swh, swl, n, mode):
    o, h, l, c, swh, swl = (a.tolist() for a in (o, h, l, c, swh, swl))
    N, out, nsig, last = len(c), [], 0, None
    H, L = [], []
    state = d = jin = exp = 0
    mid = stp = ext = r = e = rh0 = rl0 = 0.0
    for i in range(N):
        if state == 3:
            e, state, jin = o[i], 2, i
            r = abs(e - stp)
            if r <= 0 or (d > 0 and not stp < e < mid) or (d < 0 and not mid < e < stp):
                state = 0
        elif state == 1:
            ext = min(ext, l[i]) if d > 0 else max(ext, h[i])
            if rl0 < c[i] < rh0:
                stp, state = ext, 3
            elif i >= exp or (d < 0 and c[i] <= rl0) or (d > 0 and c[i] >= rh0):
                state = 0
        if state == 2:
            x = kd = None
            if (d > 0 and o[i] <= stp) or (d < 0 and o[i] >= stp):
                x, kd = o[i], "sl"
            elif (d > 0 and l[i] <= stp) or (d < 0 and h[i] >= stp):
                x, kd = stp, "sl"
            elif (d > 0 and h[i] > mid) or (d < 0 and l[i] < mid):
                x, kd = (max(mid, o[i]) if d > 0 else min(mid, o[i])), "tp"
            if x is not None:
                out.append((jin, i, d, e, x, r, kd))
                state = 0
        elif state == 0 and i >= pa5m.WARM and len(H) == 2 and len(L) == 2:
            rh, rl = max(H), min(L)
            w = rh - rl
            if w > 0 and abs(H[1] - H[0]) <= pa5m.ALIGN * w and abs(L[1] - L[0]) <= pa5m.ALIGN * w:
                if c[i] > rh and last != (1, rh):
                    state, d, ext, last, nsig = 1, -1, h[i], (1, rh), nsig + 1
                    mid, rh0, rl0, exp = (rh + rl) / 2, rh, rl, i + WAITFB
                elif c[i] < rl and last != (-1, rl):
                    state, d, ext, last, nsig = 1, 1, l[i], (-1, rl), nsig + 1
                    mid, rh0, rl0, exp = (rh + rl) / 2, rh, rl, i + WAITFB
        j = i - n
        if j >= 0:
            if swh[j]:
                H = (H + [h[j]])[-2:]
            if swl[j]:
                L = (L + [l[j]])[-2:]
    if state == 2:
        out.append((jin, N - 1, d, e, c[-1], r, "end"))
    return out, nsig


def get(tf):
    if tf == "5m":
        months = pd.period_range("2020-09", "2026-04", freq="M").strftime("%Y-%m").tolist()
        return {s: pa5m.load(s, months) for s in SYMS}
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    months = sorted({(dt.START + timedelta(days=i)).isoformat()[:7] for i in range((end - dt.START).days + 1)})[:-1]
    raw = {s: load(s, months) for s in SYMS}
    if tf == "1h":
        return {s: (k[k.index < pa5m.HOLDOUT], f) for s, (k, f) in raw.items()}
    return {s: (to4h(k), f) for s, (k, f) in raw.items()}


def main():
    pa5m.sim = sim  # pa5m.trades memanggil sim lewat modul; logika false breakout menggantikannya di proses ini saja
    core = [s for s in SYMS if s != "BTC"]
    NS, MAIN = pa5m.NS, pa5m.MAIN
    f = chr(96) * 3
    for tf, nt in VARS:
        D = get(tf)
        SW = {(s, n): pa5m.swings(D[s][0], n) for s in SYMS for n in NS}
        tr, sig = {}, {}
        for n in NS:
            tr[n] = {}
            for s in SYMS:
                tr[n][s], sig[(n, s)] = pa5m.trades(s, D[s][0], D[s][1], n, "B", SW[(s, n)])
        W = {n: pd.concat([tr[n][s] for s in core]).sort_values("t", kind="stable").reset_index(drop=True) for n in NS}
        P = {n: pa5m.costed(W[n]) for n in NS}
        t0, t1 = P[MAIN]["t"].iloc[0], P[MAIN]["t"].iloc[-1]
        half, span = t0 + (t1 - t0) / 2, max((t1 - t0).days / 30.4, 1)
        rows = {}
        for n in NS:
            sg = sum(sig[(n, s)] for s in core)
            rows[n] = {"n": n, "sinyal": sg, "isi%": round(100 * len(P[n]) / max(sg, 1), 1), "tp%": round(100 * (P[n]["kind"] == "tp").mean(), 1),
                       "tpR": round(P[n].loc[P[n]["kind"] == "tp", "g"].mean(), 2), "trade/bln": round(len(P[n]) / span, 1), **summ(P[n], half)}
        T = P[MAIN]
        gt = gates.run_gates((T["g"] - T["fund"]).to_numpy(), T["fee"].to_numpy(), nt)
        pk = []
        for s in SYMS:
            t = pa5m.costed(tr[MAIN][s])
            nn = (t["g"] - t["fee"] - t["fund"]).to_numpy()
            pk.append({"koin": s + (" (ref)" if s == "BTC" else ""), "trade": len(t), "gross/tr": round(t["g"].mean(), 3), "fee/tr": round(t["fee"].mean(), 3),
                       "fund/tr": round(t["fund"].mean(), 3), "net/tr": round(nn.mean(), 3), "net_R": round(nn.sum(), 1), "PF": pf(nn)})
        pos = sum(r["net/tr"] > 0 for r in pk if "ref" not in r["koin"])
        m = rows[MAIN]
        ok = (gt["LOLOS"] and all(m[k] >= 1.2 for k in ("PF_IS", "PF_OOS")) and m["net/tr IS"] > 0 and m["net/tr OOS"] > 0
              and min(m["n_IS"], m["n_OOS"]) >= 30 and rows[2]["net/tr"] > 0 and rows[4]["net/tr"] > 0 and pos >= 7)
        tab = pd.DataFrame(rows.values())
        tab.loc[tab["n"] == MAIN, ["p_IS", "p_OOS", "fold", "gate"]] = [gt["p_IS"], gt["p_OOS"], gt["fold_pos"], "LOLOS" if gt["LOLOS"] else "GUGUR"]
        x2 = summ(pa5m.costed(W[MAIN], 2.0), half)["net/tr"]
        bt._emit(f"\n### Price action FALSE BREAKOUT {tf}, TP tengah range, swing n={MAIN}, N_TRIED={nt}, alpha_adj={gt['alpha_adj']:.5f}. Net/trade bila slippage x2: {x2}. "
                 f"Koin positif: {pos}/{len(core)}. VONIS kriteria terkunci: {'LULUS' if ok else 'GUGUR'}\n" + f + "\n" + tab.to_string(index=False) + "\n" + f)
        bt._emit(f"\n### False breakout {tf} per koin (n={MAIN}, BTC = referensi)\n" + f + "\n" + pd.DataFrame(pk).to_string(index=False) + "\n" + f)


if __name__ == "__main__":
    main()
