#!/usr/bin/env python3
"""
UJI PRICE ACTION 5m: BREAKOUT DARI RANGE + ENTRY PULLBACK (konfirmasi 1 candle). Aturan beku, tidak di-tune. Dua varian exit diuji.
Candle 5m Binance perp (monthly klines), data setelah 2026-05-01 tidak dipakai (holdout). 13 koin selain BTC = satu portofolio, BTC referensi.
Swing: high[j] lebih tinggi dari n candle kiri dan n candle kanan (n=3; plateau dicek n=2 dan n=4). Swing terkonfirmasi di close candle j+n.
RANGE = dua swing high terakhir sejajar dan dua swing low terakhir sejajar (selisih <= 25% tinggi range). Resistance RH = yang tertinggi dari dua swing high,
support RL = yang terendah dari dua swing low. Selain itu (trend atau bentuk lain) tidak di-trade. Trade: close candle i melewati RH (long) / RL (short),
dinilai dengan swing yang terkonfirmasi sebelum candle i. Satu percobaan per level (level sama tidak diulang).
Entry: setelah breakout tunggu pullback (long: low <= RH; short: high >= RL), lalu 1 candle konfirmasi = candle (boleh candle pullback itu sendiri)
yang close kembali di atas level dan bullish (short: di bawah level dan bearish). Entry market di open candle berikutnya. Batal kalau 24 candle
tanpa konfirmasi atau ada close melewati SL. Satu setup/posisi per koin. SL awal = RL (long) / RH (short). R = jarak entry ke SL.
SL dan TP satu candle = SL dulu. Gap melewati SL = keluar di open.
Varian A TRAIL: SL naik (long) ke swing low yang terbentuk sesudah isi dan lebih tinggi dari SL, berlaku candle berikutnya setelah terkonfirmasi. Tanpa TP.
Varian B TP: target tetap 2R (limit), SL tetap.
Biaya (persen harga): entry market taker 0,06% + setengah spread koin; exit SL sama; exit TP limit maker 0,02%. Dalam R = persen / (R / entry).
Setengah spread dari order book Bitget 5 Des 2026 (BTC ETH SOL NEAR TRX ATOM DOT); 7 koin lain default 0,005%.
Funding nyata dari riwayat Binance seperti utswing4h. Modal dan jumlah posisi tidak dibatasi.
LULUS (dikunci sebelum lihat hasil), per varian: gate LOLOS (N_TRIED=52 untuk A, 53 untuk B), PF net >= 1,2 dan net/trade > 0 di IS dan OOS,
>= 30 trade per paruh, dan net/trade > 0 juga di n=2 dan n=4. Sensitivitas slippage x2 hanya dilaporkan.
"""
import numpy as np
import pandas as pd

import backtest as bt
import derivtree as dt
import gates
from datacoins import SYMS, parse_k1h
from utswing4h import pf, summ

HOLDOUT, WARM, WAIT, MAIN, NS, TPR, ALIGN = "2026-05-01", 50, 24, 3, (2, 3, 4), 2.0, 0.25
NT = {"A": 52, "B": 53}
MAKER, TAKER, HALF_DEF = 0.0002, 0.0006, 0.00005
HALF = {"BTC": 1e-6, "ETH": 4e-6, "SOL": 9e-6, "NEAR": 2e-5, "TRX": 4e-5, "ATOM": 5.6e-4, "DOT": 9.9e-4}


def load(s, months):
    p, mk = s + "USDT", (lambda t: t.strftime("%Y-%m"))
    k = dt.load_set(f"{s}_klines5m", f"{dt.B}/monthly/klines/{p}/5m/{p}-5m-{{d}}.zip", parse_k1h, months, mk)
    f = dt.load_set(f"{s}_funding", f"{dt.B}/monthly/fundingRate/{p}/{p}-fundingRate-{{d}}.zip", dt.parse_f, months, mk)
    return k[k.index < HOLDOUT], f


def swings(k, n):
    res = []
    for col, fn, cmp in (("high", "max", np.greater), ("low", "min", np.less)):
        s = k[col].reset_index(drop=True)
        lm = getattr(s.rolling(n), fn)().shift(1)
        rm = getattr(s[::-1].rolling(n), fn)()[::-1].shift(-1)
        res.append((cmp(s, lm) & cmp(s, rm)).to_numpy())
    return res


def sim(o, h, l, c, swh, swl, n, mode):
    o, h, l, c, swh, swl = (a.tolist() for a in (o, h, l, c, swh, swl))
    N, out, nsig, last = len(c), [], 0, None
    H, L = [], []
    state = d = jin = exp = 0
    lvl = stp = tp = r = e = 0.0
    touched = False
    for i in range(N):
        if state == 3:
            e, state, jin = o[i], 2, i
            r = abs(e - stp)
            tp = e + d * TPR * r
            if r <= 0 or (d > 0 and e <= stp) or (d < 0 and e >= stp):
                state = 0
        elif state == 1:
            if i > exp or (d > 0 and c[i] < stp) or (d < 0 and c[i] > stp):
                state = 0
            else:
                if (d > 0 and l[i] <= lvl) or (d < 0 and h[i] >= lvl):
                    touched = True
                if touched and ((d > 0 and c[i] > lvl and c[i] > o[i]) or (d < 0 and c[i] < lvl and c[i] < o[i])):
                    state = 3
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
        elif state == 0 and i >= WARM and len(H) == 2 and len(L) == 2:
            rh, rl = max(H), min(L)
            w = rh - rl
            if w > 0 and abs(H[1] - H[0]) <= ALIGN * w and abs(L[1] - L[0]) <= ALIGN * w:
                if c[i] > rh and last != (1, rh):
                    state, d, lvl, stp, exp, last, nsig, touched = 1, 1, rh, rl, i + WAIT, (1, rh), nsig + 1, False
                elif c[i] < rl and last != (-1, rl):
                    state, d, lvl, stp, exp, last, nsig, touched = 1, -1, rl, rh, i + WAIT, (-1, rl), nsig + 1, False
        j = i - n
        if j >= 0:
            if swh[j]:
                H = (H + [h[j]])[-2:]
            if swl[j]:
                L = (L + [l[j]])[-2:]
            if state == 2 and mode == "A" and j >= jin:
                if d > 0 and swl[j] and l[j] > stp:
                    stp = l[j]
                elif d < 0 and swh[j] and h[j] < stp:
                    stp = h[j]
    if state == 2:
        out.append((jin, N - 1, d, e, c[-1], r, "end"))
    return out, nsig


def trades(s, k, f, n, mode, sw):
    o, h, l, c = (k[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    out, nsig = sim(o, h, l, c, sw[0], sw[1], n, mode)
    if not out:
        return pd.DataFrame(columns=["coin", "t", "g", "sp", "kind", "fund"]), nsig
    ts = k.index.to_numpy().astype("datetime64[ns]")
    ji, xi, d, e, x, r, kd = zip(*out)
    ji, xi, d, e, x, r = (np.array(z, dtype=float) for z in (ji, xi, d, e, x, r))
    t0, tx = ts[ji.astype(int)], ts[xi.astype(int)]
    ft, cs = f.index.to_numpy().astype("datetime64[ns]"), np.r_[0.0, np.cumsum(f["rate"].fillna(0).to_numpy())]
    fs = cs[np.searchsorted(ft, tx)] - cs[np.searchsorted(ft, t0)]
    sp = r / e
    return pd.DataFrame({"coin": s, "t": t0, "g": d * (x - e) / r, "sp": sp, "kind": list(kd), "fund": d * fs / sp}), nsig


def costed(T, scale=1.0):
    tp = (T["kind"] == "tp").to_numpy()
    half = T["coin"].map(HALF).fillna(HALF_DEF).to_numpy() * scale
    return T.assign(fee=(TAKER + half + np.where(tp, MAKER, TAKER + half)) / T["sp"])


def main():
    months = pd.period_range("2020-09", "2026-04", freq="M").strftime("%Y-%m").tolist()
    D = {s: load(s, months) for s in SYMS}
    core = [s for s in SYMS if s != "BTC"]
    SW = {(s, n): swings(D[s][0], n) for s in SYMS for n in NS}
    f = "`" * 3
    for mode in "AB":
        raw, sig = {}, {}
        for n in NS:
            raw[n] = {}
            for s in SYMS:
                raw[n][s], sig[(n, s)] = trades(s, D[s][0], D[s][1], n, mode, SW[(s, n)])
        W = {n: pd.concat([raw[n][s] for s in core]).sort_values("t", kind="stable").reset_index(drop=True) for n in NS}
        P = {n: costed(W[n]) for n in NS}
        half = P[MAIN]["t"].iloc[0] + (P[MAIN]["t"].iloc[-1] - P[MAIN]["t"].iloc[0]) / 2
        rows = {}
        for n in NS:
            sg = sum(sig[(n, s)] for s in core)
            rows[n] = {"n": n, "sinyal": sg, "isi%": round(100 * len(P[n]) / max(sg, 1), 1), "tp%": round(100 * (P[n]["kind"] == "tp").mean(), 1),
                       **summ(P[n], half)}
        T = P[MAIN]
        gt = gates.run_gates((T["g"] - T["fund"]).to_numpy(), T["fee"].to_numpy(), NT[mode])
        m = rows[MAIN]
        ok = (gt["LOLOS"] and all(m[k] >= 1.2 for k in ("PF_IS", "PF_OOS")) and m["net/tr IS"] > 0 and m["net/tr OOS"] > 0
              and min(m["n_IS"], m["n_OOS"]) >= 30 and rows[2]["net/tr"] > 0 and rows[4]["net/tr"] > 0)
        tab = pd.DataFrame(rows.values())
        tab.loc[tab["n"] == MAIN, ["p_IS", "p_OOS", "fold", "gate"]] = [gt["p_IS"], gt["p_OOS"], gt["fold_pos"], "LOLOS" if gt["LOLOS"] else "GUGUR"]
        x2 = summ(costed(W[MAIN], 2.0), half)["net/tr"]
        pk = []
        for s in SYMS:
            t = costed(raw[MAIN][s])
            nn = (t["g"] - t["fee"] - t["fund"]).to_numpy()
            pk.append({"koin": s + (" (ref)" if s == "BTC" else ""), "trade": len(t), "gross/tr": round(t["g"].mean(), 3), "fee/tr": round(t["fee"].mean(), 3),
                       "fund/tr": round(t["fund"].mean(), 3), "net/tr": round(nn.mean(), 3), "net_R": round(nn.sum(), 1), "PF": pf(nn)})
        yr = T.assign(thn=T["t"].dt.year, net=T["g"] - T["fee"] - T["fund"]).groupby("thn").agg(
            trade=("g", "size"), gross_R=("g", "sum"), fee_R=("fee", "sum"), fund_R=("fund", "sum"), net_R=("net", "sum")).round(1).reset_index()
        bt._emit(f"\n### Price action 5m varian {mode} ({'trailing struktur' if mode == 'A' else 'TP 2R'}), swing n={MAIN}, N_TRIED={NT[mode]}, alpha_adj={gt['alpha_adj']:.5f}. "
                 f"Biaya maker/taker + setengah spread + funding nyata. Net/trade bila slippage x2: {x2}. "
                 f"VONIS kriteria terkunci: {'LULUS' if ok else 'GUGUR'}\n" + f + "\n" + tab.to_string(index=False) + "\n" + f)
        bt._emit(f"\n### Varian {mode} per koin (n={MAIN}, BTC = referensi)\n" + f + "\n" + pd.DataFrame(pk).to_string(index=False) + "\n" + f)
        bt._emit(f"\n### Varian {mode} portofolio per tahun (n={MAIN})\n" + f + "\n" + yr.to_string(index=False) + "\n" + f)


if __name__ == "__main__":
    main()
