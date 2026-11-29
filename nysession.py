#!/usr/bin/env python3
"""
UJI NY SESSION 5m (BTC Bitget, cache 5m, sebelum holdout 2026-05-01). Aturan dari Riyanto, tidak di-tune:
Sesi NY = 09:30 ET (America/New_York, otomatis DST). Candle 5m pertama (09:30-09:35) hijau -> BUY, merah -> SELL (doji dilewati),
entry di open candle berikutnya. Maks 1 trade per hari, Sabtu-Minggu (waktu NY) tidak ada entry.
Posisi yang belum kena SL/TP ditutup di close 16:00 ET (close candle 15:55). SL/TP dicek intrabar; SL dan TP di candle 5m yang sama = SL dulu.
Swing = pivot 5 (5 candle kiri dan kanan, baru ada setelah 5 candle kanan selesai); long: pivot low di bawah entry, short: pivot high di atas entry; lookback 288 candle.
Varian: A1-A3 SL swing, TP 1R/2R/3R; B1-B3 SL di ujung candle sinyal + buffer 0,05%, TP 1R/2R/3R;
C SL swing, TP di likuiditas terdekat searah (high/low hari ET sebelumnya atau swing 5m), RR minimal 1.
Jarak SL > 2% dilewati. Biaya 0,22% per trade (dalam R = 0,22% / jarak SL), tanpa funding.
Pembanding: arah acak (20 seed) di hari dan SL/TP yang sama.
Gate: N_TRIED = 45 (38 + 7 varian), per varian.
LULUS (dikunci sebelum lihat hasil): gate LOLOS, PF net IS dan OOS >= 1,2, net/trade IS dan OOS > 0, >= 30 trade per paruh.
"""
from datetime import timedelta

import numpy as np
import pandas as pd

import backtest as bt
import gates

OPEN_HM, CLOSE_HM = 9 * 60 + 30, 15 * 60 + 55  # menit ET: candle sinyal 09:30, candle terakhir 15:55 (close 16:00)
N_TRIED, PIV, LOOK, MAXSL, BUF, COST = 45, 5, 288, 0.02, 0.0005, 0.0022
HOLDOUT, NY = "2026-05-01", "America/New_York"
VAR = {"A1": ("swing", 1.0), "A2": ("swing", 2.0), "A3": ("swing", 3.0),
       "B1": ("candle", 1.0), "B2": ("candle", 2.0), "B3": ("candle", 3.0), "C": ("swing", "liq")}


def prep(d):
    t = pd.to_datetime(d["ts"], utc=True)
    keep = (t < pd.Timestamp(HOLDOUT, tz="UTC")).to_numpy()
    d, t = d[keep].reset_index(drop=True), t[keep].reset_index(drop=True)
    loc = t.dt.tz_convert(NY)
    hm, wd, day = (loc.dt.hour * 60 + loc.dt.minute).to_numpy(), loc.dt.dayofweek.to_numpy(), loc.dt.date.to_numpy()
    o, h, l, c = (d[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    ts = t.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]")
    ie = np.flatnonzero(hm == CLOSE_HM)
    end_of = dict(zip(day[ie], ie))
    dh, dl = pd.Series(h).groupby(day).max().to_dict(), pd.Series(l).groupby(day).min().to_dict()
    full = np.timedelta64(CLOSE_HM - OPEN_HM, "m")
    sess = []
    for s0 in np.flatnonzero((hm == OPEN_HM) & (wd < 5)):
        e0 = end_of.get(day[s0])
        if e0 is None or e0 <= s0 + 1 or ts[e0] - ts[s0] != full:  # sesi tidak lengkap (gap data) dilewati
            continue
        pv = day[s0] - timedelta(days=1)
        sess.append((s0, e0, dh.get(pv, np.nan), dl.get(pv, np.nan)))
    pl = pd.Series(l).rolling(2 * PIV + 1, center=True).min().to_numpy() == l
    ph = pd.Series(h).rolling(2 * PIV + 1, center=True).max().to_numpy() == h
    return dict(o=o, h=h, l=l, c=c, ts=ts, pl=pl, ph=ph, sess=sess)


def swing(S, s, e, d):
    flag, val = (S["pl"], S["l"]) if d > 0 else (S["ph"], S["h"])
    lo = max(0, s - LOOK - PIV - 1)
    for j in (np.flatnonzero(flag[lo:s - PIV]) + lo)[::-1]:
        if (val[j] < e) if d > 0 else (val[j] > e):
            return val[j]
    return None


def liq(S, s, e, d, pH, pL):
    lo = max(0, s - LOOK - PIV - 1)
    if d > 0:
        v = S["h"][np.flatnonzero(S["ph"][lo:s - PIV]) + lo]
        cand = list(v[v > e]) + ([pH] if pH > e else [])
        return min(cand) if cand else None
    v = S["l"][np.flatnonzero(S["pl"][lo:s - PIV]) + lo]
    cand = list(v[v < e]) + ([pL] if pL < e else [])
    return max(cand) if cand else None


def trades(S, kind, mode, rnd=None):
    o, h, l, c, ts = S["o"], S["h"], S["l"], S["c"], S["ts"]
    out = []
    for k, (s0, e0, pH, pL) in enumerate(S["sess"]):
        s = s0 + 1
        d = 1 if c[s0] > o[s0] else -1 if c[s0] < o[s0] else 0
        if d == 0:
            continue
        if rnd is not None:
            d = int(rnd[k])
        e = o[s]
        sl = swing(S, s, e, d) if kind == "swing" else (l[s0] - e * BUF if d > 0 else h[s0] + e * BUF)
        if sl is None or (d > 0 and sl >= e) or (d < 0 and sl <= e) or abs(e - sl) / e > MAXSL:
            continue
        r = abs(e - sl)
        tp = liq(S, s, e, d, pH, pL) if mode == "liq" else e + d * mode * r
        if tp is None or (mode == "liq" and abs(tp - e) / r < 1):
            continue
        x, how = None, "t"
        for q in range(s, e0 + 1):
            hs = (l[q] <= sl) if d > 0 else (h[q] >= sl)
            hp = (h[q] >= tp) if d > 0 else (l[q] <= tp)
            if hs:
                x, how = sl, ("a" if hp else "s")
                break
            if hp:
                x, how = tp, "p"
                break
        if x is None:
            x = c[e0]
        out.append((ts[s], d, d * (x - e) / r, COST * e / r, r / e, how))
    return pd.DataFrame(out, columns=["t", "side", "g", "fee", "sp", "how"])


def pf(x):
    m = -x[x < 0].sum()
    return round(float(x[x > 0].sum() / m), 2) if m > 0 else float("nan")


def main():
    import ccxt
    ex = ccxt.bitget({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    ex.load_markets()
    d = bt.fetch_ohlcv_cached(ex, bt.PAIRS[0], "5m", bt.DAYS_BACK_TF["5m"])
    if d is None:
        raise SystemExit("data 5m kosong/ditolak (jalankan Run Cek Data)")
    S = prep(d)
    f3 = "`" * 3
    hrs = pd.Series([pd.Timestamp(S["ts"][s0]).hour for s0, *_ in S["sess"]]).value_counts().sort_index()
    bt._emit(f"\n### NY session 5m BTC (Bitget, sebelum {HOLDOUT}, N_TRIED={N_TRIED}). Sesi lengkap: {len(S['sess'])} hari, "
             f"{str(S['ts'][S['sess'][0][0]])[:10]} s/d {str(S['ts'][S['sess'][-1][0]])[:10]}. Biaya 0,22%, tanpa funding\n"
             f"Jam UTC candle sinyal (harus 13 = DST, 14 = musim dingin; menit :30):\n" + f3 + "\n" + hrs.to_string() + "\n" + f3)
    r1, r2, r3 = [], [], []
    for v, (kind, mode) in VAR.items():
        T = trades(S, kind, mode)
        if len(T) < 10:
            r1.append({"var": v, "trade": len(T)})
            continue
        g, fee = T["g"].to_numpy(), T["fee"].to_numpy()
        nt = g - fee
        half = T["t"].iloc[0] + (T["t"].iloc[-1] - T["t"].iloc[0]) / 2
        early = (T["t"] < half).to_numpy()
        gt = gates.run_gates(g, fee, N_TRIED)
        sm = dict(zip(("n_IS", "n_OOS", "net IS", "net OOS", "PF_IS", "PF_OOS"),
                      (int(early.sum()), int((~early).sum()), round(nt[early].mean(), 3), round(nt[~early].mean(), 3), pf(nt[early]), pf(nt[~early]))))
        ok = gt["LOLOS"] and sm["PF_IS"] >= 1.2 and sm["PF_OOS"] >= 1.2 and sm["net IS"] > 0 and sm["net OOS"] > 0 and min(sm["n_IS"], sm["n_OOS"]) >= 30
        r1.append({"var": v, "trade": len(T), "gross/tr": round(g.mean(), 3), "fee/tr": round(fee.mean(), 3), "net/tr": round(nt.mean(), 3),
                   "net_R": round(nt.sum(), 1), **sm, "p_IS": gt["p_IS"], "p_OOS": gt["p_OOS"], "fold": gt["fold_pos"],
                   "gate": "LOLOS" if gt["LOLOS"] else "GUGUR", "VONIS": "LULUS" if ok else "GUGUR"})
        rg = []
        for sd in range(20):
            rr = np.random.default_rng(sd).choice([-1, 1], size=len(S["sess"]))
            Tr = trades(S, kind, mode, rr)
            rg.append(Tr["g"].mean() if len(Tr) else np.nan)
        how = T["how"]
        r2.append({"var": v, "SL%": round(how.isin(["s", "a"]).mean() * 100, 1), "TP%": round((how == "p").mean() * 100, 1),
                   "waktu%": round((how == "t").mean() * 100, 1), "SL&TP_sama_candle": int((how == "a").sum()),
                   "SL_rata%": round(T["sp"].mean() * 100, 2), "acak gross/tr": round(float(np.nanmean(rg)), 3), "acak sd": round(float(np.nanstd(rg)), 3)})
        for nm, mk in (("SL<0,3%", T["sp"] < 0.003), ("SL>=0,3%", T["sp"] >= 0.003)):
            mk = mk.to_numpy()
            if mk.any():
                r3.append({"var": v, "jarak": nm, "trade": int(mk.sum()), "gross/tr": round(g[mk].mean(), 3), "fee/tr": round(fee[mk].mean(), 3),
                           "net/tr": round(nt[mk].mean(), 3)})
    for ttl, rows in (("Hasil per varian (gate + kriteria terkunci)", r1), ("Exit, rata-rata SL, pembanding arah acak (20 seed)", r2),
                      ("Per kelompok jarak SL", r3)):
        bt._emit(f"\n### {ttl}\n" + f3 + "\n" + pd.DataFrame(rows).to_string(index=False) + "\n" + f3)


if __name__ == "__main__":
    main()
