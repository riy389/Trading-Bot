#!/usr/bin/env python3
"""EVALUASI PAPER TRADE UT 4h. Hanya membaca paper/, tidak mengubah apa pun.
Kriteria (dikunci 4 Des 2026, sebelum ada trade tertutup):
- ukuran utama = 13 koin tanpa BTC, net R = R_gross - R_fee - funding, tertutup + mengambang
- kurang dari 10 trade = BELUM CUKUP
- 10 trade atau lebih: LANJUT bila total net R >= 0 dan tanpa anomali, selain itu TINJAU
Funding dari Bitget (ccxt). Kalau gagal dianggap 0 dan ditandai."""
import json
import os

import ccxt
import pandas as pd

from datacoins import SYMS
from derivrule1h import COST

LOG, STATE, START = "paper/trades.csv", "paper/state.json", pd.Timestamp("2026-11-23")
MIN_N, BT_R, BT_PER_MONTH = 10, 0.179, 14
COLS = ["coin", "dir", "t_in", "t_out", "entry", "exit", "R_gross", "R_fee"]
ex = ccxt.bitget({"enableRateLimit": True, "options": {"defaultType": "swap"}})


def ms(t):
    return int(pd.Timestamp(t).timestamp() * 1000)


def funding_sum(coin, t_in, t_out):
    """Jumlah funding rate yang dilewati posisi (t_in <= settle < t_out). Return (jumlah, berhasil)."""
    try:
        rows, since, end, start = [], ms(t_in), ms(t_out), ms(t_in)
        for _ in range(20):
            b = ex.fetch_funding_rate_history(f"{coin}/USDT:USDT", since=since, limit=100)
            if not b:
                break
            rows += b
            last = max(x["timestamp"] for x in b)
            if last >= end or len(b) < 100:
                break
            since = last + 1
        return sum(x["fundingRate"] for x in rows if start <= x["timestamp"] < end), True
    except Exception as e:
        print("funding gagal", coin, e)
        return 0.0, False


def md(df):
    if df.empty:
        return "(kosong)"
    h = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "\n".join("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.itertuples(index=False))


def ringkas(x):
    c, o = x[x.status == "tutup"], x[x.status == "terbuka"]
    return dict(tutup=len(c), terbuka=len(o), net_tutup=c.net.sum(), net_float=o.net.sum(), total=x.net.sum())


def main():
    now = pd.Timestamp.now("UTC").tz_localize(None)
    tr = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=COLS)
    st = json.load(open(STATE)) if os.path.exists(STATE) else {"pos": {}}
    for c in ("t_in", "t_out"):
        tr[c] = pd.to_datetime(tr[c], errors="coerce")
    bad = tr[tr[COLS].isna().any(axis=1) | ~tr["dir"].isin([1, -1]) | ~tr["coin"].isin(SYMS)]
    ok = tr.drop(bad.index)
    an = []
    if len(bad):
        an.append(f"{len(bad)} baris tidak valid (kosong / arah / koin)")
    if ok.duplicated(["coin", "t_in"]).any():
        an.append("baris ganda (coin + t_in)")
    if ((ok["t_out"] < ok["t_in"]) | (ok["t_out"] > now)).any():
        an.append("waktu keluar < masuk atau di masa depan")
    if (ok["R_gross"].astype(float) < -1.5).any():
        an.append("R_gross < -1.5")

    rows, nf = [], 0

    def add(coin, d, t_in, t_out, g, fee, status):
        nonlocal nf
        s, good = funding_sum(coin, t_in, t_out if status == "tutup" else now)
        nf += not good
        fund = d * s * fee / COST  # fee/COST = entry/r
        rows.append(dict(coin=coin, d=int(d), t_in=t_in, t_out=t_out if status == "tutup" else pd.NaT, status=status,
                         g=float(g), fee=float(fee), fund=fund, net=float(g) - float(fee) - fund))

    for _, r in ok.iterrows():
        add(r["coin"], r["dir"], r["t_in"], r["t_out"], r["R_gross"], r["R_fee"], "tutup")
    for c, p in st["pos"].items():
        try:
            px = float(ex.fetch_ticker(f"{c}/USDT:USDT")["last"])
        except Exception as e:
            an.append(f"harga {c} gagal: {e}")
            continue
        add(c, p["d"], pd.Timestamp(p["t"]), None, p["d"] * (px - p["e"]) / p["r"], COST * p["e"] / p["r"], "terbuka")

    a = pd.DataFrame(rows, columns=["coin", "d", "t_in", "t_out", "status", "g", "fee", "fund", "net"])
    for c, g in a.groupby("coin"):
        g = g.sort_values("t_in")
        if (g["t_in"].iloc[1:].to_numpy() < g["t_out"].fillna(now).iloc[:-1].to_numpy()).any():
            an.append(f"posisi {c} tumpang tindih")

    main_, btc = a[a.coin != "BTC"], a[a.coin == "BTC"]
    n = len(main_)
    tot = main_.net.sum()
    if n < MIN_N:
        v = f"BELUM CUKUP (n={n} < {MIN_N})" + (" + ADA ANOMALI" if an else "")
    elif an or tot < 0:
        v = "TINJAU"
    else:
        v = "LANJUT"

    days = (now - START).days
    L = [f"# Evaluasi paper trade UT 4h ({now:%Y-%m-%d %H:%M} UTC, hari ke-{days})", "",
         f"**Vonis: {v}**", f"- 13 koin tanpa BTC: {ringkas(main_)}", f"- BTC (referensi): {ringkas(btc)}",
         f"- Anomali: {'; '.join(an) if an else 'tidak ada'}"]
    if nf:
        L.append(f"- PERHATIAN: funding gagal untuk {nf} trade (dianggap 0)")
    L.append(f"- Frekuensi: entry aktual {n}, perkiraan backtest {BT_PER_MONTH / 30 * days:.1f} ({BT_PER_MONTH}/bulan). Backtest {BT_R} R/trade")
    pc = pd.DataFrame([dict(coin=c, **ringkas(g)) for c, g in a.groupby("coin")])
    cl = main_[main_.status == "tutup"]
    pm = pd.DataFrame([dict(bulan=str(m), n=len(g), net=g.net.sum(), hit_pct=100 * (g.net > 0).mean())
                       for m, g in cl.groupby(cl["t_out"].dt.to_period("M"))])
    tl = a.assign(arah=a.d.map({1: "LONG", -1: "SHORT"}), masuk=a.t_in.dt.strftime("%m-%d %H:%M"),
                  keluar=a.t_out.dt.strftime("%m-%d %H:%M").fillna(a.status), R_pct=100 * COST / a.fee)
    tl = tl[["coin", "arah", "masuk", "keluar", "R_pct", "g", "fee", "fund", "net"]].tail(50)
    L += ["", "## Per koin", md(pc), "", "## Per bulan (trade tertutup, 13 koin)", md(pm), "", "## Daftar trade (maks 50 terakhir)", md(tl)]
    out = "\n".join(L)
    print(out)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(out + "\n")


if __name__ == "__main__":
    main()
