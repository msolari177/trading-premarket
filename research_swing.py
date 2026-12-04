"""Backtest swing (2 a 10 días, solo largos) con simulación de cartera, contra comprar y mantener SPY y QQQ.

Cartera: 100.000 USD, riesgo 1% del capital por partida, máximo 20% del capital por posición, máximo 5 posiciones.
Costo: spread de eToro descontado una vez por operación. Acciones reales x1 en eToro: sin costo nocturno.
Muestras: prueba = últimos 126 días hábiles; entrenamiento = el resto (desde que hay SMA 200).
Si en una vela se tocan stop y objetivo, se cuenta stop. Un gap bajo el stop sale en la apertura.

S1 Retroceso corto (RSI 2): cierre > SMA 200 y RSI 2 < 10. Compra en la apertura. Stop 2,5 ATR.
   Sale al cierre del primer día que cierre sobre la SMA 5, o a los 10 días.
S2 Ruptura de 20 días: cierre > SMA 50 > SMA 200. Orden stop en el máximo de 20 días. Stop 2 ATR.
   Sale al cierre si cierra bajo la SMA 20, o a los 10 días.
S3 Retroceso a la SMA 20: tendencia alcista (cierre > SMA 50, SMA 20 > SMA 50); ayer tocó la SMA 20 y cerró sobre ella.
   Compra en la apertura. Stop 1,5 ATR. Objetivo 2 R. Máximo 10 días.
S4 Rotación por momentum: el primer día de cada semana compra las de mayor subida a 3 meses con cierre > SMA 50.
   Stop 2 ATR. Sale al cierre del último día de la semana.
"""
import os

import numpy as np
import pandas as pd

from research import universe

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "research")
TEST_DAYS = 126
CAPITAL = 100_000
RISK = 0.01
MAX_EXPO = 0.20
SLOTS = 5
MAX_DAYS = 10


def indicators(df):
    d = df.copy()
    pc = d["Close"].shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    for n in (5, 20, 50, 200):
        d[f"SMA{n}"] = d["Close"].rolling(n).mean()
    delta = d["Close"].diff()
    g = delta.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    lo = (-delta.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    d["RSI2"] = 100 - 100 / (1 + g / lo.replace(0, np.nan))
    d["RET63"] = d["Close"] / d["Close"].shift(63) - 1
    d["HH20"] = d["High"].rolling(20).max()
    d["WEEK"] = d.index.to_period("W")
    return d


def walk(d, i, entry, stop, target, exit_fn, max_days):
    """Recorre desde el día i. Devuelve (j, precio_salida)."""
    O, H, L, C = d["Open"].values, d["High"].values, d["Low"].values, d["Close"].values
    last = min(len(d) - 1, i + max_days - 1)
    for j in range(i, last + 1):
        if L[j] <= stop:
            return j, (O[j] if (j > i and O[j] < stop) else stop)
        if target is not None and H[j] >= target:
            return j, (O[j] if (j > i and O[j] > target) else target)
        if exit_fn is not None and exit_fn(j):
            return j, C[j]
    return last, C[last]


def gen_trades(t, d, spread):
    trades = []
    O, H, C = d["Open"].values, d["High"].values, d["Close"].values
    atr, s5, s20, s50, s200 = (d[k].values for k in ("ATR", "SMA5", "SMA20", "SMA50", "SMA200"))
    rsi2, ret63, hh20, low = d["RSI2"].values, d["RET63"].values, d["HH20"].values, d["Low"].values
    idx = d.index
    week = d["WEEK"].values

    def add(rule, i, entry, stop, j, px, score):
        dist = entry - stop
        if dist <= 0:
            return
        r = (px - entry) / dist - spread * entry / dist
        trades.append({"regla": rule, "ticker": t, "entrada_fecha": idx[i], "salida_fecha": idx[j],
                       "entrada": entry, "stop": stop, "salida": px, "R": r, "score": score, "spread": spread})

    busy = {"S1": -1, "S2": -1, "S3": -1, "S4": -1}
    for i in range(201, len(d)):
        k = i - 1
        if np.isnan(s200[k]) or np.isnan(atr[k]):
            continue
        # S1
        if busy["S1"] < i and C[k] > s200[k] and rsi2[k] < 10:
            e = O[i]; st = e - 2.5 * atr[k]
            j, px = walk(d, i, e, st, None, lambda j: C[j] > s5[j], MAX_DAYS)
            add("S1", i, e, st, j, px, -rsi2[k]); busy["S1"] = j
        # S2
        if busy["S2"] < i and C[k] > s50[k] > s200[k] and C[k] < hh20[k] and H[i] >= hh20[k]:
            e = max(O[i], hh20[k]); st = e - 2.0 * atr[k]
            j, px = walk(d, i, e, st, None, lambda j: C[j] < s20[j], MAX_DAYS)
            add("S2", i, e, st, j, px, ret63[k]); busy["S2"] = j
        # S3
        if busy["S3"] < i and C[k] > s50[k] and s20[k] > s50[k] and low[k] <= s20[k] < C[k]:
            e = O[i]; st = e - 1.5 * atr[k]
            j, px = walk(d, i, e, st, e + 2 * (e - st), None, MAX_DAYS)
            add("S3", i, e, st, j, px, ret63[k]); busy["S3"] = j
        # S4
        if busy["S4"] < i and week[i] != week[k] and C[k] > s50[k] and not np.isnan(ret63[k]):
            e = O[i]; st = e - 2.0 * atr[k]
            end = i
            while end + 1 < len(d) and week[end + 1] == week[i]:
                end += 1
            j, px = walk(d, i, e, st, None, None, end - i + 1)
            add("S4", i, e, st, j, px, ret63[k]); busy["S4"] = j
    return trades


def simulate(rule_trades, closes, dates):
    """Cartera día a día con valoración a mercado. Devuelve serie de capital y operaciones tomadas."""
    by_entry = {}
    for tr in rule_trades:
        by_entry.setdefault(tr["entrada_fecha"], []).append(tr)
    cash = CAPITAL
    open_pos = []
    taken = []
    equity = []
    for day in dates:
        # salidas de hoy
        still = []
        for p in open_pos:
            if p["salida_fecha"] <= day:
                cash += p["units"] * p["salida"]
            else:
                still.append(p)
        open_pos = still
        # valor antes de entradas (para dimensionar)
        mtm = sum(p["units"] * closes[p["ticker"]].get(day, p["last"]) for p in open_pos)
        eq_now = cash + mtm
        held = {p["ticker"] for p in open_pos}
        for tr in sorted(by_entry.get(day, []), key=lambda x: -x["score"]):
            if len(open_pos) >= SLOTS:
                break
            if tr["ticker"] in held:
                continue
            dist = tr["entrada"] - tr["stop"]
            units = min(eq_now * RISK / dist, eq_now * MAX_EXPO / tr["entrada"])
            cost = units * tr["entrada"] * (1 + tr["spread"])
            if cost > cash:
                continue
            cash -= cost
            p = dict(tr, units=units, last=tr["entrada"])
            if tr["salida_fecha"] == day:
                cash += units * tr["salida"]
            else:
                open_pos.append(p)
            held.add(tr["ticker"])
            taken.append(p)
        for p in open_pos:
            p["last"] = closes[p["ticker"]].get(day, p["last"])
        equity.append(cash + sum(p["units"] * p["last"] for p in open_pos))
    return pd.Series(equity, index=dates), pd.DataFrame(taken)


def perf(eq):
    r = eq.pct_change().dropna()
    if len(r) < 2:
        return {}
    years = len(r) / 252
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
    dd = (eq / eq.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    return {"rentabilidad_total": round(eq.iloc[-1] / eq.iloc[0] - 1, 4), "rentabilidad_anual": round(cagr, 4),
            "caida_maxima": round(dd, 4), "volatilidad_anual": round(r.std() * np.sqrt(252), 4),
            "sharpe": round(sharpe, 2), "ret_anual_sobre_caida": round(cagr / -dd, 2) if dd < 0 else np.nan}


def main():
    import yfinance as yf
    spreads = universe()
    tickers = sorted(spreads)
    raw = yf.download(tickers, period="5y", interval="1d", auto_adjust=True, group_by="ticker", progress=False,
                      threads=True)
    data, closes = {}, {}
    for t in tickers:
        try:
            df = raw[t][["Open", "High", "Low", "Close"]].dropna()
        except KeyError:
            continue
        if len(df) < 400:
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None)
        data[t] = indicators(df)
        closes[t] = df["Close"].to_dict()
    dates = data["SPY"].index[201:]
    split = dates[-TEST_DAYS]

    all_trades = []
    for t, d in data.items():
        all_trades += gen_trades(t, d, spreads[t])
    trades = pd.DataFrame(all_trades)
    os.makedirs(OUT, exist_ok=True)

    rows, eqs = [], {}
    for rule in ("S1", "S2", "S3", "S4"):
        eq, taken = simulate([tr for tr in all_trades if tr["regla"] == rule], closes, dates)
        eqs[rule] = eq
        for name, sl in (("entrenamiento", eq[eq.index < split]), ("prueba", eq[eq.index >= split]), ("total", eq)):
            tk = taken[(taken["entrada_fecha"] >= sl.index[0]) & (taken["entrada_fecha"] <= sl.index[-1])] if len(taken) else taken
            rr = tk["R"] if len(tk) else pd.Series(dtype=float)
            rows.append({"estrategia": rule, "muestra": name, **perf(sl), "operaciones": len(tk),
                         "acierto": round(float((rr > 0).mean()), 4) if len(rr) else np.nan,
                         "expectativa_R": round(float(rr.mean()), 3) if len(rr) else np.nan,
                         "dias_medios": round(float((pd.to_datetime(tk["salida_fecha"]) - pd.to_datetime(tk["entrada_fecha"])).dt.days.mean()), 1) if len(tk) else np.nan})
        taken.to_csv(os.path.join(OUT, f"swing_operaciones_{rule}.csv"), index=False)
    for bm in ("SPY", "QQQ"):
        eq = pd.Series([closes[bm][d] for d in dates], index=dates) / closes[bm][dates[0]] * CAPITAL
        eqs[bm] = eq
        for name, sl in (("entrenamiento", eq[eq.index < split]), ("prueba", eq[eq.index >= split]), ("total", eq)):
            rows.append({"estrategia": f"Comprar y mantener {bm}", "muestra": name, **perf(sl)})

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "swing_resumen.csv"), index=False)
    pd.DataFrame(eqs).to_csv(os.path.join(OUT, "swing_capital.csv"))
    yearly = pd.DataFrame(eqs).resample("YE").last().pct_change()
    first = pd.DataFrame(eqs).iloc[0]
    yearly.iloc[0] = pd.DataFrame(eqs).resample("YE").last().iloc[0] / first - 1
    yearly.index = yearly.index.year
    yearly.round(4).to_csv(os.path.join(OUT, "swing_por_año.csv"))
    trades.groupby("regla")["R"].agg(["count", "mean"]).to_csv(os.path.join(OUT, "swing_señales_todas.csv"))
    print(res.to_string())
    print(yearly.round(3).to_string())


if __name__ == "__main__":
    main()
