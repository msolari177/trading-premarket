"""Backtest comparativo de reglas de 1 sesión (solo largos).

Muestra: 5 años de velas diarias. Entrenamiento = todo salvo los últimos 126 días hábiles; prueba = últimos 126 días.
Resultados en R, netos de spread. Si en la misma vela se tocan stop y objetivo, se cuenta stop.

Reglas (señal con el cierre de ayer, operación hoy):
  A  Ruptura: orden stop en máximo de ayer + 0,1 ATR; stop 0,75 ATR; objetivo 1,5 R; si no, cierre. (regla actual)
  B  Ruptura con stop amplio: igual entrada; stop 1,0 ATR; sin objetivo; salida al cierre.
  C  Retroceso en tendencia: tendencia alcista y RSI 14 entre 30 y 45; compra en la apertura; stop 1,0 ATR; objetivo 1 R.
  D  Cierre fuerte: tendencia alcista, RSI 40-75 y cierre de ayer en el 25% superior del rango; compra en la apertura;
     stop 0,75 ATR; sin objetivo; salida al cierre.
  E  Control: compra en la apertura todos los días con tendencia alcista; stop 1,0 ATR; salida al cierre.
Tendencia alcista = cierre > SMA 50 y SMA 20 > SMA 50.
"""
import json
import os

import numpy as np
import pandas as pd

from premarket import add_indicators

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "research")
TEST_DAYS = 126
DEFAULT_SPREAD = 0.0010

LIQUID = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "BRK-B", "JPM", "V", "LLY", "UNH", "XOM",
          "MA", "COST", "HD", "PG", "JNJ", "NFLX", "ABBV", "WMT", "BAC", "CRM", "ORCL", "AMD", "KO", "PEP", "MRK", "CVX",
          "ADBE", "TMO", "CSCO", "MCD", "ACN", "LIN", "INTU", "QCOM", "TXN", "DIS", "WFC", "IBM", "AMAT", "CAT", "GE",
          "NOW", "ISRG", "UBER", "PLTR", "MU", "SPY", "QQQ", "IWM", "SMH", "XLE", "XLF"]

P = {"atr_period": 14, "sma_fast": 20, "sma_slow": 50, "rsi_period": 14, "rsi_min": 40, "rsi_max": 75}


def universe():
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    spreads = {}
    for i in cfg["instruments"]:
        if i["tradable"]:
            spreads[i["yahoo"]] = i["spread_pct"]
    # El spread de MELI viene de una cotización previa a la apertura; se usa uno típico
    spreads["MELI"] = 0.0015
    for t in LIQUID:
        spreads.setdefault(t, DEFAULT_SPREAD)
    return spreads


def trade(o, h, l, c, entry_level, dist, target_r, spread):
    """Devuelve R neto o None si no se activa. entry_level None = compra en la apertura."""
    if entry_level is None:
        entry = o
    else:
        if h < entry_level:
            return None
        entry = max(o, entry_level)
    if dist <= 0 or np.isnan(dist):
        return None
    cost = spread * entry / dist
    stop = entry - dist
    if l <= stop:
        return -1.0 - cost
    if target_r is not None and h >= entry + target_r * dist:
        return target_r - cost
    return (c - entry) / dist - cost


def run_rules(df, spread):
    rows = []
    d = df
    up = (d["Close"] > d["SMA_S"]) & (d["SMA_F"] > d["SMA_S"])
    rng = (d["High"] - d["Low"]).replace(0, np.nan)
    close_pos = (d["Close"] - d["Low"]) / rng
    for i in range(1, len(d)):
        prev = d.iloc[i - 1]
        bar = d.iloc[i]
        if np.isnan(prev["ATR"]) or np.isnan(prev["SMA_S"]):
            continue
        o, h, l, c = bar["Open"], bar["High"], bar["Low"], bar["Close"]
        atr = prev["ATR"]
        is_up = bool(up.iloc[i - 1])
        rsi = prev["RSI"]
        day = d.index[i]
        if is_up and 40 <= rsi <= 75:
            lvl = prev["High"] + 0.1 * atr
            r = trade(o, h, l, c, lvl, 0.75 * atr, 1.5, spread)
            if r is not None:
                rows.append(("A", day, r))
            r = trade(o, h, l, c, lvl, 1.0 * atr, None, spread)
            if r is not None:
                rows.append(("B", day, r))
            if close_pos.iloc[i - 1] >= 0.75:
                rows.append(("D", day, trade(o, h, l, c, None, 0.75 * atr, None, spread)))
        if is_up and 30 <= rsi <= 45:
            rows.append(("C", day, trade(o, h, l, c, None, 1.0 * atr, 1.0, spread)))
        if is_up:
            rows.append(("E", day, trade(o, h, l, c, None, 1.0 * atr, None, spread)))
    return rows


def stats(r):
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return {"n": 0}
    wins, losses = r[r > 0], r[r <= 0]
    eq = np.cumsum(r)
    dd = np.max(np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq) if len(eq) else 0
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf
    se = r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else np.nan
    return {"n": len(r), "acierto": round(float((r > 0).mean()), 4), "expectativa_R": round(float(r.mean()), 4),
            "error_std_R": round(float(se), 4), "t_stat": round(float(r.mean() / se), 2) if se and se > 0 else np.nan,
            "factor_beneficio": round(float(pf), 3), "total_R": round(float(r.sum()), 1),
            "caida_max_R": round(float(dd), 1)}


def main():
    import yfinance as yf
    spreads = universe()
    tickers = sorted(spreads)
    raw = yf.download(tickers, period="5y", interval="1d", auto_adjust=False, group_by="ticker", progress=False,
                      threads=True)
    all_rows = []
    for t in tickers:
        try:
            df = raw[t][["Open", "High", "Low", "Close"]].dropna()
        except KeyError:
            print("sin datos", t)
            continue
        if len(df) < 300:
            print("pocos datos", t, len(df))
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = add_indicators(df, P)
        split = df.index[-TEST_DAYS]
        for rule, day, r in run_rules(df, spreads[t]):
            all_rows.append({"regla": rule, "ticker": t, "fecha": day, "R": r,
                             "muestra": "prueba" if day >= split else "entrenamiento"})
    trades = pd.DataFrame(all_rows).sort_values("fecha")
    os.makedirs(OUT, exist_ok=True)

    summ = []
    for (rule, sample), g in trades.groupby(["regla", "muestra"]):
        summ.append({"regla": rule, "muestra": sample, **stats(g["R"])})
    for rule, g in trades.groupby("regla"):
        summ.append({"regla": rule, "muestra": "total", **stats(g["R"])})
    pd.DataFrame(summ).sort_values(["regla", "muestra"]).to_csv(os.path.join(OUT, "resumen.csv"), index=False)

    trades["año"] = trades["fecha"].dt.year
    by_year = [{"regla": r, "año": y, **stats(g["R"])} for (r, y), g in trades.groupby(["regla", "año"])]
    pd.DataFrame(by_year).to_csv(os.path.join(OUT, "por_año.csv"), index=False)

    by_tk = []
    for (r, t, s), g in trades.groupby(["regla", "ticker", "muestra"]):
        by_tk.append({"regla": r, "ticker": t, "muestra": s, **stats(g["R"])})
    pd.DataFrame(by_tk).to_csv(os.path.join(OUT, "por_ticker.csv"), index=False)

    # Cartera: máximo 5 partidas por día, las primeras en orden alfabético (sin elegir a posteriori)
    port = []
    for (r, s), g in trades.groupby(["regla", "muestra"]):
        daily = g.groupby("fecha").head(5).groupby("fecha")["R"].sum()
        st = stats(daily.values)
        port.append({"regla": r, "muestra": s, "dias_con_operacion": st["n"],
                     "R_medio_por_dia": st.get("expectativa_R"), "total_R": st.get("total_R"),
                     "caida_max_R": st.get("caida_max_R")})
    pd.DataFrame(port).to_csv(os.path.join(OUT, "cartera_5_por_dia.csv"), index=False)
    print(pd.DataFrame(summ).sort_values(["regla", "muestra"]).to_string())


if __name__ == "__main__":
    main()
