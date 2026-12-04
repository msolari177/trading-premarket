"""Proceso diario pre-apertura de EE. UU.

Corre antes de la apertura de Nueva York y escribe en data/:
  watchlist.csv  todos los instrumentos de las watchlists con indicadores y señal
  plan.csv       hasta N partidas del día (entrada, stop, objetivo, estadística histórica)
  history.csv    registro acumulado de partidas; las del día anterior se evalúan solas

Estrategia (solo largos, horizonte 1 sesión):
  Filtro    cierre > SMA lenta, SMA rápida > SMA lenta, RSI entre rsi_min y rsi_max
  Entrada   orden stop en máximo de ayer + entry_buffer_atr * ATR (si abre por encima, entra en la apertura)
  Stop      entrada - stop_atr_mult * ATR
  Objetivo  entrada + target_r * R
  Salida    stop, objetivo o cierre de la sesión (si stop y objetivo ocurren el mismo día se cuenta stop)
La "tasa de acierto" es la frecuencia histórica de la misma regla en ese activo (backtest_days),
neta del spread de eToro. No es una probabilidad garantizada.
"""
import json
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
NY = ZoneInfo("America/New_York")


def load_config():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def fetch_history(yahoo_symbols):
    import yfinance as yf
    out = {}
    for sym in yahoo_symbols:
        try:
            df = yf.Ticker(sym).history(period="2y", interval="1d", auto_adjust=False)
        except Exception as e:  # noqa: BLE001
            print(f"[aviso] {sym}: {e}", file=sys.stderr)
            continue
        if df is None or df.empty:
            print(f"[aviso] {sym}: sin datos", file=sys.stderr)
            continue
        df = df[["Open", "High", "Low", "Close"]].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        out[sym] = df
    return out


def add_indicators(df, p):
    df = df.copy()
    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / p["atr_period"], adjust=False).mean()
    df["SMA_F"] = df["Close"].rolling(p["sma_fast"]).mean()
    df["SMA_S"] = df["Close"].rolling(p["sma_slow"]).mean()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / p["rsi_period"], adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / p["rsi_period"], adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)
    df["SIGNAL"] = (df["Close"] > df["SMA_S"]) & (df["SMA_F"] > df["SMA_S"]) & df["RSI"].between(p["rsi_min"], p["rsi_max"])
    return df


def levels(row, p):
    """Niveles para la sesión siguiente a la vela `row`."""
    atr = row["ATR"]
    entry = row["High"] + p["entry_buffer_atr"] * atr
    dist = p["stop_atr_mult"] * atr
    return entry, dist


def simulate(bar, entry_level, dist, p, spread_pct):
    """Resultado en R de una sesión. None si la orden no se activa."""
    if bar["High"] < entry_level:
        return None, "Sin activar"
    entry = max(bar["Open"], entry_level)
    stop = entry - dist
    target = entry + p["target_r"] * dist
    cost_r = spread_pct * entry / dist
    if bar["Low"] <= stop:
        return -1.0 - cost_r, "Stop"
    if bar["High"] >= target:
        return p["target_r"] - cost_r, "Objetivo"
    return (bar["Close"] - entry) / dist - cost_r, "Cierre"


def backtest(df, p, spread_pct):
    rs = []
    window = df.iloc[-(p["backtest_days"] + 1):]
    for i in range(len(window) - 1):
        prev, bar = window.iloc[i], window.iloc[i + 1]
        if not prev["SIGNAL"] or np.isnan(prev["ATR"]):
            continue
        entry, dist = levels(prev, p)
        r, _ = simulate(bar, entry, dist, p, spread_pct)
        if r is not None:
            rs.append(r)
    if not rs:
        return 0, np.nan, np.nan
    rs = np.array(rs)
    return len(rs), float((rs > 0).mean()), float(rs.mean())


def pct(a, b):
    return (a / b - 1) if b else np.nan


def main():
    cfg = load_config()
    p = cfg["strategy"]
    now_ny = datetime.now(NY)
    today = pd.Timestamp(now_ny.date())
    stamp = now_ny.strftime("%Y-%m-%d %H:%M") + " NY"

    instruments = cfg["instruments"]
    hist = fetch_history([i["yahoo"] for i in instruments if i["yahoo"]])

    wl_rows, cands = [], []
    for ins in instruments:
        df = hist.get(ins["yahoo"]) if ins["yahoo"] else None
        base = {"Símbolo": ins["symbol"], "Nombre": ins["name"], "Tipo": ins["type"],
                "Operable en el plan": "Sí" if ins["tradable"] else "No",
                "Spread eToro %": ins["spread_pct"]}
        if df is None or len(df) < p["sma_slow"] + 5:
            wl_rows.append({**base, "Estado": "Sin datos"})
            continue
        df = add_indicators(df[df.index < today], p)
        last = df.iloc[-1]
        c = df["Close"]
        row = {**base, "Estado": "OK", "Fecha último cierre": df.index[-1].strftime("%Y-%m-%d"),
               "Último cierre": round(last["Close"], 4),
               "Var 1d %": round(pct(c.iloc[-1], c.iloc[-2]), 4),
               "Var 5d %": round(pct(c.iloc[-1], c.iloc[-6]), 4),
               "Var 20d %": round(pct(c.iloc[-1], c.iloc[-21]), 4),
               "ATR 14": round(last["ATR"], 4), "ATR %": round(last["ATR"] / last["Close"], 4),
               "SMA 20": round(last["SMA_F"], 4), "SMA 50": round(last["SMA_S"], 4),
               "Tendencia": "Alcista" if last["Close"] > last["SMA_S"] and last["SMA_F"] > last["SMA_S"]
               else ("Bajista" if last["Close"] < last["SMA_S"] and last["SMA_F"] < last["SMA_S"] else "Lateral"),
               "RSI 14": round(last["RSI"], 1)}
        if ins["tradable"]:
            n, win, exp_r = backtest(df, p, ins["spread_pct"])
            row.update({"Señal hoy": "Sí" if last["SIGNAL"] else "No", "Casos históricos (n)": n,
                        "Tasa de acierto hist.": round(win, 4) if n else "",
                        "Expectativa hist. (R)": round(exp_r, 3) if n else ""})
            if last["SIGNAL"] and n >= p["min_samples"] and exp_r > 0:
                entry, dist = levels(last, p)
                cands.append({"ins": ins, "entry": entry, "dist": dist, "n": n, "win": win, "exp": exp_r,
                              "close": last["Close"], "atr": last["ATR"]})
        wl_rows.append(row)

    os.makedirs(DATA, exist_ok=True)
    wl_cols = ["Símbolo", "Nombre", "Tipo", "Operable en el plan", "Estado", "Fecha último cierre", "Último cierre",
               "Var 1d %", "Var 5d %", "Var 20d %", "ATR 14", "ATR %", "SMA 20", "SMA 50", "Tendencia", "RSI 14",
               "Spread eToro %", "Señal hoy", "Casos históricos (n)", "Tasa de acierto hist.", "Expectativa hist. (R)"]
    wl = pd.DataFrame(wl_rows).reindex(columns=wl_cols)
    wl.insert(0, "Actualizado", stamp)
    wl.to_csv(os.path.join(DATA, "watchlist.csv"), index=False)

    cands.sort(key=lambda x: x["exp"], reverse=True)
    plan_rows = []
    for rank, cnd in enumerate(cands[: p["max_trades"]], start=1):
        e, d = cnd["entry"], cnd["dist"]
        plan_rows.append({"Fecha": today.strftime("%Y-%m-%d"), "Ranking": rank, "Símbolo": cnd["ins"]["symbol"],
                          "Nombre": cnd["ins"]["name"], "Último cierre": round(cnd["close"], 4),
                          "Entrada (orden stop)": round(e, 4), "Stop": round(e - d, 4),
                          "Objetivo": round(e + p["target_r"] * d, 4), "Riesgo por acción": round(d, 4),
                          "Tasa de acierto hist.": round(cnd["win"], 4), "Casos históricos (n)": cnd["n"],
                          "Expectativa hist. (R)": round(cnd["exp"], 3),
                          "Spread eToro %": cnd["ins"]["spread_pct"]})
    plan_cols = ["Fecha", "Ranking", "Símbolo", "Nombre", "Último cierre", "Entrada (orden stop)", "Stop", "Objetivo",
                 "Riesgo por acción", "Tasa de acierto hist.", "Casos históricos (n)", "Expectativa hist. (R)", "Spread eToro %"]
    plan = pd.DataFrame(plan_rows, columns=plan_cols)
    plan.insert(0, "Actualizado", stamp)
    plan.to_csv(os.path.join(DATA, "plan.csv"), index=False)

    # Registro acumulado
    hpath = os.path.join(DATA, "history.csv")
    hist_cols = plan_cols + ["Estado", "Precio de entrada", "Precio de salida", "Resultado (R)"]
    h = pd.read_csv(hpath, dtype=str, keep_default_na=False) if os.path.exists(hpath) else pd.DataFrame(columns=hist_cols)
    h = h.reindex(columns=hist_cols).fillna("").astype(object)
    by_symbol = {i["symbol"]: i for i in instruments}
    for idx, r in h.iterrows():
        if r["Estado"] != "Pendiente":
            continue
        ins = by_symbol.get(r["Símbolo"])
        df = hist.get(ins["yahoo"]) if ins else None
        day = pd.Timestamp(r["Fecha"])
        if df is None or day >= today or day not in df.index:
            continue
        bar = df.loc[day]
        e, d = float(r["Entrada (orden stop)"]), float(r["Riesgo por acción"])
        res, estado = simulate(bar, e, d, p, ins["spread_pct"])
        h.at[idx, "Estado"] = estado
        if res is not None:
            fill = max(bar["Open"], e)
            exit_px = {"Stop": fill - d, "Objetivo": fill + p["target_r"] * d, "Cierre": bar["Close"]}[estado]
            h.at[idx, "Precio de entrada"] = str(round(fill, 4))
            h.at[idx, "Precio de salida"] = str(round(exit_px, 4))
            h.at[idx, "Resultado (R)"] = str(round(res, 3))
        else:
            h.at[idx, "Resultado (R)"] = "0"
    if plan_rows and not (h["Fecha"] == today.strftime("%Y-%m-%d")).any():
        new = pd.DataFrame(plan_rows, columns=plan_cols).astype(str).astype(object)
        new["Estado"] = "Pendiente"
        h = pd.concat([h, new.reindex(columns=hist_cols)], ignore_index=True)
    h.to_csv(hpath, index=False)
    print(f"{stamp}: {len(wl)} instrumentos, {len(plan_rows)} partidas, {len(h)} filas en el registro")


if __name__ == "__main__":
    main()
