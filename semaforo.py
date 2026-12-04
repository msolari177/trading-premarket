"""Semáforo mensual del índice y simulación en papel.

Regla (Faber 2007): el último día hábil de cada mes, si el cierre del índice está sobre la media de sus 10 últimos
cierres mensuales, el mes siguiente se está invertido; si no, en liquidez (letra del Tesoro a 13 semanas, ^IRX).
Costo: 0,10% cada vez que cambia la posición. Precios ajustados por dividendos. Se opera al cierre de fin de mes.

Escribe en data/:
  semaforo.csv           estado actual por índice
  simulacion.csv         cartera en papel desde diciembre de 2026, mes a mes (incluye el mes en curso)
  historico_mensual.csv  la misma regla mes a mes desde enero de 2007, frente a comprar y mantener
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
INDICES = {"SPY": ("S&P 500", "1993-01-01"), "QQQ": ("Nasdaq 100", "1999-03-01")}
COST = 0.0010
SIM_START = pd.Period("2026-12", "M")
HIST_START = pd.Period("2007-01", "M")


def load(ticker, start):
    import yfinance as yf
    d = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return d["Close"].dropna()


def monthly_table(close, irx, today):
    """Una fila por mes con señal al cierre y resultado del mes siguiente."""
    m = close.groupby(close.index.to_period("M")).agg(["last"])
    m.columns = ["Cierre"]
    m["Fecha cierre"] = close.groupby(close.index.to_period("M")).apply(lambda s: s.index[-1].date())
    m["Media 10 meses"] = m["Cierre"].rolling(10).mean()
    m["Señal al cierre"] = np.where(m["Cierre"] > m["Media 10 meses"], "Invertido", "Liquidez")
    m.loc[m["Media 10 meses"].isna(), "Señal al cierre"] = None
    rate = irx.groupby(irx.index.to_period("M")).last().reindex(m.index).ffill()
    m["Posición en el mes"] = m["Señal al cierre"].shift(1)
    m["Rent. índice"] = m["Cierre"].pct_change()
    cash = (rate.shift(1) / 100 / 12).fillna(0)
    inv = m["Posición en el mes"] == "Invertido"
    switch = m["Posición en el mes"] != m["Posición en el mes"].shift(1)
    switch.iloc[:1] = False
    m["Rent. filtro"] = np.where(inv, m["Rent. índice"], cash) - np.where(switch & m["Posición en el mes"].notna(), COST, 0)
    m.loc[m["Posición en el mes"].isna(), "Rent. filtro"] = np.nan
    current = pd.Period(today, "M")
    m["Estado"] = np.where(m.index == current, "En curso", "Cerrado")
    return m


def factors(df):
    out = df.copy()
    out["Valor filtro"] = (1 + out["Rent. filtro"]).cumprod()
    out["Valor comprar y mantener"] = (1 + out["Rent. índice"]).cumprod()
    out["Caída filtro"] = out["Valor filtro"] / out["Valor filtro"].cummax().clip(lower=1) - 1
    out["Caída comprar y mantener"] = out["Valor comprar y mantener"] / out["Valor comprar y mantener"].cummax().clip(lower=1) - 1
    return out


def main():
    import yfinance as yf
    now = datetime.now(ZoneInfo("America/New_York"))
    stamp = now.strftime("%Y-%m-%d %H:%M") + " NY"
    irx = yf.download("^IRX", start="1990-01-01", auto_adjust=False, progress=False)["Close"].squeeze()
    irx.index = pd.to_datetime(irx.index).tz_localize(None)

    sem_rows, sim_parts, hist_parts = [], [], []
    for tk, (name, start) in INDICES.items():
        close = load(tk, start)
        m = monthly_table(close, irx, now.date())
        last_closed = m[m["Estado"] == "Cerrado"].iloc[-1]
        cur = m.iloc[-1]
        sma200 = close.rolling(200).mean().iloc[-1]
        month_end = (pd.Timestamp(now.date()) + pd.offsets.BMonthEnd(0)).date()
        sem_rows.append({
            "Actualizado": stamp, "ETF": tk, "Índice": name,
            "Señal vigente": cur["Posición en el mes"],
            "Decidida al cierre de": str(last_closed["Fecha cierre"]),
            "Último cierre": round(float(close.iloc[-1]), 2), "Fecha último cierre": str(close.index[-1].date()),
            "Media 10 meses (con el mes en curso)": round(float(cur["Media 10 meses"]), 2),
            "Distancia a la media %": round(float(close.iloc[-1] / cur["Media 10 meses"] - 1), 4),
            "Señal si el mes cerrara hoy": cur["Señal al cierre"],
            "SMA 200 diaria": round(float(sma200), 2),
            "Distancia a la SMA 200 %": round(float(close.iloc[-1] / sma200 - 1), 4),
            "Próxima revisión": str(month_end),
            "Rent. del mes en curso": round(float(cur["Rent. índice"]), 4)})

        sim = factors(m[m.index >= SIM_START])
        sim = sim[["Estado", "Posición en el mes", "Rent. índice", "Rent. filtro", "Valor filtro",
                   "Valor comprar y mantener"]]
        sim.columns = [f"{tk} {c}" if c != "Estado" else c for c in sim.columns]
        sim_parts.append(sim)

        hist = factors(m[(m.index >= HIST_START)])
        hist = hist[["Posición en el mes", "Rent. índice", "Rent. filtro", "Valor filtro", "Valor comprar y mantener",
                     "Caída filtro", "Caída comprar y mantener"]]
        hist.columns = [f"{tk} {c}" for c in hist.columns]
        hist_parts.append(hist)

    os.makedirs(DATA, exist_ok=True)
    pd.DataFrame(sem_rows).to_csv(os.path.join(DATA, "semaforo.csv"), index=False)

    sim = pd.concat(sim_parts, axis=1)
    sim = sim.loc[:, ~sim.columns.duplicated()]
    sim.insert(0, "Mes", sim.index.to_timestamp().strftime("%Y-%m-01"))
    sim.round(5).to_csv(os.path.join(DATA, "simulacion.csv"), index=False)

    hist = pd.concat(hist_parts, axis=1)
    hist.insert(0, "Mes", hist.index.to_timestamp().strftime("%Y-%m-01"))
    hist.round(5).to_csv(os.path.join(DATA, "historico_mensual.csv"), index=False)
    print(pd.DataFrame(sem_rows).T.to_string())
    print(sim.to_string())


if __name__ == "__main__":
    main()
