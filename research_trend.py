"""Filtro de tendencia sobre el índice: invertido en el ETF cuando está sobre su media de largo plazo, en liquidez si no.

Datos: SPY desde 1993 y QQQ desde 1999, precios ajustados por dividendos. Liquidez: letra del Tesoro a 13 semanas (^IRX).
Ejecución: la señal se calcula con el cierre y la orden se ejecuta en la apertura del día siguiente.
Costo: 0,10% por cada compra o venta (spread y deslizamiento).

T1  Diaria: invertido si el cierre está sobre la SMA 200.
T2  Diaria con banda del 2%: sale si cierra bajo SMA 200 x 0,98; vuelve si cierra sobre SMA 200 x 1,02.
T3  Mensual (Faber 2007): el último día hábil del mes, invertido si el cierre está sobre la media de 10 cierres mensuales.
BH  Comprar y mantener.
La regla T3 se publicó en 2007, así que 2007-2026 es un periodo fuera de muestra para ella.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "research")
COST = 0.0010
CRISES = {"Burbuja puntocom 2000-2002": ("2000-03-24", "2002-10-09"),
          "Crisis financiera 2007-2009": ("2007-10-09", "2009-03-09"),
          "Covid 2020": ("2020-02-19", "2020-03-23"),
          "Bajista 2022": ("2022-01-03", "2022-10-12")}


def signals(d):
    c = d["Close"]
    sma = c.rolling(200).mean()
    s1 = (c > sma).astype(float).where(sma.notna())
    s2 = pd.Series(np.nan, index=d.index)
    state = np.nan
    for i, (ci, si) in enumerate(zip(c.values, sma.values)):
        if np.isnan(si):
            continue
        if np.isnan(state):
            state = 1.0 if ci > si else 0.0
        elif state == 1.0 and ci < si * 0.98:
            state = 0.0
        elif state == 0.0 and ci > si * 1.02:
            state = 1.0
        s2.iloc[i] = state
    month_end = c.groupby(c.index.to_period("M")).tail(1)
    m_sma = month_end.rolling(10).mean()
    m_sig = (month_end > m_sma).astype(float).where(m_sma.notna())
    s3 = m_sig.reindex(d.index).ffill()
    return {"T1": s1, "T2": s2, "T3": s3, "BH": pd.Series(1.0, index=d.index).where(sma.notna())}


def backtest(d, sig, cash_daily):
    """Rentabilidad diaria. La señal del cierre t decide la posición desde la apertura de t+1."""
    o, c = d["Open"], d["Close"]
    pos = sig.shift(1)  # posición vigente desde la apertura de hoy
    prev_pos = pos.shift(1)
    prev_c = c.shift(1)
    rets = []
    trades = 0
    for day in d.index:
        p, pp = pos.get(day), prev_pos.get(day)
        if pd.isna(p):
            rets.append(np.nan)
            continue
        pc = prev_c[day]
        cr = cash_daily.get(day, 0.0)
        if pd.isna(pp) or pp == p:
            r = (c[day] / pc - 1) if p == 1 else cr
        elif pp == 1 and p == 0:  # vende en la apertura
            r = (o[day] / pc) * (1 - COST) - 1 + cr
            trades += 1
        else:  # compra en la apertura
            r = (1 + cr) * (1 - COST) * (c[day] / o[day]) - 1
            trades += 1
        rets.append(r)
    return pd.Series(rets, index=d.index).dropna(), trades


def perf(r):
    eq = (1 + r).cumprod()
    years = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / years) - 1
    dd = (eq / eq.cummax() - 1).min()
    vol = r.std() * np.sqrt(252)
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    return {"rentabilidad_anual": round(cagr, 4), "caida_maxima": round(dd, 4), "volatilidad": round(vol, 4),
            "sharpe": round(r.mean() / r.std() * np.sqrt(252), 2), "ret_anual_sobre_caida": round(cagr / -dd, 2),
            "peor_año": round(yearly.min(), 4), "multiplica_capital_x": round(eq.iloc[-1], 2)}


def main():
    import yfinance as yf
    os.makedirs(OUT, exist_ok=True)
    irx = yf.download("^IRX", start="1990-01-01", auto_adjust=False, progress=False)["Close"].squeeze()
    irx.index = pd.to_datetime(irx.index).tz_localize(None)
    rows, crisis_rows, yearly_rows, inv_rows = [], [], [], []
    for tk, start in (("SPY", "1993-01-01"), ("QQQ", "1999-03-01")):
        d = yf.download(tk, start=start, auto_adjust=True, progress=False)
        d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
        d.index = pd.to_datetime(d.index).tz_localize(None)
        d = d[["Open", "High", "Low", "Close"]].dropna()
        cash = (irx.reindex(d.index).ffill() / 100 / 252).shift(1).fillna(0)
        sigs = signals(d)
        rets = {}
        for name, s in sigs.items():
            r, n = backtest(d, s, cash)
            rets[name] = r
            inv_rows.append({"indice": tk, "regla": name, "tiempo_invertido": round(float(s.dropna().mean()), 3),
                             "cambios_de_posicion": n,
                             "cambios_por_año": round(n / (len(r) / 252), 1)})
        common = pd.concat(rets, axis=1).dropna()
        for name in rets:
            r = common[name]
            for label, sl in (("total", r), ("hasta 2006", r[r.index < "2007-01-01"]),
                              ("2007-2026 (fuera de muestra T3)", r[r.index >= "2007-01-01"])):
                rows.append({"indice": tk, "regla": name, "periodo": label,
                             "desde": sl.index[0].date(), "hasta": sl.index[-1].date(), **perf(sl)})
            for cname, (a, b) in CRISES.items():
                sl = r[(r.index >= a) & (r.index <= b)]
                if len(sl) > 5:
                    crisis_rows.append({"indice": tk, "regla": name, "crisis": cname,
                                        "resultado": round(float((1 + sl).prod() - 1), 4)})
            y = (1 + r).groupby(r.index.year).prod() - 1
            for yr, v in y.items():
                yearly_rows.append({"indice": tk, "regla": name, "año": yr, "rentabilidad": round(v, 4)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "tendencia_resumen.csv"), index=False)
    pd.DataFrame(crisis_rows).to_csv(os.path.join(OUT, "tendencia_crisis.csv"), index=False)
    pd.DataFrame(yearly_rows).to_csv(os.path.join(OUT, "tendencia_por_año.csv"), index=False)
    pd.DataFrame(inv_rows).to_csv(os.path.join(OUT, "tendencia_actividad.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
