# trading-premarket

Proceso diario antes de la apertura de EE. UU. Cada día hábil a las 13:00 UTC, GitHub Actions ejecuta `premarket.py`, que:

1. Descarga 2 años de precios diarios de los instrumentos de `config.json` (las watchlists de eToro).
2. Calcula ATR, medias, RSI y tendencia (`data/watchlist.csv`).
3. Para las acciones y ETF de EE. UU. con señal, mide la regla en los últimos 12 meses (tasa de acierto, expectativa en R, neta de spread) y propone hasta 5 partidas con entrada, stop y objetivo (`data/plan.csv`).
4. Guarda cada partida en `data/history.csv` y al día siguiente registra qué pasó (sin activar, stop, objetivo o cierre).

La hoja de Google Sheets lee estos CSV con `IMPORTDATA`. Los parámetros de la estrategia están en `config.json`.

Herramienta de análisis para la cuenta demo. No es asesoramiento financiero.
