"""
Protocolo experimental: evaluación con origen móvil (rolling origin).

Para cada origen k = 1..K, el conjunto de prueba son las h semanas que siguen
al origen; todos los modelos ven solo datos anteriores al origen. Los modelos
recurrentes se reentrenan en cada origen; Chronos se usa zero-shot.

Uso desde consola:
    python -m src.experimento                      # datos sintéticos
    python -m src.experimento --csv ventas.csv --nivel sku,sucursal   # datos reales
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from .clasicos import METODOS_CLASICOS
from .datos import generar_dataset_sintetico, cargar_csv_ventas, tabla_clasificacion
from .metricas import mase, rmsse, wape_agregado, sesgo_agregado


def evaluar(df: pd.DataFrame, h: int = 12, n_origenes: int = 3,
            celdas: tuple[str, ...] = ("lstm", "gru"), usar_chronos: bool = True,
            modelo_chronos: str = "amazon/chronos-bolt-small",
            semilla: int = 0, verbose: bool = True, kw_recurrente: dict | None = None):
    df = df.sort_values(["unique_id", "ds"])
    ids = df["unique_id"].unique()
    grupos = {u: g for u, g in df.groupby("unique_id", sort=False)}
    # las series pueden tener largo distinto (lanzamientos), pero todas terminan en la misma semana
    Ys = [grupos[u]["y"].to_numpy(dtype=float) for u in ids]
    SEMs = [grupos[u]["ds"].dt.isocalendar().week.to_numpy().astype(float) for u in ids]
    fechas = np.sort(df["ds"].unique())
    T = len(fechas)
    if min(len(y) for y in Ys) <= n_origenes * h:
        raise ValueError("Hay series más cortas que el periodo de prueba; sube min_semanas al cargar")
    clases = tabla_clasificacion(df).set_index("unique_id")["clase"]

    filas, tiempos, preds_guardadas = [], {}, {}
    for k in range(n_origenes, 0, -1):
        origen = T - k * h                                  # índice en el calendario común
        tr = [y[:len(y) - k * h] for y in Ys]
        te = np.array([y[len(y) - k * h:len(y) - k * h + h] for y in Ys])
        sem_tr = [s[:len(s) - k * h] for s in SEMs]
        preds = {}

        for nombre, f in METODOS_CLASICOS.items():
            t0 = time.time()
            preds[nombre] = np.array([f(y, h) for y in tr])
            tiempos[nombre] = tiempos.get(nombre, 0) + time.time() - t0

        for celda in celdas:
            from .recurrente import PronosticadorRecurrente
            nombre = celda.upper()
            t0 = time.time()
            m = PronosticadorRecurrente(h=h, celda=celda, semilla=semilla, **(kw_recurrente or {})).fit(tr, sem_tr)
            preds[nombre] = m.predict(tr, sem_tr)
            tiempos[nombre] = tiempos.get(nombre, 0) + time.time() - t0
            if verbose:
                print(f"  origen {origen}: {nombre} entrenado en {len(m.historial)} épocas")

        if usar_chronos:
            try:
                from .fundacional import pronosticar_chronos
                t0 = time.time()
                out = pronosticar_chronos(tr, h, modelo_chronos)
                preds["Chronos-mediana"] = out["mediana"]
                preds["Chronos-media"] = out["media"]
                tiempos["Chronos"] = tiempos.get("Chronos", 0) + time.time() - t0
            except Exception as e:  # sin internet / sin paquete
                warnings.warn(f"Chronos omitido: {type(e).__name__}: {e}")
                usar_chronos = False

        preds_guardadas[pd.Timestamp(fechas[origen])] = (te, preds)
        for nombre, P in preds.items():
            for i, uid in enumerate(ids):
                filas.append({
                    "origen": pd.Timestamp(fechas[origen]).date(), "unique_id": uid, "clase": clases[uid],
                    "metodo": nombre,
                    "MASE": mase(tr[i], te[i], P[i]),
                    "RMSSE": rmsse(tr[i], te[i], P[i]),
                    "suma_y": te[i].sum(), "suma_abs_err": np.abs(te[i] - P[i]).sum(),
                    "suma_err": (P[i] - te[i]).sum(),
                })
        if verbose:
            print(f"origen {pd.Timestamp(fechas[origen]).date()} listo")

    res = pd.DataFrame(filas)
    return res, tiempos, preds_guardadas


def resumen(res: pd.DataFrame, por: list[str] | None = None) -> pd.DataFrame:
    por = (por or []) + ["metodo"]
    g = res.groupby(por)
    out = pd.DataFrame({
        "MASE": g["MASE"].mean(),
        "RMSSE": g["RMSSE"].mean(),
        "WAPE": g["suma_abs_err"].sum() / g["suma_y"].sum(),
        "Sesgo": g["suma_err"].sum() / g["suma_y"].sum(),
    })
    return out.round(3)


def rangos_promedio(res: pd.DataFrame, metrica: str = "RMSSE") -> pd.Series:
    """Rango medio por método (1 = mejor), base para una prueba de Friedman/Nemenyi."""
    r = (res.pivot_table(index=["origen", "unique_id"], columns="metodo", values=metrica)
            .rank(axis=1))
    return r.mean().sort_values().round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--h", type=int, default=12)
    ap.add_argument("--origenes", type=int, default=3)
    ap.add_argument("--nivel", default="sku", help='p. ej. "sku" o "sku,sucursal"')
    ap.add_argument("--sin-chronos", action="store_true")
    a = ap.parse_args()
    df = cargar_csv_ventas(a.csv, nivel=tuple(a.nivel.split(",")))[0] if a.csv else generar_dataset_sintetico()
    res, tiempos, _ = evaluar(df, h=a.h, n_origenes=a.origenes, usar_chronos=not a.sin_chronos)
    print(resumen(res).sort_values("RMSSE"))
    print(resumen(res, ["clase"]))
    print("Rangos RMSSE:\n", rangos_promedio(res))
    res.to_csv("resultados_por_serie.csv", index=False)


if __name__ == "__main__":
    main()
