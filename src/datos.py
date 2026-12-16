"""
Generación y carga de datos de demanda intermitente.

- `generar_dataset_sintetico`: panel reproducible de SKUs semanales con demanda
  intermitente al estilo de una distribuidora de consumo masivo en Perú
  (estacionalidad de Fiestas Patrias y Navidad, promociones esporádicas).
- `cargar_csv_ventas`: lee datos reales con columnas sku, fecha, cantidad
  (y opcionalmente sucursal) y los agrega a frecuencia semanal.
- `clasificar_syntetos_boylan`: clasificación ADI / CV² (Syntetos, Boylan y
  Croston, 2005) en suave, errática, intermitente e irregular (lumpy).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ADI_CORTE = 1.32
CV2_CORTE = 0.49


def _estacionalidad_peru(fechas: pd.DatetimeIndex) -> np.ndarray:
    """Multiplicador estacional semanal: picos en julio (Fiestas Patrias) y diciembre (Navidad)."""
    semana = fechas.isocalendar().week.to_numpy().astype(float)
    pico_julio = 0.35 * np.exp(-0.5 * ((semana - 29) / 1.5) ** 2)
    pico_diciembre = 0.60 * np.exp(-0.5 * ((semana - 51) / 1.5) ** 2)
    ciclo_anual = 0.10 * np.sin(2 * np.pi * semana / 52.0)
    return 1.0 + pico_julio + pico_diciembre + ciclo_anual


def generar_dataset_sintetico(
    n_sku: int = 300,
    n_semanas: int = 156,
    inicio: str = "2022-01-03",
    semilla: int = 42,
) -> pd.DataFrame:
    """
    Proceso generador tipo Croston: en cada semana ocurre demanda con
    probabilidad p (intervalo medio entre demandas ADI = 1/p) y, si ocurre,
    el tamaño sigue una binomial negativa con media mu y dispersión variable
    (controla CV²). Se mezclan los cuatro cuadrantes de Syntetos-Boylan.

    Devuelve formato largo: unique_id, ds, y.
    """
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range(inicio, periods=n_semanas, freq="W-MON")
    estac = _estacionalidad_peru(fechas)

    # cuadrantes: (rango de p de ocurrencia, rango de forma k de la binomial negativa)
    # k grande -> tamaños poco variables (CV² bajo); k pequeño -> CV² alto
    perfiles = {
        "suave":        ((0.80, 0.98), (8.0, 30.0)),
        "erratica":     ((0.80, 0.98), (0.6, 1.5)),
        "intermitente": ((0.10, 0.60), (8.0, 30.0)),
        "irregular":    ((0.10, 0.60), (0.6, 1.5)),
    }
    pesos = {"suave": 0.15, "erratica": 0.15, "intermitente": 0.40, "irregular": 0.30}
    nombres = list(perfiles)
    asignado = rng.choice(nombres, size=n_sku, p=[pesos[n] for n in nombres])

    filas = []
    for i in range(n_sku):
        (p_lo, p_hi), (k_lo, k_hi) = perfiles[asignado[i]]
        p = rng.uniform(p_lo, p_hi)
        k = rng.uniform(k_lo, k_hi)
        mu = rng.lognormal(mean=2.0, sigma=0.8)          # tamaño medio (cajas)
        tendencia = 1.0 + rng.normal(0, 0.002) * np.arange(n_semanas)
        sensib_estac = rng.uniform(0.0, 1.0)              # no todos los SKU son estacionales
        mult = (1 + sensib_estac * (estac - 1)) * np.clip(tendencia, 0.3, None)

        # promociones esporádicas: suben probabilidad y tamaño
        promo = rng.random(n_semanas) < 0.04
        p_t = np.clip(p * mult * np.where(promo, 1.8, 1.0), 0, 0.99)
        mu_t = mu * mult * np.where(promo, 1.7, 1.0)

        ocurre = rng.random(n_semanas) < p_t
        # binomial negativa parametrizada por media mu y forma k
        tam = rng.negative_binomial(k, k / (k + mu_t)) + 1
        y = np.where(ocurre, tam, 0).astype(float)
        filas.append(pd.DataFrame({
            "unique_id": f"SKU_{i:04d}",
            "ds": fechas,
            "y": y,
            "perfil_generador": asignado[i],
        }))
    return pd.concat(filas, ignore_index=True)


def cargar_csv_ventas(
    ruta: str,
    nivel: tuple[str, ...] = ("sku",),
    frecuencia: str = "W-MON",
    min_semanas: int = 64,
    min_ventas: int = 3,
    columnas: list[str] | None = None,
    sep: str | None = None,
    excluir_skus: tuple[str, ...] = ("FLETE",),
    activa_semanas: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Lee el CSV de ventas de la distribuidora y lo convierte en un panel semanal.

    Formato esperado (una fila por venta o por día; separador coma, decimal punto):
        obligatorias: sku, fecha (AAAA-MM-DD), cantidad
        opcionales:   sucursal, canal, categoria, precio_unitario, promocion (1/0)

    El CSV no necesita filas con cantidad 0: las semanas sin venta se crean
    aquí con y = 0 (eso es lo que hace intermitente a la serie).

    nivel: columnas que definen una serie. ("sku",) suma todas las sucursales;
           ("sku", "sucursal") pronostica cada SKU en cada sucursal.

    Cada serie empieza en su primera venta (evita ceros falsos antes del
    lanzamiento del producto) y termina en la última semana del dataset.
    Se descartan series con menos de `min_semanas` de historia o menos de
    `min_ventas` semanas con venta (no se pueden evaluar con 3 orígenes de 12).

    columnas: nombres en orden si el CSV NO trae encabezado, p. ej.
              ["sku", "fecha", "sucursal", "cantidad", "canal", "precio_unitario"].
    sep:      separador; si es None se detecta (coma o punto y coma).
    excluir_skus: códigos que no son productos (p. ej. FLETE).
    activa_semanas: si se indica, descarta series sin ventas en las últimas
              N semanas del dataset (SKUs descontinuados).
    La última semana se descarta si está incompleta (no llega al domingo).

    Devuelve (panel, atributos):
        panel:     unique_id, ds, y, [precio_unitario], [promocion]
        atributos: unique_id + columnas de `nivel` + [categoria], [canal]
    """
    if sep is None:
        with open(ruta, encoding="utf-8-sig") as fh:
            primera = fh.readline()
        sep = ";" if primera.count(";") > primera.count(",") else ","
    tipos = {"sku": str, "sucursal": str, "canal": str, "categoria": str}
    with open(ruta, encoding="utf-8-sig") as fh:
        tiene_encabezado = "sku" in fh.readline().lower()
    if columnas and not tiene_encabezado:
        df = pd.read_csv(ruta, sep=sep, header=None, names=columnas, dtype=tipos, encoding="utf-8-sig")
    else:
        df = pd.read_csv(ruta, sep=sep, dtype=tipos, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    n_filas = len(df)
    df["sku"] = df["sku"].str.strip()
    df = df[~df["sku"].str.upper().isin([x.upper() for x in excluir_skus])]
    faltan = {"sku", "fecha", "cantidad"} - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas obligatorias: {sorted(faltan)}")
    for c in nivel:
        if c not in df.columns:
            raise ValueError(f"La columna de nivel '{c}' no está en el CSV")

    df["fecha"] = pd.to_datetime(df["fecha"], format="ISO8601").dt.normalize()
    # la última semana se descarta si está incompleta
    ult_lunes = df["fecha"].max() - pd.Timedelta(days=df["fecha"].max().weekday())
    if df["fecha"].max().weekday() < 6 and (df["fecha"] < ult_lunes).any():
        df = df[df["fecha"] < ult_lunes]
    n_dev = int((pd.to_numeric(df["cantidad"], errors="coerce") < 0).sum())
    df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce").fillna(0).clip(lower=0)  # devoluciones fuera
    df["unique_id"] = df[list(nivel)].astype(str).agg("|".join, axis=1)
    # semana que empieza el lunes
    df["ds"] = df["fecha"] - pd.to_timedelta(df["fecha"].dt.weekday, unit="D")

    agg = {"y": ("cantidad", "sum")}
    if "precio_unitario" in df:
        df["_ventas_monto"] = df["precio_unitario"] * df["cantidad"]
        agg["_monto"] = ("_ventas_monto", "sum")
        agg["_precio_medio"] = ("precio_unitario", "mean")
    if "promocion" in df:
        agg["promocion"] = ("promocion", "max")
    sem = df.groupby(["unique_id", "ds"]).agg(**agg).reset_index()
    if "precio_unitario" in df:
        # precio medio ponderado por cantidad; si la cantidad es 0, precio simple
        sem["precio_unitario"] = np.where(sem["y"] > 0, sem["_monto"] / sem["y"].where(sem["y"] > 0),
                                          sem["_precio_medio"])
        sem = sem.drop(columns=["_monto", "_precio_medio"])

    fin = sem["ds"].max()
    partes = []
    for uid, g in sem.groupby("unique_id"):
        cal = pd.date_range(g["ds"].min(), fin, freq=frecuencia)
        g = g.set_index("ds").reindex(cal)
        g.index.name = "ds"
        g["unique_id"] = uid
        g["y"] = g["y"].fillna(0)
        if "promocion" in g:
            g["promocion"] = g["promocion"].fillna(0).astype(int)
        if "precio_unitario" in g:  # en semanas sin venta se arrastra el último precio
            g["precio_unitario"] = g["precio_unitario"].ffill()
        activa = activa_semanas is None or g["y"].iloc[-activa_semanas:].sum() > 0
        if len(g) >= min_semanas and (g["y"] > 0).sum() >= min_ventas and activa:
            partes.append(g.reset_index())
    if not partes:
        raise ValueError("Ninguna serie cumple el mínimo de historia")
    panel = pd.concat(partes, ignore_index=True)

    attr_cols = list(nivel) + [c for c in ("categoria", "canal") if c in df and c not in nivel]
    atributos = (df[df["unique_id"].isin(panel["unique_id"].unique())]
                 .groupby("unique_id")[attr_cols]
                 .agg(lambda s: s.mode().iat[0] if s.notna().any() else np.nan)
                 .reset_index())
    print(f"{n_filas:,} filas leídas; {n_filas - len(df):,} excluidas (no productos o semana incompleta); "
          f"{n_dev:,} devoluciones llevadas a 0")
    print(f"{panel['unique_id'].nunique()} series retenidas de {df['unique_id'].nunique()}; "
          f"{panel['ds'].min().date()} a {fin.date()}; ceros: {(panel['y'] == 0).mean():.1%}")
    return panel, atributos


def clasificar_syntetos_boylan(y: np.ndarray) -> tuple[float, float, str]:
    """Devuelve (ADI, CV², clase) de una serie."""
    y = np.asarray(y, dtype=float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.inf, np.nan, "sin_demanda"
    adi = len(y) / len(nz)
    tam = y[nz]
    cv2 = (tam.std() / tam.mean()) ** 2 if len(tam) > 1 else 0.0
    if adi < ADI_CORTE:
        clase = "suave" if cv2 < CV2_CORTE else "erratica"
    else:
        clase = "intermitente" if cv2 < CV2_CORTE else "irregular"
    return adi, cv2, clase


def tabla_clasificacion(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for uid, g in df.groupby("unique_id", sort=False):
        adi, cv2, clase = clasificar_syntetos_boylan(g["y"].to_numpy())
        filas.append({"unique_id": uid, "ADI": adi, "CV2": cv2, "clase": clase,
                      "pct_ceros": float((g["y"] == 0).mean())})
    return pd.DataFrame(filas)
