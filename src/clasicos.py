"""
Líneas base clásicas para demanda intermitente (implementación propia, sin
dependencias externas, para que la formulación sea explícita en el paper).

- Croston (1972): suavizado exponencial separado de tamaños z y de intervalos p;
  pronóstico = z / p.
- SBA, Syntetos-Boylan Approximation (2005): corrige el sesgo de Croston,
  pronóstico = (1 - alpha/2) * z / p.
- TSB, Teunter-Syntetos-Babai (2011): suaviza la probabilidad de ocurrencia d
  (actualizada cada periodo) y el tamaño z; pronóstico = d * z. Permite
  capturar obsolescencia.
- Naive estacional y media móvil como referencias.

Todos producen un pronóstico plano para el horizonte h (son métodos de nivel).
"""
from __future__ import annotations

import numpy as np


def croston(y: np.ndarray, h: int, alpha: float = 0.1, variante: str = "clasico") -> np.ndarray:
    y = np.asarray(y, dtype=float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z = y[nz[0]]
    p = nz[0] + 1.0
    q = 1  # periodos desde la última demanda
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0:
            z = z + alpha * (y[t] - z)
            p = p + alpha * (q - p)
            q = 1
        else:
            q += 1
    f = z / p
    if variante == "sba":
        f *= (1 - alpha / 2)
    return np.full(h, f)


def sba(y: np.ndarray, h: int, alpha: float = 0.1) -> np.ndarray:
    return croston(y, h, alpha, variante="sba")


def tsb(y: np.ndarray, h: int, alpha_d: float = 0.1, alpha_z: float = 0.1) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    d = len(nz) / len(y)
    z = y[nz].mean()
    for t in range(len(y)):
        ocurre = 1.0 if y[t] > 0 else 0.0
        d = d + alpha_d * (ocurre - d)
        if ocurre:
            z = z + alpha_z * (y[t] - z)
    return np.full(h, d * z)


def media_movil(y: np.ndarray, h: int, ventana: int = 13) -> np.ndarray:
    return np.full(h, np.asarray(y, dtype=float)[-ventana:].mean())


def naive_estacional(y: np.ndarray, h: int, m: int = 52) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if len(y) < m:
        return np.full(h, y[-1])
    base = y[-m:]
    return np.array([base[i % m] for i in range(h)])


METODOS_CLASICOS = {
    "Croston": croston,
    "SBA": sba,
    "TSB": tsb,
    "MediaMovil13": media_movil,
    "NaiveEstacional": naive_estacional,
}
