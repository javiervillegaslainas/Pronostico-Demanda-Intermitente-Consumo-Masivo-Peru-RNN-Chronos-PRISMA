"""
Métricas de evaluación adecuadas para demanda intermitente.

MAPE no se usa porque se indefine con ceros. Se usan medidas escaladas
(Hyndman y Koehler, 2006; competencia M5, Makridakis et al., 2022):

- MASE  = MAE_test / MAE_naive1_entrenamiento
- RMSSE = sqrt( MSE_test / MSE_naive1_entrenamiento )   (métrica oficial M5)
- WAPE  = sum|y - yhat| / sum|y|   (se agrega sobre todo el panel)
- Sesgo = sum(yhat - y) / sum(y)   (positivo = sobrepronóstico)

MASE favorece pronósticos cercanos a la mediana (que en series muy
intermitentes es 0); RMSSE favorece la media. Por eso se reportan ambas.
"""
from __future__ import annotations

import numpy as np


def _escala(y_train: np.ndarray, potencia: int) -> float:
    d = np.abs(np.diff(np.asarray(y_train, dtype=float))) ** potencia
    s = d.mean() if len(d) else np.nan
    return s if s > 0 else np.nan


def mase(y_train, y_test, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_test) - np.asarray(y_pred))) / _escala(y_train, 1))


def rmsse(y_train, y_test, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_test) - np.asarray(y_pred)) ** 2) / _escala(y_train, 2)))


def wape_agregado(y_test_total: np.ndarray, y_pred_total: np.ndarray) -> float:
    return float(np.abs(y_test_total - y_pred_total).sum() / np.abs(y_test_total).sum())


def sesgo_agregado(y_test_total: np.ndarray, y_pred_total: np.ndarray) -> float:
    return float((y_pred_total - y_test_total).sum() / np.abs(y_test_total).sum())
