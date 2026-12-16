"""
Modelo fundacional de series de tiempo en modo zero-shot (sin reentrenar).

Por defecto usa Chronos-Bolt (Ansari et al., 2024; Amazon), preentrenado en
un corpus grande de series públicas y sintéticas. Se le entrega el historial
de cada SKU como contexto y devuelve cuantiles del horizonte.

Puntos de pronóstico reportados:
- mediana (q=0.5): óptima para MAE/MASE; en SKUs muy intermitentes tiende a 0.
- media aproximada (promedio de cuantiles 0.1..0.9): más cercana a la media
  condicional, preferible para RMSSE y para planificar inventario.

Requiere `pip install chronos-forecasting` y acceso a huggingface.co para
descargar los pesos la primera vez. Otros ids posibles:
"amazon/chronos-bolt-tiny", "amazon/chronos-bolt-base", "amazon/chronos-2".
"""
from __future__ import annotations

import numpy as np

CUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def pronosticar_chronos(series: list[np.ndarray], h: int,
                        modelo_id: str = "amazon/chronos-bolt-small",
                        lote: int = 64, dispositivo: str | None = None) -> dict[str, np.ndarray]:
    import torch
    from chronos import BaseChronosPipeline

    if dispositivo is None:
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = BaseChronosPipeline.from_pretrained(modelo_id, device_map=dispositivo,
                                               torch_dtype=torch.float32)
    q_todos = []
    for i in range(0, len(series), lote):
        ctx = [torch.tensor(np.asarray(s, dtype=np.float32)) for s in series[i:i + lote]]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=h, quantile_levels=CUANTILES)
        q_todos.append(np.asarray(q.cpu().numpy() if hasattr(q, "cpu") else q))
    q = np.concatenate(q_todos, axis=0)            # (n_series, h, n_cuantiles)
    q = np.clip(q, 0, None)                        # la demanda no es negativa
    return {
        "mediana": q[:, :, CUANTILES.index(0.5)],
        "media": q.mean(axis=-1),
        "cuantiles": q,
    }
