"""
Modelo recurrente global (LSTM o GRU) para demanda intermitente.

Diseño (pensado para describirse en Métodos):
- Modelo *global*: un solo conjunto de pesos entrenado con ventanas de todos
  los SKUs (aprendizaje entre series, clave cuando cada serie tiene pocos
  eventos de demanda).
- Entrada por paso de tiempo (ventana de L semanas): demanda escalada,
  indicador de ocurrencia (y>0), semanas desde la última demanda (escalada)
  y codificación seno/coseno de la semana del año.
- Escalado por serie: y / (media de y en entrenamiento + eps), como en DeepAR.
- Salida directa multi-horizonte: el último estado oculto pasa por una capa
  densa que entrega los h pronósticos; softplus garantiza no negatividad.
- Pérdida: desviación Tweedie (rho = 1.5), que modela masa en cero y colas
  pesadas; fue la pérdida dominante entre soluciones ganadoras de M5.
- Parada temprana sobre la última ventana de cada serie dentro del periodo de
  entrenamiento (sin tocar el horizonte de prueba).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _features(y: np.ndarray, semanas: np.ndarray, escala: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    ocurre = (y > 0).astype(float)
    desde = np.zeros_like(y)
    c = 0
    for t in range(len(y)):
        desde[t] = c
        c = 0 if y[t] > 0 else c + 1
    ang = 2 * np.pi * semanas / 52.0
    return np.stack([y / escala, ocurre, np.minimum(desde, 52) / 52.0,
                     np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


class RedRecurrente(nn.Module):
    def __init__(self, n_feat: int, h: int, oculto: int = 64, capas: int = 2,
                 celda: str = "lstm", dropout: float = 0.1):
        super().__init__()
        rnn = nn.LSTM if celda == "lstm" else nn.GRU
        self.rnn = rnn(n_feat, oculto, num_layers=capas, batch_first=True,
                       dropout=dropout if capas > 1 else 0.0)
        self.cabeza = nn.Sequential(nn.Linear(oculto, oculto), nn.ReLU(), nn.Linear(oculto, h))

    def forward(self, x):
        salida, _ = self.rnn(x)
        return nn.functional.softplus(self.cabeza(salida[:, -1, :]))


def perdida_tweedie(pred, y, rho: float = 1.5):
    pred = pred.clamp_min(1e-6)
    a = y * torch.pow(pred, 1 - rho) / (1 - rho)
    b = torch.pow(pred, 2 - rho) / (2 - rho)
    return (-a + b).mean()


class PronosticadorRecurrente:
    def __init__(self, h: int, L: int = 52, celda: str = "lstm", oculto: int = 64,
                 capas: int = 2, epocas: int = 30, lr: float = 1e-3,
                 batch: int = 256, paciencia: int = 5, semilla: int = 0, paso: int = 1):
        self.h, self.L, self.celda = h, L, celda
        self.oculto, self.capas = oculto, capas
        self.epocas, self.lr, self.batch, self.paciencia = epocas, lr, batch, paciencia
        self.semilla, self.paso = semilla, paso  # paso: salto entre ventanas de entrenamiento

    def _rellenar(self, series, semanas_list):
        """Series más cortas que L + 2h se completan con ceros a la izquierda."""
        n_min = self.L + 2 * self.h
        out_y, out_s = [], []
        for y, s in zip(series, semanas_list):
            y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
            falta = n_min - len(y)
            if falta > 0:
                s = np.concatenate([(s[0] - np.arange(falta, 0, -1) - 1) % 52 + 1, s])
                y = np.concatenate([np.zeros(falta), y])
            out_y.append(y); out_s.append(s)
        return out_y, out_s

    def _ventanas(self, series, semanas_list):
        X, Y, Xv, Yv = [], [], [], []
        for y, sem, esc in zip(series, semanas_list, self.escalas):
            F = _features(y, sem, esc)
            ys = (np.asarray(y) / esc).astype(np.float32)
            n = len(y)
            fin_ult = n - self.h  # índice de inicio del objetivo de validación
            # validación: última ventana; entrenamiento: ventanas cuyo objetivo
            # termina antes de que empiece el objetivo de validación (sin solapamiento)
            Xv.append(F[fin_ult - self.L:fin_ult]); Yv.append(ys[fin_ult:fin_ult + self.h])
            for s in range(fin_ult - self.h, self.L - 1, -self.paso):
                X.append(F[s - self.L:s]); Y.append(ys[s:s + self.h])
        return (np.array(X), np.array(Y), np.array(Xv), np.array(Yv))

    def fit(self, series: list[np.ndarray], semanas_list: list[np.ndarray]):
        torch.manual_seed(self.semilla)
        np.random.seed(self.semilla)
        self.escalas = [float(np.mean(y)) + 1e-3 for y in series]
        series, semanas_list = self._rellenar(series, semanas_list)
        X, Y, Xv, Yv = self._ventanas(series, semanas_list)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # usa GPU si hay
        X, Y = torch.from_numpy(X).to(self.dev), torch.from_numpy(Y).to(self.dev)
        Xv, Yv = torch.from_numpy(Xv).to(self.dev), torch.from_numpy(Yv).to(self.dev)
        self.modelo = RedRecurrente(X.shape[-1], self.h, self.oculto, self.capas, self.celda).to(self.dev)
        opt = torch.optim.Adam(self.modelo.parameters(), lr=self.lr)
        mejor, mejor_estado, sin_mejora = np.inf, None, 0
        self.historial = []
        for ep in range(self.epocas):
            self.modelo.train()
            perm = torch.randperm(len(X), device=self.dev)
            for i in range(0, len(X), self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                loss = perdida_tweedie(self.modelo(X[idx]), Y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.modelo.parameters(), 1.0)
                opt.step()
            self.modelo.eval()
            with torch.no_grad():
                val = perdida_tweedie(self.modelo(Xv), Yv).item()
            self.historial.append(val)
            if val < mejor - 1e-5:
                mejor, sin_mejora = val, 0
                mejor_estado = {k: v.clone() for k, v in self.modelo.state_dict().items()}
            else:
                sin_mejora += 1
                if sin_mejora >= self.paciencia:
                    break
        self.modelo.load_state_dict(mejor_estado)
        return self

    def predict(self, series: list[np.ndarray], semanas_list: list[np.ndarray]) -> np.ndarray:
        series, semanas_list = self._rellenar(series, semanas_list)
        X = np.array([_features(y, s, e)[-self.L:]
                      for y, s, e in zip(series, semanas_list, self.escalas)])
        self.modelo.eval()
        with torch.no_grad():
            p = self.modelo(torch.from_numpy(X).to(self.dev)).cpu().numpy()
        return p * np.array(self.escalas)[:, None]
