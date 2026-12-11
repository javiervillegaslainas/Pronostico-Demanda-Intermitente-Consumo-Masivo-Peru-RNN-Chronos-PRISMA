# Modelos fundacionales de series de tiempo y arquitecturas recurrentes para el pronóstico de demanda intermitente en la distribución de consumo masivo del Perú

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![Chronos](https://img.shields.io/badge/Chronos--Bolt-zero--shot-FF9900)](https://github.com/amazon-science/chronos-forecasting)
[![PRISMA](https://img.shields.io/badge/PRISMA-2020-informational)](https://www.prisma-statement.org/)
[![OSF](https://img.shields.io/badge/OSF-registro%20pendiente-lightgrey)](#registro-del-protocolo-y-disponibilidad-de-datos)
[![Code License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Data License](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey)](LICENSE-DATA.md)
[![Status](https://img.shields.io/badge/Tesis-en%20sustentaci%C3%B3n-orange)](#citación)

Repositorio oficial del código, los datos de la revisión sistemática, el protocolo y el material suplementario de la tesis de maestría:

> A. J. Villegas Lainas, **"Modelos fundacionales de series de tiempo y arquitecturas recurrentes para el pronóstico de demanda intermitente en la distribución de consumo masivo del Perú"**, tesis de maestría, Unidad de Posgrado de la Facultad de Ingeniería de Sistemas e Informática, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú, 2026.

y del artículo de revisión asociado:

> A. J. Villegas Lainas, **"Recurrent neural networks and time series foundation models for demand forecasting of fast-moving consumer goods: a systematic review"** (en preparación).

> ⚠️ **Alcance.** Los resultados del caso aplicado provienen de una sola distribuidora y de una muestra parcial de su historial (ver [Caso aplicado](#caso-aplicado)). Sirven para comparar métodos entre sí en ese contexto; no son una garantía de desempeño en otras empresas.

**English summary.** Code, systematic-review data and protocol for a master's thesis (UNMSM, Peru) that (i) reviews, following PRISMA 2020, the evidence on recurrent neural networks and time series foundation models for FMCG demand forecasting (1,161 Scopus records + 13 from citation searching → 96 included studies), and (ii) compares Croston, SBA, TSB, a 13-week moving average, seasonal naive, global LSTM/GRU (Tweedie loss) and zero-shot Chronos-Bolt on 1,991 weekly SKU series of a Peruvian FMCG distributor (rolling origin, K = 3, h = 12; RMSSE/MASE; Friedman–Nemenyi, Wilcoxon–Holm, bootstrap non-inferiority). Company sales data are confidential and are not shared; anonymized per-series errors, aggregated tables, a synthetic data generator and an input template are provided so that every analysis can be re-run.

---

## Tabla de contenidos

- [Resumen](#resumen)
- [Diseño de la investigación](#diseño-de-la-investigación)
- [Revisión sistemática (PRISMA 2020)](#revisión-sistemática-prisma-2020)
- [Caso aplicado](#caso-aplicado)
- [Resultados principales](#resultados-principales)
- [Entorno experimental](#entorno-experimental)
- [Instalación](#instalación)
- [Uso](#uso)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Registro del protocolo y disponibilidad de datos](#registro-del-protocolo-y-disponibilidad-de-datos)
- [Ética y gobierno de datos](#ética-y-gobierno-de-datos)
- [Licencia](#licencia)
- [Citación](#citación)

---

## Resumen

El pronóstico de la demanda por SKU sostiene las decisiones de compra y reposición en la distribución de consumo masivo, pero gran parte del portafolio tiene **demanda intermitente**: muchas semanas sin venta y tamaños de pedido variables. La investigación evalúa la precisión de los **modelos fundacionales de series de tiempo** y de las **arquitecturas recurrentes globales**, frente a los **métodos clásicos para intermitencia**, en dos fases:

| Fase | Objetivo | Método | Producto |
|---|---|---|---|
| **1. Revisión sistemática** | OE1 | PRISMA 2020, Scopus, cribado en dos fases (reglas + asistido por IA con validación humana), rúbrica de calidad Q1–Q5, síntesis SWiM | 96 estudios incluidos; brechas metodológicas y geográficas |
| **2. Caso aplicado** | OE2–OE4 | Clasificación Syntetos–Boylan; Croston/SBA/TSB, MM13, naive estacional; LSTM/GRU globales; Chronos-Bolt *zero-shot*; origen móvil | Comparación estadística de 9 métodos en 1.991 SKU |

### Objetivos e hipótesis

| Código | Enunciado (resumido) | Criterio de decisión (fijado antes de correr el caso) | Resultado |
|---|---|---|---|
| **P1** (OE1) | La literatura no contiene comparaciones rigurosas entre modelos fundacionales y RNN para demanda intermitente de consumo masivo, ni evidencia del Perú | < 10 % de estudios combina líneas base para intermitencia con métricas escaladas y ninguno es del Perú | **Verificada** |
| **P2** (OE2) | La demanda de la mayoría de los SKU no es suave | > 50 % de series intermitentes, irregulares o erráticas (ADI = 1,32; CV² = 0,49) | **Verificada** (96,5 %) |
| **HE1** (OE3) | LSTM y GRU globales obtienen menor RMSSE que Croston, SBA, TSB, MM13 y naive estacional | Friedman + Nemenyi, Wilcoxon–Holm (α = 0,05) | **Rechazo parcial**: superan a Croston, SBA y naive; no a TSB ni a MM13 |
| **HE2** (OE3) | La ventaja de las RNN frente a los clásicos depende del patrón de demanda | Diferencias por clase Syntetos–Boylan | **Aceptada** |
| **HE3** (OE4) | Chronos-Bolt *zero-shot* tiene RMSSE no mayor que las RNN y menor que los clásicos | No inferioridad frente a GRU con margen δ = 2 % del RMSSE medio de GRU (IC 95 % bootstrap por SKU) + Wilcoxon–Holm | **Aceptación parcial**: no inferior (y mejor) que GRU y mejor que Croston/SBA/TSB/naive; no supera a MM13 |
| **HG** | Los modelos fundacionales y las RNN globales obtienen menor RMSSE que los clásicos | Síntesis de HE1–HE3 | **Aceptación parcial** |

---

## Diseño de la investigación

```
 ┌──────────────────── FASE 1: REVISIÓN SISTEMÁTICA (PRISMA 2020) ────────────────────┐
 │ Scopus (1161) + otros métodos (13) → duplicados (−3) → fase 1: reglas E1–E4 (−340)  │
 │ → fase 2: resumen, asistida por IA, E5–E8 (−522) → texto completo (102 evaluados)   │
 │ → 96 incluidos → extracción (27 campos) + calidad Q1–Q5 → síntesis SWiM (PI1–PI4)   │
 └──────────────────────────────────────┬──────────────────────────────────────────────┘
                                        ▼  brechas: sin TS-FM vs. RNN en intermitencia, sin Perú
 ┌──────────────────── FASE 2: CASO APLICADO (distribuidora peruana) ──────────────────┐
 │ Ventas diarias → panel semanal por SKU → filtros (≥ 64 sem., ≥ 3 ventas, activo)    │
 │ → clasificación ADI/CV² → origen móvil (K = 3, h = 12)                              │
 │   ├─ Clásicos: Croston · SBA · TSB · MM13 · naive estacional (α = 0,1)             │
 │   ├─ RNN globales: LSTM · GRU (ventana 52, pérdida Tweedie ρ = 1,5)                 │
 │   └─ Fundacional: Chronos-Bolt-small zero-shot (mediana y media de cuantiles)       │
 │ → MASE · RMSSE · WAPE · sesgo → Friedman + Nemenyi · Wilcoxon–Holm · no inferioridad │
 └─────────────────────────────────────────────────────────────────────────────────────┘
```

Figuras del diseño y de la arquitectura en [`docs/figuras/`](docs/figuras/).

---

## Revisión sistemática (PRISMA 2020)

![Diagrama PRISMA 2020](revision_sistematica/figuras/diagrama_prisma_2020.png)

### Búsqueda

| Elemento | Detalle |
|---|---|
| Base de datos | Scopus (TITLE-ABS-KEY), 2 de diciembre de 2026 |
| Cadena | [`revision_sistematica/protocolo/cadena_busqueda_scopus.txt`](revision_sistematica/protocolo/cadena_busqueda_scopus.txt) |
| Filtros | 2019–2026; artículos y *conference papers*; inglés o español |
| Validación de la cadena | Tres iteraciones (1827 → 706 → 1161 registros); la final contiene los 706 de la versión estricta |
| Otros métodos | 13 registros por búsqueda de citas |

### Criterios de elegibilidad

| Código | Criterio |
|---|---|
| IC1 | Artículo o *conference paper*, 2019–2026, inglés o español |
| IC2 | Pronóstico de demanda o ventas de bienes de consumo masivo (retail, supermercados, FMCG, alimentos y bebidas, farmacia no hospitalaria, distribución, e-commerce de bienes de consumo) |
| IC3 | Usa una red recurrente (RNN, LSTM, GRU, DeepAR, Seq2Seq) o un modelo fundacional/LLM como modelo de pronóstico (propuesto o comparado) |
| IC4 | Estudio primario con evaluación empírica |
| E1–E4 | Reglas de la fase 1 (no es pronóstico de demanda; demanda no de bienes de consumo; solo métodos estadísticos; LLM para otra tarea) |
| E5–E8 | Sector distinto de consumo masivo; no es estudio de pronóstico de demanda; sin RNN ni modelo fundacional; no primario |

### Cifras del flujo

| Fase | n |
|---|---:|
| Registros identificados (Scopus + otros métodos) | 1161 + 13 |
| Duplicados eliminados | 3 |
| Excluidos en la fase 1 (reglas) | 340 |
| Excluidos en la fase 2 (resumen) | 522 (+ 12 de otros métodos) |
| Informes buscados / no recuperados | 297 / 195 |
| Evaluados a texto completo / excluidos | 102 / 6 |
| **Estudios incluidos** | **96** |

### Fiabilidad del cribado asistido

La fase 2 se hizo con asistencia de un modelo de lenguaje (Claude, Anthropic), que registró para cada decisión el criterio y el fragmento del resumen que la sustenta. El autor revisó **a ciegas** una muestra estratificada de 40 decisiones (16 inclusiones, 24 exclusiones, E1–E8): acuerdo 40/40, **κ de Cohen = 1,00** (IC 95 % Clopper–Pearson del acuerdo: 91,2–100 %). Ver [`validacion_kappa_muestra40.csv`](revision_sistematica/datos/validacion_kappa_muestra40.csv).

### Evaluación de calidad (Q1–Q5)

| Criterio | Definición |
|---|---|
| Q1 | Datos descritos (origen, tamaño, periodo) y públicos o identificables |
| Q2 | Compara con líneas base estadísticas o naive (ETS/ARIMA, Croston/SBA/TSB) |
| Q3 | Validación temporal sin fuga de información (holdout temporal u origen móvil) |
| Q4 | Métrica escalada apta para intermitencia (MASE, RMSSE, WRMSSE, WQL) |
| Q5 | Pruebas de significancia o varias corridas/semillas |

Puntaje = n.º de criterios cumplidos: 4–5 alta, 3 media, 0–2 baja.

### Hallazgos principales (96 estudios)

- LSTM aparece en **87 de 96** estudios; solo **2** evalúan un modelo fundacional de series de tiempo.
- Solo **6** se comparan con métodos específicos para demanda intermitente (Croston, SBA, TSB).
- **Ningún** estudio procede de Latinoamérica tras la lectura a texto completo, ni del Perú.

Figuras bibliométricas (año, modelos, métricas, familia del mejor modelo, sectores, países) en [`revision_sistematica/figuras/`](revision_sistematica/figuras/).

---

## Caso aplicado

### Datos

| Paso | Resultado |
|---|---|
| Fuente | Registros de ventas de una distribuidora de consumo masivo de Lima (cinco sucursales; canales mayorista y minorista), ene-2023 a jul-2026 |
| Limpieza | Se excluyen cargos que no son productos (flete); devoluciones (cantidades negativas) → 0; se descarta la última semana incompleta |
| Agregación | Semanal (lunes) por SKU sumando sucursales; semanas sin venta = 0; cada serie inicia en su primera venta |
| Filtros | ≥ 64 semanas de historia, ≥ 3 semanas con venta y ventas en las 26 semanas previas al primer origen de prueba (solo información anterior al test) |
| **Panel final** | **1.991 SKU**, 56,1 % de semanas con demanda cero |
| Bloques de evaluación | 3 orígenes × SKU evaluables = **5.973** |

> **Muestra parcial.** La corrida definitiva (Google Colab, 10-dic-2026) leyó ≈ 1,92 millones de los 5,63 millones de registros (≈ 34 %) por una carga truncada del archivo. El autor decidió usarla como resultado definitivo y lo declara en Métodos y Limitaciones de la tesis.

### Clasificación Syntetos–Boylan (ADI = 1,32; CV² = 0,49)

| Patrón | SKU | % |
|---|---:|---:|
| Irregular (*lumpy*) | 1.174 | 59,0 |
| Intermitente | 394 | 19,8 |
| Errática | 354 | 17,8 |
| Suave | 69 | 3,5 |

### Modelos

| Familia | Métodos | Configuración |
|---|---|---|
| Clásicos para intermitencia | Croston, SBA, TSB | α = 0,1 (implementación propia en `src/clasicos.py`) |
| Referencias | Media móvil 13 semanas (MM13), naive estacional | — |
| Recurrentes globales | LSTM, GRU | Un solo modelo para todas las series; ventana L = 52; entradas: demanda escalada, indicador de ocurrencia, tiempo desde la última demanda, semana del año (sen/cos); 2 capas × 64 unidades; salida directa multi-horizonte con softplus; pérdida de desviación Tweedie (ρ = 1,5); Adam lr = 1e-3, lote 256, ≤ 30 épocas, parada temprana (paciencia 5), una de cada dos ventanas de entrenamiento (paso = 2); reentrenadas en cada origen |
| Fundacional | Chronos-Bolt-small (`amazon/chronos-bolt-small`) | *Zero-shot* (sin reentrenar); se usan la mediana y la media de los cuantiles predictivos |

### Protocolo de evaluación

- **Origen móvil:** K = 3 orígenes, horizonte h = 12 semanas (las últimas 36 semanas en tres bloques consecutivos); cada modelo solo ve datos anteriores al origen.
- **Métricas:** MASE (Hyndman y Koehler, 2006), RMSSE (M5; Makridakis et al., 2022), WAPE y sesgo relativo. MAPE no se usa porque se indefine con ceros.
- **Pruebas:** Friedman con post-hoc de Nemenyi sobre rangos por bloque; Wilcoxon de rangos con signo con corrección de Holm; no inferioridad de HE3 con IC 95 % bootstrap por SKU (5.000 remuestreos, semilla 42) y margen δ = 2 % del RMSSE medio de GRU.

---

## Resultados principales

### Desempeño global (1.991 SKU, 5.973 bloques)

| Método | MASE | **RMSSE** | WAPE | Sesgo | Rango medio RMSSE | Tiempo (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Chronos-mediana** | **0,729** | **0,591** | **0,708** | −0,236 | 4,24 | 18,8 |
| Chronos-media | 0,835 | 0,607 | 0,748 | −0,085 | 4,26 | 18,8 |
| MM13 | 0,864 | 0,607 | 0,791 | 0,014 | **3,88** | 0,1 |
| TSB | 0,879 | 0,609 | 0,775 | 0,005 | 4,23 | 0,4 |
| GRU | 0,957 | 0,649 | 0,789 | −0,046 | 4,95 | 23,8 |
| LSTM | 0,982 | 0,662 | 0,821 | 0,006 | 5,22 | 29,9 |
| SBA | 1,304 | 0,743 | 0,883 | 0,073 | 5,32 | 0,4 |
| Croston | 1,344 | 0,755 | 0,902 | 0,130 | 5,84 | 0,4 |
| Naive estacional | 1,172 | 0,955 | 0,980 | 0,014 | 7,05 | 0,0 |

- **Friedman:** χ² = 6394,9; gl = 8; N = 5973; p < 0,001. **Distancia crítica de Nemenyi** = 0,156.
- **HE3 (no inferioridad frente a GRU):** diferencia media de RMSSE Chronos-mediana − GRU = −0,059, IC 95 % [−0,068; −0,047] < δ = 0,013 → no inferior (y mejor); gana a GRU en el 61 % de los bloques.
- Chronos-mediana supera a Croston, SBA, TSB y naive estacional (Wilcoxon–Holm, p < 0,001), pero **MM13 gana en el 63 % de los bloques** y tiene el mejor rango medio. Chronos-mediana subpronostica (sesgo −23,6 %).

### RMSSE por patrón de demanda

| Método | Errática | Intermitente | Irregular | Suave |
|---|---:|---:|---:|---:|
| Chronos-mediana | 0,827 | **0,361** | **0,586** | 0,758 |
| Chronos-media | **0,819** | 0,390 | 0,607 | 0,759 |
| MM13 | 0,836 | 0,408 | 0,597 | 0,747 |
| TSB | 0,824 | 0,419 | 0,601 | **0,742** |
| GRU | 0,831 | 0,466 | 0,650 | 0,761 |
| LSTM | 0,838 | 0,469 | 0,667 | 0,778 |
| SBA | 0,827 | 0,666 | 0,742 | 0,763 |
| Croston | 0,832 | 0,686 | 0,754 | 0,770 |
| Naive estacional | 1,092 | 0,791 | 0,964 | 1,044 |

Las mayores diferencias aparecen en las series **intermitentes e irregulares**, donde Croston y SBA sobrepronostican y no siguen la caída de la demanda. Tablas completas en [`resultados/caso_aplicado/`](resultados/caso_aplicado/).

---

## Entorno experimental

| Componente | Configuración usada en la tesis |
|---|---|
| Plataforma | Google Colab Pro |
| GPU | NVIDIA T4 (15,0 GB disponibles) |
| RAM | 12,7 GB |
| Software | Python 3, PyTorch ≥ 2.2, chronos-forecasting ≥ 1.4, pandas ≥ 2.1, NumPy ≥ 1.26 |
| Semillas | Redes: 0; bootstrap: 42; panel sintético: 42 |

Requisito mínimo: CPU con Python 3.10+. Sin GPU, el panel sintético completo (incluido Chronos) corre en unos 10–20 minutos. Chronos descarga sus pesos desde Hugging Face la primera vez (≈ 200 MB).

---

## Instalación

```bash
git clone https://github.com/javiervillegaslainas/Pronostico-Demanda-Intermitente-Consumo-Masivo-Peru-RNN-Chronos-PRISMA.git
cd Pronostico-Demanda-Intermitente-Consumo-Masivo-Peru-RNN-Chronos-PRISMA

python -m venv .venv && source .venv/bin/activate   # opcional
pip install -r requirements.txt
```

---

## Uso

### 1. Notebook (recomendado)

| Notebook | Para qué |
|---|---|
| [`notebooks/pronostico_demanda_intermitente_colab.ipynb`](notebooks/pronostico_demanda_intermitente_colab.ipynb) | **Versión exacta que produjo los resultados de la tesis.** Autocontenido: escribe `src/` con `%%writefile`. Ábrelo en Colab, elige *T4 GPU*, sube tu CSV (o usa el panel sintético) y ejecuta todo; al final descarga `resultados.zip`. |
| [`notebooks/pronostico_demanda_intermitente.ipynb`](notebooks/pronostico_demanda_intermitente.ipynb) | Misma secuencia para uso local, importando `src/` desde la raíz del repositorio. |

### 2. Línea de comandos

```bash
# Panel sintético (no requiere datos)
python -m src.experimento

# Sin Chronos (sin internet o sin GPU)
python -m src.experimento --sin-chronos

# Datos propios con encabezado (formato de data/plantilla_ventas.csv)
python -m src.experimento --csv data/ventas.csv --nivel sku
python -m src.experimento --csv data/ventas.csv --nivel sku,sucursal
```

### 3. Reproducir las pruebas estadísticas de la tesis (sin datos de la empresa)

```bash
python scripts/analisis_he3.py resultados/caso_aplicado/resultados_por_serie_anonimizado.csv
```

Imprime el RMSSE medio por método, la prueba de no inferioridad de HE3, Friedman, rangos medios y distancia crítica de Nemenyi, Wilcoxon–Holm de Chronos contra cada método y los resultados por patrón de demanda.

### 4. Datos de la revisión

Los CSV de [`revision_sistematica/datos/`](revision_sistematica/datos/) (UTF-8 con BOM, se abren directo en Excel) y el libro [`revision_prisma_datos.xlsx`](revision_sistematica/datos/revision_prisma_datos.xlsx) contienen:

| Archivo | Contenido |
|---|---|
| `cribado_registros.csv` | Los 1174 registros: decisión en título/resumen, criterio, base de la decisión y estado final |
| `extraccion_datos.csv` | 297 informes buscados: ficha de extracción de 27 campos, estado final (96 incluidos, 6 excluidos, 195 no recuperados) y Q1–Q5 |
| `calidad_q1_q5.csv` | Calificación Q1–Q5 de los 102 informes leídos a texto completo |
| `rubrica_calidad.csv`, `criterios_elegibilidad.csv` | Definiciones |
| `validacion_kappa_muestra40.csv` | Muestra de validación humana (κ) |
| `informes_no_recuperados.csv` | 195 informes no recuperados y motivo |
| `cifras_prisma.csv` | Cifras del diagrama de flujo |

---

## Estructura del repositorio

```
.
├── src/                              # Código del caso aplicado
│   ├── datos.py                      #   panel sintético, carga de CSV, clasificación Syntetos–Boylan
│   ├── clasicos.py                   #   Croston, SBA, TSB, media móvil, naive estacional
│   ├── recurrente.py                 #   LSTM/GRU global con pérdida Tweedie
│   ├── fundacional.py                #   Chronos-Bolt zero-shot
│   ├── metricas.py                   #   MASE, RMSSE, WAPE, sesgo
│   └── experimento.py                #   origen móvil, tablas y CLI
├── notebooks/                        # Notebook de Colab (corrida de la tesis) y versión local
├── scripts/analisis_he3.py           # Friedman–Nemenyi, Wilcoxon–Holm, no inferioridad HE3
├── data/                             # Plantilla de entrada y declaración de disponibilidad (sin datos reales)
├── resultados/caso_aplicado/         # Tablas agregadas, errores por serie anonimizados y figuras
├── revision_sistematica/
│   ├── protocolo/                    # Cadena de búsqueda y texto del registro OSF (65 campos)
│   ├── datos/                        # Cribado, extracción, calidad, kappa, no recuperados, cifras PRISMA
│   └── figuras/                      # Diagrama PRISMA 2020 y figuras bibliométricas
├── docs/figuras/                     # Diseño de la investigación, arquitectura, rangos de Nemenyi
├── requirements.txt
├── CITATION.cff
├── LICENSE                           # MIT (código)
├── LICENSE-DATA.md                   # CC BY 4.0 (datos derivados y figuras)
└── README.md
```

---

## Registro del protocolo y disponibilidad de datos

- **Protocolo de la revisión:** registrado (retrospectivamente) en OSF Registries con la plantilla *Generalized Systematic Review Registration*. DOI: **10.17605/OSF.IO/XXXXX** *(pendiente)*. Texto completo de los 65 campos en [`revision_sistematica/protocolo/registro_osf.md`](revision_sistematica/protocolo/registro_osf.md).
- **Datos de la revisión** (cribado, extracción, calidad, validación, cifras PRISMA) y **scripts de análisis:** este repositorio, bajo CC BY 4.0 y MIT. Corresponden a los campos 41, 50 y 64 del registro OSF.
- **Datos del caso aplicado:** los registros de ventas de la distribuidora son confidenciales y no se publican. Se comparten los errores por serie con identificadores anonimizados, las tablas agregadas, el generador de datos sintéticos y la plantilla de entrada; ver [`data/README.md`](data/README.md).
- **No se incluyen** los resúmenes ni los textos completos de los artículos revisados (derechos de sus editores).

---

## Ética y gobierno de datos

- La revisión sistemática es un análisis secundario de literatura publicada; no involucra participantes humanos.
- El caso aplicado usa datos transaccionales agregados de una empresa, sin datos personales de clientes. Se usaron con autorización de la empresa, que no se identifica.
- Los códigos de SKU se reemplazaron por identificadores aleatorios y no se publican volúmenes, precios, sucursales ni canales.
- **Uso de IA:** el cribado de la fase 2, la extracción y la precalificación de calidad se hicieron con asistencia de un modelo de lenguaje (Claude, Anthropic); las decisiones quedaron registradas con su justificación y fueron verificadas por el autor (ver la sección de fiabilidad y los campos 36–37 y 45–47 del registro OSF).

---

## Licencia

- **Código** (`src/`, `scripts/`, `notebooks/`): MIT (ver [LICENSE](LICENSE)).
- **Datos derivados, tablas y figuras:** CC BY 4.0 (ver [LICENSE-DATA.md](LICENSE-DATA.md)).
- **Chronos-Bolt** se distribuye bajo Apache 2.0 por sus autores; sus pesos no se incluyen aquí.

---

## Citación

Si usas este código, los datos de la revisión o el protocolo, cita:

```bibtex
@mastersthesis{villegas2026demanda,
  title   = {Modelos fundacionales de series de tiempo y arquitecturas recurrentes
             para el pron{\'o}stico de demanda intermitente en la distribuci{\'o}n
             de consumo masivo del Per{\'u}},
  author  = {Villegas Lainas, Alex Javier},
  school  = {Universidad Nacional Mayor de San Marcos},
  address = {Lima, Per{\'u}},
  year    = {2026},
  type    = {Tesis de maestr{\'i}a}
}
```

### Referencias metodológicas clave

- Croston, J. D. (1972). Forecasting and stock control for intermittent demands. *Operational Research Quarterly, 23*(3), 289–303.
- Syntetos, A. A., & Boylan, J. E. (2005). The accuracy of intermittent demand estimates. *International Journal of Forecasting, 21*(2), 303–314.
- Syntetos, A. A., Boylan, J. E., & Croston, J. D. (2005). On the categorization of demand patterns. *Journal of the Operational Research Society, 56*(5), 495–503.
- Teunter, R. H., Syntetos, A. A., & Babai, M. Z. (2011). Intermittent demand: Linking forecasting to inventory obsolescence. *European Journal of Operational Research, 214*(3), 606–615.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688.
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting, 38*(4), 1346–1364.
- Ansari, A. F., et al. (2024). Chronos: Learning the language of time series. *Transactions on Machine Learning Research*.
- Page, M. J., et al. (2021). The PRISMA 2020 statement: an updated guideline for reporting systematic reviews. *BMJ, 372*, n71.

**Contacto:** Alex Javier Villegas Lainas — alexjaviervillegaslainas@gmail.com
# Pronostico-Demanda-Intermitente-Consumo-Masivo-Peru-RNN-Chronos-PRISMA
