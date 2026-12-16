# Datos del caso aplicado

## Disponibilidad

Los registros de ventas usados en el caso aplicado pertenecen a una distribuidora de consumo masivo de Lima (Perú) y se obtuvieron con autorización de la empresa exclusivamente para esta investigación. **No se publican** porque contienen información comercial confidencial (códigos de producto, volúmenes, sucursales, canales y precios). La empresa no se identifica.

Lo que sí se publica:

| Archivo | Contenido |
|---|---|
| `plantilla_ventas.csv` | Formato de entrada con filas ficticias, para usar el código con datos propios. |
| `../resultados/caso_aplicado/resultados_por_serie_anonimizado.csv` | MASE y RMSSE de cada método, por serie y origen. Los códigos de SKU se reemplazaron por identificadores aleatorios (`S0001`…`S1991`) y se eliminaron los volúmenes. Basta para reproducir todas las pruebas estadísticas de la tesis (Friedman, Nemenyi, Wilcoxon-Holm, no inferioridad de HE3). |
| `../resultados/caso_aplicado/tabla_*.csv` | Tablas agregadas (globales y por patrón de demanda). |

Sin los datos de la empresa, todo el código corre de principio a fin con el **panel sintético** que genera `src/datos.py` (`generar_dataset_sintetico`: 300 SKU, 156 semanas, proceso tipo Croston con estacionalidad de Fiestas Patrias y Navidad).

Las solicitudes de acceso a los datos originales con fines de verificación académica pueden dirigirse al autor; su entrega depende de la autorización de la empresa.

## Formato de entrada

Una fila por venta o por día; separador coma y punto decimal (ver `plantilla_ventas.csv`).

| Columna | Obligatoria | Descripción |
|---|---|---|
| `sku` | Sí | Código del producto |
| `fecha` | Sí | AAAA-MM-DD |
| `cantidad` | Sí | Unidades vendidas (las negativas, devoluciones, se llevan a 0) |
| `sucursal` | No | Para pronosticar SKU por sucursal (`--nivel sku,sucursal`) |
| `canal` | No | Mayorista, minorista, etc. |
| `precio_unitario` | No | Soles |
| `promocion` | No | 1/0 |

No incluyas filas con cantidad 0: `cargar_csv_ventas` agrega a semanas (lunes) y crea las semanas sin venta con demanda 0. Si tu archivo no trae encabezado, pasa los nombres en orden con `columnas=[...]`.

Copia tu archivo como `data/ventas.csv`: la carpeta `data/` está en `.gitignore` (salvo esta guía y la plantilla), para que los datos reales nunca se suban por error.
