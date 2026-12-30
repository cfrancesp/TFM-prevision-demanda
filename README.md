# Previsión de la demanda para gestionar el stock en el almacén y de la demanda promocional

Trabajo Fin de Máster · Máster Universitario en Ciencia de Datos (UOC) · Cecilia Francés Pascual · 2026

Sistema que prevé la venta diaria de cada producto en cada tienda para los 16 días siguientes, mide el incremento de venta asociado a las promociones y convierte la previsión en una recomendación de pedido (stock de seguridad, nivel objetivo y cantidad a pedir). Se ha desarrollado y evaluado con los datos públicos de **Corporación Favorita** (Kaggle): 18 tiendas de Quito y 7 familias de alimentos refrigerados, congelados y preparados.

## Resultados principales (conjunto de prueba, 31/07–15/08/2017)

| Modelo | WAPE (%) | Sesgo (%) |
|---|---|---|
| Naive estacional | 55,0 | −0,5 |
| Media móvil 28 días | 47,4 | +4,9 |
| ETS | 44,7 | +1,5 |
| LightGBM sin promoción | 43,2 | +7,1 |
| **LightGBM (sistema)** | **41,9** | **+5,8** |

- Con la información de promociones, los días con rotura en los días de oferta bajan del 14,9 % al 7,9 %.
- Para un servicio del 95 %, el sistema necesita un 23 % menos de inventario que la media móvil con un plazo de reposición de 2 días (un 9 % menos con 7 días).
- En otras tres ventanas de 16 días, LightGBM es también el modelo con menor WAPE (media de los cuatro periodos: 41,6 %, frente al 44,0 % de ETS).
- Valoración económica (escenario central): ahorro de alrededor del 14 % del coste de gestionar el stock. Buena parte corresponde a un menor desperdicio, que se estima con un supuesto y no se ha medido.

Todas las cifras y figuras de la memoria están en `reports/`.

## Estructura

```
main.py                 punto de entrada único
environment.yml         entorno de Conda (environment.lock.yml: versiones exactas)
src/                    código del sistema (un módulo por etapa)
models/                 modelos LightGBM entrenados (descargar de Releases, ver abajo)
reports/figures/        figuras de la memoria (PDF)
reports/tables/         tablas de resultados (CSV) y su versión LaTeX (latex/)
notebooks/              cuadernos de exploración (solo registro del desarrollo)
data/raw/               ficheros CSV de Kaggle (no incluidos)
data/processed/         datos intermedios generados por el sistema
```

## Instalación

```bash
conda env create -f environment.yml
conda activate tfm
```

## Datos

Los datos no se incluyen en el repositorio. Descárgalos de
https://www.kaggle.com/c/favorita-grocery-sales-forecasting/data
y coloca en `data/raw/` los ficheros `train.csv`, `items.csv`, `stores.csv`,
`holidays_events.csv`, `oil.csv` y `transactions.csv`.

## Modelos entrenados

Los modelos pesan demasiado para el repositorio. Descarga `modelos_TFM.zip` de la sección **Releases** (versión v1.0) y descomprímelo en la raíz del proyecto: se creará la carpeta `models/` con los 8 modelos definitivos. Así los resultados se reproducen sin volver a entrenar.

## Ejecución

Siempre desde la carpeta raíz del proyecto:

```bash
python main.py                  # prepara los datos y genera la previsión con corte 2017-07-30
python main.py informes         # además, regenera todas las tablas y figuras de la memoria
python main.py forzar comprobar # rehace todo desde los CSV y comprueba que coincide con lo publicado
python main.py 2017-07-30       # previsión para otra fecha de corte
```

Cada etapa se omite si sus archivos ya existen. Los modelos de `models/` no se vuelven a entrenar si están presentes, de modo que los resultados del conjunto de prueba se reproducen exactamente. Cada ejecución queda registrada en `reports/pipeline.log`.

### Análisis complementarios

Se ejecutan aparte, después de `python main.py` y en este orden. Necesitan la carpeta `models/`, incluido `optuna_tweedie.json`. No modifican los modelos ni los resultados del conjunto de prueba.

```bash
python -m src.ventanas          # evaluación en tres ventanas anteriores (entrena modelos)
python -m src.ventanas_promo    # las mismas ventanas sin variables de promoción (entrena modelos)
python -m src.comprobar_promo   # de qué días procede la mejora de la información promocional
python -m src.sensibilidad      # inventario según plazo, nivel de servicio y stock inicial
python -m src.cuantiles         # prueba piloto con regresión cuantílica (entrena modelos)
```

## Módulos principales

| Módulo | Función |
|---|---|
| `data_loading`, `cleaning`, `grid` | lectura con DuckDB, limpieza y serie diaria por tienda y artículo |
| `features` | variables explicativas (desplazadas 16 y 7 días) |
| `train`, `tuning`, `reciente` | LightGBM (pérdida Tweedie), Optuna y modelo de los primeros 7 días |
| `baselines`, `estadistico` | naive estacional, media móvil y ETS |
| `analysis` | errores por horizonte, familia y tipo de demanda; SHAP |
| `promo` | ablación sin promociones e incremento promocional |
| `inventory` | política de stock, simulación y curva servicio–inventario |
| `prevision` | función `forecast(fecha_corte)`: previsión y recomendación de pedido |
| `economia` | valoración económica (ahorro y rentabilidad) |
| `ventanas`, `ventanas_promo`, `comprobar_promo` | evaluación en ventanas adicionales y aportación de las promociones |
| `sensibilidad` | análisis de sensibilidad de la política de inventario |
| `cuantiles` | prueba piloto con regresión cuantílica |
| `pipeline`, `tablas_latex`, `comprobar_tablas` | orquestación, tablas LaTeX y verificación |
