"""Pipeline del sistema de previsión (Día 14): todas las etapas encadenadas.

Etapas del sistema (en orden):
  carga → limpieza → rejilla → variables_16 → variables_7
  → modelo_lgbm → modelo_sin_promo → modelos_d7 → sigma → prevision

Cada etapa sabe qué archivos produce; si ya existen, se omite (salvo `forzar`).
- Los modelos NUNCA se reentrenan si existen (los resultados de test están
  congelados); solo se entrenan si falta algún archivo.
- Con `forzar`, las etapas de datos se rehacen desde los CSV y las de variables
  se ejecutan en modo comprobación: construyen las variables y verifican que son
  idénticas a los parquet guardados, sin sobrescribirlos (prueba de reproducibilidad).
- La etapa `prevision` se ejecuta siempre: es la salida del sistema.

Opcionalmente, `informes` regenera la evaluación (tablas y figuras de reports) con
los modelos congelados, en el mismo orden que la cadena del documento de estado.

Tiempos y decisiones de cada etapa → consola y reports/pipeline.log.

Uso (desde trabajo):  python main.py [fecha_corte] [forzar] [informes] [comprobar]
  python main.py                       → sistema; omite lo hecho; previsión 2017-07-30
  python main.py forzar comprobar      → reproducibilidad completa desde los CSV
  python main.py informes              → además, todas las tablas y figuras
"""

import gc
import logging
import platform
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import config

RUTA_LOG = config.REPORTS_DIR / "pipeline.log"
FECHA_CORTE = "2017-07-30"
P, M, T = config.PROCESSED_DIR, config.MODELS_DIR, config.TABLES_DIR


@dataclass
class Etapa:
    """Una etapa: nombre, función que la ejecuta y archivos que produce.

    tipo: "datos" (se rehace con forzar), "variables" (con forzar se comprueba),
          "modelo" (nunca se rehace si existe), "siempre" (se ejecuta siempre),
          "informe" (solo con la opción informes).
    """
    nombre: str
    funcion: Callable[..., None]
    salidas: list[Path] = field(default_factory=list)
    tipo: str = "datos"

    def hecha(self) -> bool:
        return bool(self.salidas) and all(s.exists() for s in self.salidas)


def _modelos(base: str) -> list[Path]:
    """Archivos de una configuración: <base>_ajustado y <base>_final (.txt y .json)."""
    return [M / f"{base}_{s}.{ext}" for s in ("ajustado", "final") for ext in ("txt", "json")]


# --- Funciones de cada etapa (imports locales: cada etapa carga solo lo suyo) ---
def _carga():
    from src import data_loading
    data_loading.main()


def _limpieza():
    from src import cleaning
    cleaning.main()


def _rejilla():
    from src import grid
    grid.main()


def _variables(desplazamiento: int, comprobar: bool = False):
    from src import features
    features.main(desplazamiento, comprobar)


def _modelo_lgbm():
    from src import train
    train.main_final()


def _modelo_sin_promo():
    from src import promo
    promo.main_entrenar()


def _modelos_d7():
    from src import reciente
    reciente.main()


def _sigma():
    from src import inventory
    inventory.main_sigma()


def _prevision(fecha: str, comprobar: bool):
    from src import prevision
    prevision.main(fecha, comprobar)


def etapas_sistema(fecha: str, comprobar: bool) -> list[Etapa]:
    """Etapas del sistema de previsión, en orden de ejecución."""
    ciudad = config.CITY.lower()
    return [
        Etapa("carga", _carga, [P / "train_2016_2017.parquet",
                                P / "agg_daily_store_family.parquet",
                                P / "items.parquet", P / "stores.parquet"]),
        Etapa("limpieza", _limpieza, [P / f"ventas_{ciudad}.parquet", P / "oil_diario.parquet",
                                      P / f"festivos_{ciudad}.parquet"]),
        Etapa("rejilla", _rejilla, [P / "grid.parquet"]),
        Etapa("variables_16", lambda c=False: _variables(16, c), [P / "features.parquet"],
              "variables"),
        Etapa("variables_7", lambda c=False: _variables(7, c), [P / "features_d7.parquet"],
              "variables"),
        Etapa("modelo_lgbm", _modelo_lgbm, _modelos("lgbm"), "modelo"),
        Etapa("modelo_sin_promo", _modelo_sin_promo, _modelos("lgbm_sin_promo"), "modelo"),
        Etapa("modelos_d7", _modelos_d7, _modelos("lgbm_d7") + _modelos("lgbm_sin_promo_d7"),
              "modelo"),
        Etapa("sigma", _sigma, [P / "sigma_validacion.parquet"]),
        Etapa("prevision", lambda: _prevision(fecha, comprobar), [], "siempre"),
    ]


def etapas_informes() -> list[Etapa]:
    """Evaluación completa con los modelos congelados (cadena de la sección 4 del estado)."""
    from src import (analysis, baselines, eda, economia, estadistico, figuras_eda,
                     inventory, promo, tablas_latex)
    pasos = [
        ("eda", eda.main),
        ("figuras_eda", figuras_eda.main),
        ("estadistico_validacion", lambda: estadistico.main("validacion")),
        ("baselines_validacion", lambda: baselines.main("validacion")),
        ("analysis_validacion", lambda: analysis.main("validacion")),
        ("promo_validacion", lambda: promo.main_error("validacion")),
        ("analysis_shap", analysis.main_shap),
        ("promo_shap", promo.main_shap),
        ("estadistico_test", lambda: estadistico.main("test")),
        ("baselines_test", lambda: baselines.main("test")),
        ("analysis_test", lambda: analysis.main("test")),
        ("promo_test", lambda: promo.main_error("test")),
        ("promo_incremento", promo.main_incremento),
        ("stock_simular", inventory.main_simular),
        ("stock_curva", inventory.main_curva),
        ("economia", economia.main),
        ("tablas_latex", tablas_latex.main),
    ]
    return [Etapa(n, f, [], "informe") for n, f in pasos]


# --- Ejecución -----------------------------------------------------------------
def configurar_log() -> logging.Logger:
    """Mensajes con hora a la consola y a reports/pipeline.log (se añade, no se borra)."""
    log = logging.getLogger("pipeline")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    formato = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for manejador in (logging.StreamHandler(sys.stdout),
                      logging.FileHandler(RUTA_LOG, encoding="utf-8")):
        manejador.setFormatter(formato)
        log.addHandler(manejador)
    return log


def fijar_semillas(semilla: int = config.SEED) -> None:
    """Semilla común para random y numpy (LightGBM lleva la suya en los parámetros)."""
    random.seed(semilla)
    np.random.seed(semilla)


def versiones() -> str:
    """Versiones de Python y de las librerías clave (quedan en el log)."""
    import lightgbm
    import pandas
    return (f"Python {platform.python_version()} | pandas {pandas.__version__} | "
            f"lightgbm {lightgbm.__version__} | numpy {np.__version__}")


def ejecutar(etapa: Etapa, log: logging.Logger, forzar: bool) -> float:
    """Ejecuta u omite una etapa según su tipo; devuelve los segundos empleados."""
    comprobar_variables = forzar and etapa.tipo == "variables" and etapa.hecha()
    if etapa.tipo == "modelo" and etapa.hecha():
        log.info(f"[{etapa.nombre}] omitida: modelos congelados ya guardados")
        return 0.0
    if etapa.tipo in ("datos", "variables") and etapa.hecha() and not forzar:
        log.info(f"[{etapa.nombre}] omitida: salidas ya existen")
        return 0.0

    modo = " (comprobación, sin sobrescribir)" if comprobar_variables else ""
    log.info(f"[{etapa.nombre}] inicio{modo}")
    inicio = time.perf_counter()
    if comprobar_variables:
        etapa.funcion(True)
    else:
        etapa.funcion()
    segundos = time.perf_counter() - inicio
    gc.collect()                                   # libera memoria entre etapas (8 GB)
    log.info(f"[{etapa.nombre}] fin en {segundos / 60:.1f} min")
    return segundos


def main(argumentos: list[str] | None = None) -> None:
    """Lee las opciones de la terminal y ejecuta las etapas en orden."""
    args = sys.argv[1:] if argumentos is None else argumentos
    fecha = next((a for a in args if a[:2] == "20"), FECHA_CORTE)
    forzar, informes, comprobar = ("forzar" in args, "informes" in args, "comprobar" in args)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    log = configurar_log()
    fijar_semillas()
    log.info("=" * 70)
    log.info(f"Pipeline | corte {fecha} | forzar={forzar} informes={informes} "
             f"comprobar={comprobar} | semilla {config.SEED}")
    log.info(versiones())

    etapas = etapas_sistema(fecha, comprobar) + (etapas_informes() if informes else [])
    tiempos = {}
    total = time.perf_counter()
    for etapa in etapas:
        try:
            tiempos[etapa.nombre] = ejecutar(etapa, log, forzar)
        except Exception:
            log.exception(f"[{etapa.nombre}] ERROR: pipeline detenido")
            raise

    log.info("Resumen de tiempos (min): " + ", ".join(
        f"{n} {s / 60:.1f}" for n, s in tiempos.items() if s > 0))
    log.info(f"Pipeline completo en {(time.perf_counter() - total) / 60:.1f} min")


if __name__ == "__main__":
    main()