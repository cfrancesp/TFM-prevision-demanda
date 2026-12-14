"""Comprueba que las tablas de reports/tables coinciden con una copia anterior.

Compara celda a celda cada CSV de la copia con el actual: los números con una
tolerancia (por defecto 1e-9) y el resto como texto. Sirve para verificar que
regenerar los informes (python main.py informes) reproduce todas las cifras.

Resultado por archivo:
- idéntica:  todas las celdas coinciden.
- redondeo:  solo hay diferencias ≤ 0,001 (último decimal de un valor redondeado).
- DISTINTA:  alguna diferencia mayor, o cambia la forma de la tabla.

Uso:  python -m src.comprobar_tablas <carpeta_copia> [tolerancia]
      python -m src.comprobar_tablas ~/Desktop/tablas_antes_dia15
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

REDONDEO = 1e-3


def leer(ruta: Path) -> pd.DataFrame:
    """CSV como texto puro (sin interpretar cabeceras ni vacíos), para comparar celda a celda."""
    return pd.read_csv(ruta, header=None, dtype=str, keep_default_na=False)


def comparar(antes: pd.DataFrame, ahora: pd.DataFrame, tolerancia: float) -> tuple[str, str]:
    """Estado de la comparación de dos tablas y un detalle breve."""
    if antes.shape != ahora.shape:
        return "DISTINTA", f"forma {antes.shape} → {ahora.shape}"

    a, b = antes.to_numpy(), ahora.to_numpy()
    num_a = pd.DataFrame(a).apply(pd.to_numeric, errors="coerce").to_numpy()
    num_b = pd.DataFrame(b).apply(pd.to_numeric, errors="coerce").to_numpy()
    numericas = ~np.isnan(num_a) & ~np.isnan(num_b)

    texto_distinto = (~numericas) & (a != b)            # celdas de texto que cambian
    with np.errstate(invalid="ignore"):              # inf − inf da NaN: se trata aparte
        diferencia = np.where(numericas & (num_a != num_b), np.abs(num_a - num_b), 0.0)
    diferencia = np.nan_to_num(diferencia, nan=np.inf)  # inf frente a otro valor → distinta
    maxima = diferencia.max() if diferencia.size else 0.0

    if texto_distinto.any():
        fila, col = np.argwhere(texto_distinto)[0]
        return "DISTINTA", f"texto en fila {fila}, columna {col}: '{a[fila, col]}' → '{b[fila, col]}'"
    if maxima <= tolerancia:
        return "idéntica", ""
    n = int((diferencia > tolerancia).sum())
    estado = "redondeo" if maxima <= REDONDEO else "DISTINTA"
    return estado, f"{n} celdas, diferencia máxima {maxima:.2g}"


def main(copia: str, tolerancia: float = 1e-9) -> None:
    """Compara todos los CSV de la copia con los de reports/tables."""
    carpeta = Path(copia).expanduser()
    archivos = sorted(carpeta.glob("*.csv"))
    assert archivos, f"No hay CSV en {carpeta}"

    resumen = {"idéntica": 0, "redondeo": 0, "DISTINTA": 0, "falta": 0}
    for ruta in archivos:
        actual = config.TABLES_DIR / ruta.name
        if not actual.exists():
            estado, detalle = "falta", "ya no existe en reports/tables"
        else:
            estado, detalle = comparar(leer(ruta), leer(actual), tolerancia)
        resumen[estado] += 1
        print(f"{estado:<9} {ruta.name:<40} {detalle}")

    nuevas = sorted({p.name for p in config.TABLES_DIR.glob("*.csv")}
                    - {p.name for p in archivos})
    if nuevas:
        print(f"\nNuevas (no estaban en la copia): {', '.join(nuevas)}")
    print("\nResumen: " + ", ".join(f"{k} {v}" for k, v in resumen.items()))
    if resumen["DISTINTA"] == resumen["falta"] == 0:
        print("Comprobación superada: los informes regenerados reproducen todas las tablas")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python -m src.comprobar_tablas <carpeta_copia> [tolerancia]")
    else:
        main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1e-9)