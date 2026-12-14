"""
Favorita solo apunta una fila cuando un articulo se vende, si un día no se vende no hay fila
se van a hacer tres cosas:
    crear una fila para cada día de serie empezando en su primera venta
    puso 0 en las ventas de esos días nuecos y sin promoción
    añadió el contexto a cada fila
"""
"""
Rejilla diaria completa por serie tienda-artículo 
cada serie desde su primera venta
la rejilla convierte las ventas registradas en una serie temporal completa por tienda-articulo
que es lo que necesita un modelo de previsión
"""

import numpy as np
import pandas as pd

from src import config

def construir_rejilla(ventas):
    """
    Una fila por día y serie, desde la primera venta de cada serie hasta HISTORY_END.
    """
    ventas = ventas.copy()
    ventas["date"] = ventas["date"].astype("datetime64[ns]") # igualamos los formatos

    # 1. Primera venta de cada serie
    series = (ventas.groupby(["store_nbr", "item_nbr"], as_index=False)["date"].min()
                    .rename(columns={"date": "primera_venta"}))

    # 2. Todos los días del periodo
    fechas = pd.DataFrame({"date": pd.date_range(config.DETAIL_START, config.HISTORY_END, freq="D")})

    # 3. Todas las combinaciones serie x día
    rejilla = series.merge(fechas, how="cross")

    # 4. Opción B: se descartan los días anteriores a la primera venta
    rejilla = rejilla[rejilla["date"] >= rejilla["primera_venta"]].drop(columns="primera_venta")

    # 5. Ventas reales; los días sin registro son venta 0 y sin promoción
    claves = ["date", "store_nbr", "item_nbr"]
    rejilla = rejilla.merge(ventas[claves + ["unit_sales", "onpromotion"]], on=claves, how="left")
    # conserva todas las filas de la rejilla
    # fila tiene venta registrada se añade unit_sales y onpromotion, las columnas quedan vacías y después se rellenan a 0 y false
    # es como el Left Join de de sql
    rejilla["unit_sales"] = rejilla["unit_sales"].fillna(0).astype("float32")
    rejilla["onpromotion"] = rejilla["onpromotion"].fillna(False).astype(bool)

    # 6. Variable objetivo
    # al utilizar log se reduce el peso de los días con ventas excepcionalmente altas y facilita aprendizaje dle modelo
    rejilla["y"] = np.log1p(rejilla["unit_sales"]).astype("float32")

    return rejilla.reset_index(drop=True)

# AÑADIR EL CONTEXTO A LA REJILLA
# hasta ahora cada fila sabe qué serie es, qué día es y cuánto vendió
# el modelo necesita más
def enriquecer(rejilla):
    """
    Añade a la rejilla el calendario, el petróleo y los atributos de tienda y artículo
    """
    ciudad = config.CITY.lower()
    festivos = pd.read_parquet(config.PROCESSED_DIR / f"festivos_{ciudad}.parquet")
    oil = pd.read_parquet(config.PROCESSED_DIR / "oil_diario.parquet")
    stores = pd.read_parquet(config.PROCESSED_DIR / "stores.parquet",
                             columns=["store_nbr", "type", "cluster"]) # lee solo estas columnas
    items = pd.read_parquet(config.PROCESSED_DIR / "items.parquet",
                            columns=["item_nbr", "family", "class", "perishable"])

    # Misma precisión de fecha que la rejilla para poder cruzar
    for tabla in (festivos, oil):
        tabla["date"] = tabla["date"].astype("datetime64[ns]")

    # merge encadenados, cada uno añade columnas de una tabla
    # se lee de arriba a abajo como una lista de pasos
    rejilla = (rejilla
               .merge(festivos, on="date", how="left")
               .merge(oil, on="date", how="left")
               .merge(stores.rename(columns={"type": "tipo_tienda"}), on="store_nbr", how="left")
               .merge(items, on="item_nbr", how="left"))

    # Tipos compactos para ahorrar memoria
    rejilla["tipo_tienda"] = rejilla["tipo_tienda"].astype("category")
    rejilla["family"] = rejilla["family"].astype("category")
    rejilla["cluster"] = rejilla["cluster"].astype("int8")
    rejilla["class"] = rejilla["class"].astype("int16")
    rejilla["perishable"] = rejilla["perishable"].astype("int8")
    rejilla["dcoilwtico"] = rejilla["dcoilwtico"].astype("float32")

    return rejilla

# GUARDAR GRID PARQUET
# como en todos los módulos, crearé un main() que ejecuta todo en orden y guarda el resultado
def main():
    ventas = pd.read_parquet(config.PROCESSED_DIR / f"ventas_{config.CITY.lower()}.parquet")

    rejilla = construir_rejilla(ventas)
    rejilla = enriquecer(rejilla)

    destino = config.PROCESSED_DIR / "grid.parquet"
    rejilla.to_parquet(destino, index=False)

    print(f"Rejilla guardada en {destino.name}")
    print(f"Filas: {len(rejilla):,} | Columnas: {rejilla.shape[1]}")
    print(f"Días sin venta: {100 * (rejilla['unit_sales'] == 0).mean():.1f} %") # para mostrar el num con un decimal


if __name__ == "__main__":
    main()