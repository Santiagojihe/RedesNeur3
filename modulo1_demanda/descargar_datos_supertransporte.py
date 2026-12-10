"""Descarga (una sola vez) los datos de despachos y pasajeros de datos.gov.co y la tabla DIVIPOLA del DANE.

Conjunto: "Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros
por carretera" (Superintendencia de Transporte), identificador Socrata eh75-8ah6.
DIVIPOLA: "DIVIPOLA - Códigos municipios" (DANE), identificador Socrata gdxc-w37w.

La agregación se hace en el servidor con SoQL (el conjunto completo tiene ~49 millones de registros):
por ruta (origen, destino), tipo de despacho, terminal, fecha y clase de vehículo. Se conserva además el
número de registros y de despachos con cero pasajeros, para el tratamiento de anómalos.

Uso:  python -m modulo1_demanda.descargar_datos_supertransporte
El resultado queda en datos/procesados/modulo1 y se versiona en el repositorio, de modo que el resto del
pipeline NO requiere internet.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd
import requests

from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import (
    DIRECTORIO_CONFIGURACIONES,
    DIRECTORIO_DATOS_EXTERNOS,
    DIRECTORIO_DATOS_PROCESADOS,
    asegurar_directorio,
)

URL_API_DESPACHOS = "https://www.datos.gov.co/resource/eh75-8ah6.json"
URL_METADATOS_DESPACHOS = "https://www.datos.gov.co/api/views/eh75-8ah6.json"
URL_API_DIVIPOLA_DANE = "https://www.datos.gov.co/resource/gdxc-w37w.json"
TAMANO_PAGINA_SOQL = 50_000


def consultar_soql_paginado(url_api: str, parametros_soql: dict, tamano_pagina: int = TAMANO_PAGINA_SOQL) -> pd.DataFrame:
    paginas_descargadas = []
    desplazamiento = 0
    while True:
        parametros_pagina = dict(parametros_soql, **{"$limit": tamano_pagina, "$offset": desplazamiento})
        for intento in range(5):
            try:
                respuesta = requests.get(url_api, params=parametros_pagina, timeout=600)
                respuesta.raise_for_status()
                break
            except requests.RequestException as error:
                print(f"  intento {intento + 1} fallido: {error}; reintentando...")
                time.sleep(5 * (intento + 1))
        else:
            raise RuntimeError("No fue posible descargar la página de datos.")
        registros_pagina = respuesta.json()
        paginas_descargadas.append(pd.DataFrame(registros_pagina))
        print(f"  página con desplazamiento {desplazamiento}: {len(registros_pagina)} filas")
        if len(registros_pagina) < tamano_pagina:
            break
        desplazamiento += tamano_pagina
    return pd.concat(paginas_descargadas, ignore_index=True)


def construir_filtro_rutas(lista_rutas: list[dict]) -> str:
    condiciones_por_ruta = [
        f"(municipio_origen_ruta='{ruta['codigo_divipola_origen']}' AND municipio_destino_ruta='{ruta['codigo_divipola_destino']}')"
        for ruta in lista_rutas
    ]
    return " OR ".join(condiciones_por_ruta)


def descargar_despachos_agregados(lista_rutas: list[dict]) -> pd.DataFrame:
    parametros_soql = {
        "$select": (
            "municipio_origen_ruta, municipio_destino_ruta, tipo_despacho, terminal, clase_vehiculo, "
            "date_trunc_ymd(fecha_despacho) as fecha_despacho, "
            "sum(despachos) as total_despachos, sum(pasajeros) as total_pasajeros, "
            "count(*) as numero_registros, "
            "sum(case(pasajeros=0, 1, true, 0)) as registros_con_cero_pasajeros, "
            "sum(case(pasajeros=0, despachos, true, 0)) as despachos_con_cero_pasajeros, "
            "max(pasajeros) as maximo_pasajeros_en_un_registro"
        ),
        "$where": construir_filtro_rutas(lista_rutas),
        "$group": "municipio_origen_ruta, municipio_destino_ruta, tipo_despacho, terminal, clase_vehiculo, date_trunc_ymd(fecha_despacho)",
        "$order": "municipio_origen_ruta, municipio_destino_ruta, fecha_despacho",
    }
    tabla_despachos = consultar_soql_paginado(URL_API_DESPACHOS, parametros_soql)
    columnas_numericas = [
        "total_despachos", "total_pasajeros", "numero_registros",
        "registros_con_cero_pasajeros", "despachos_con_cero_pasajeros", "maximo_pasajeros_en_un_registro",
    ]
    for nombre_columna in columnas_numericas:
        tabla_despachos[nombre_columna] = pd.to_numeric(tabla_despachos[nombre_columna])
    tabla_despachos["fecha_despacho"] = pd.to_datetime(tabla_despachos["fecha_despacho"]).dt.date
    return tabla_despachos


def descargar_resumen_global_del_conjunto() -> dict:
    """Número total de registros, rango de fechas y metadatos (diccionario de variables) del conjunto completo."""
    resumen_conteo = requests.get(
        URL_API_DESPACHOS,
        params={"$select": "count(*) as numero_registros, min(fecha_despacho) as fecha_minima, max(fecha_despacho) as fecha_maxima"},
        timeout=600,
    ).json()[0]
    metadatos = requests.get(URL_METADATOS_DESPACHOS, timeout=120).json()
    diccionario_variables = [
        {"nombre_campo": columna["fieldName"], "tipo_dato": columna["dataTypeName"], "descripcion_diccionario": columna.get("description", "")}
        for columna in metadatos["columns"]
    ]
    valores_categoricos = requests.get(
        URL_API_DESPACHOS,
        params={
            "$select": "tipo_despacho, clase_vehiculo, nivel_servicio, count(*) as numero_registros",
            "$group": "tipo_despacho, clase_vehiculo, nivel_servicio",
            "$limit": 1000,
        },
        timeout=600,
    ).json()
    return {
        "nombre_conjunto": metadatos["name"],
        "descripcion_conjunto": metadatos.get("description"),
        "entidad_publicadora": metadatos.get("attribution"),
        "fecha_consulta": pd.Timestamp.now().isoformat(),
        "numero_registros_conjunto_completo": int(resumen_conteo["numero_registros"]),
        "numero_variables": len(diccionario_variables),
        "fecha_minima_conjunto": resumen_conteo["fecha_minima"],
        "fecha_maxima_conjunto": resumen_conteo["fecha_maxima"],
        "diccionario_variables": diccionario_variables,
        "valores_observados_variables_categoricas": valores_categoricos,
    }


def descargar_divipola_dane() -> pd.DataFrame:
    tabla_divipola = consultar_soql_paginado(URL_API_DIVIPOLA_DANE, {"$order": "cod_mpio"})
    return tabla_divipola.rename(
        columns={
            "cod_dpto": "codigo_departamento", "dpto": "nombre_departamento",
            "cod_mpio": "codigo_divipola_municipio", "nom_mpio": "nombre_municipio",
        }
    )


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, DIRECTORIO_CONFIGURACIONES / "modulo1_demanda.yaml")
    argumentos = analizador.parse_args()
    configuracion = configuracion_desde_argumentos(argumentos)

    directorio_salida = asegurar_directorio(DIRECTORIO_DATOS_PROCESADOS / "modulo1")
    asegurar_directorio(DIRECTORIO_DATOS_EXTERNOS)

    print("1/3 Resumen global y diccionario del conjunto...")
    resumen_global = descargar_resumen_global_del_conjunto()
    with open(directorio_salida / "resumen_conjunto_supertransporte.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen_global, archivo, ensure_ascii=False, indent=2)

    print("2/3 DIVIPOLA (DANE)...")
    descargar_divipola_dane().to_csv(DIRECTORIO_DATOS_EXTERNOS / "divipola_municipios_dane.csv", index=False, encoding="utf-8")

    print("3/3 Despachos agregados por ruta, terminal, clase de vehículo y día...")
    tabla_despachos = descargar_despachos_agregados(configuracion["datos"]["rutas_analizadas"])
    tabla_despachos.to_parquet(directorio_salida / "despachos_agregados_por_ruta_terminal_clase_dia.parquet", index=False)
    print(f"Listo: {len(tabla_despachos)} filas agregadas guardadas en {directorio_salida}")


if __name__ == "__main__":
    main()
