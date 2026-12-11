"""Funciones compartidas por los scripts del módulo 3: configuración, rutas y lectura de las tablas procesadas."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utilidades_comunes.configuracion import agregar_argumentos_de_configuracion, configuracion_desde_argumentos
from utilidades_comunes.rutas_proyecto import asegurar_directorio

# Todo lo del módulo 3 vive dentro de la carpeta "Modulo 3" (la raíz de este módulo).
DIRECTORIO_MODULO3 = Path(__file__).resolve().parents[1]
ARCHIVO_CONFIGURACION = DIRECTORIO_MODULO3 / "configuracion" / "modulo3_recomendacion.yaml"
DIRECTORIO_PROCESADOS_MODULO3 = DIRECTORIO_MODULO3 / "datos_procesados"
DIRECTORIO_RESULTADOS_MODULO3 = DIRECTORIO_MODULO3 / "resultados"
DIRECTORIO_FIGURAS_MODULO3 = DIRECTORIO_RESULTADOS_MODULO3 / "figuras"
DIRECTORIO_TABLAS_MODULO3 = DIRECTORIO_RESULTADOS_MODULO3 / "tablas"
DIRECTORIO_MODELOS_MODULO3 = DIRECTORIO_MODULO3 / "modelos_entrenados"
FUENTE_DATOS = "Fuente: elaboración propia con el Travel Recommendation Dataset (Mehra, Kaggle)."


def configuracion_desde_linea_de_comandos(descripcion: str) -> dict:
    analizador = argparse.ArgumentParser(description=descripcion, formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_de_configuracion(analizador, ARCHIVO_CONFIGURACION)
    return configuracion_desde_argumentos(analizador.parse_args())


def directorio_crudos(configuracion: dict) -> Path:
    return DIRECTORIO_MODULO3 / configuracion["datos"]["directorio_crudos"]


def asegurar_directorios_de_salida() -> None:
    for directorio in (DIRECTORIO_PROCESADOS_MODULO3, DIRECTORIO_FIGURAS_MODULO3, DIRECTORIO_TABLAS_MODULO3, DIRECTORIO_MODELOS_MODULO3):
        asegurar_directorio(directorio)


def cargar_tablas_procesadas() -> dict[str, pd.DataFrame]:
    """Interacciones, usuarios y destinos ya limpios (salida de preparar_datos.py)."""
    return {nombre: pd.read_csv(DIRECTORIO_PROCESADOS_MODULO3 / f"{nombre}.csv") for nombre in ("interacciones", "usuarios", "destinos")}


def cargar_particion() -> pd.DataFrame:
    """Interacciones con la columna `particion` (salida de particion.py)."""
    return pd.read_csv(DIRECTORIO_PROCESADOS_MODULO3 / "particion.csv")
