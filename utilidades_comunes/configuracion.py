"""Carga de archivos de configuración YAML con sobreescritura desde la línea de comandos.

Ejemplo de sobreescritura:  --fijar red_secuencial.tasa_aprendizaje=0.0005 --fijar operacion.ocupacion_objetivo=0.8
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml


def cargar_configuracion_yaml(ruta_archivo_configuracion: str | Path) -> dict:
    with open(ruta_archivo_configuracion, "r", encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)


def _convertir_texto_a_valor(texto_valor: str) -> Any:
    """Interpreta el texto con la sintaxis de YAML: '0.1' -> 0.1, 'true' -> True, '[1,2]' -> [1, 2]."""
    return yaml.safe_load(texto_valor)


def aplicar_sobreescrituras(configuracion: dict, lista_sobreescrituras: list[str] | None) -> dict:
    """Aplica pares 'clave.anidada=valor' sobre una copia de la configuración."""
    configuracion_resultante = copy.deepcopy(configuracion)
    for sobreescritura in lista_sobreescrituras or []:
        if "=" not in sobreescritura:
            raise ValueError(f"Sobreescritura inválida (falta '='): {sobreescritura}")
        clave_completa, texto_valor = sobreescritura.split("=", 1)
        partes_clave = clave_completa.strip().split(".")
        nodo_actual = configuracion_resultante
        for parte in partes_clave[:-1]:
            if parte not in nodo_actual:
                raise KeyError(f"La clave '{parte}' no existe en la configuración ({clave_completa}).")
            nodo_actual = nodo_actual[parte]
        if partes_clave[-1] not in nodo_actual:
            raise KeyError(f"La clave '{clave_completa}' no existe en la configuración.")
        nodo_actual[partes_clave[-1]] = _convertir_texto_a_valor(texto_valor)
    return configuracion_resultante


def agregar_argumentos_de_configuracion(analizador: argparse.ArgumentParser, ruta_configuracion_por_defecto: Path) -> None:
    analizador.add_argument(
        "--configuracion",
        default=str(ruta_configuracion_por_defecto),
        help="Ruta del archivo YAML de configuración.",
    )
    analizador.add_argument(
        "--fijar",
        action="append",
        default=[],
        metavar="CLAVE=VALOR",
        help="Sobreescribe un parámetro del YAML, p. ej. --fijar operacion.ocupacion_objetivo=0.8 (repetible).",
    )


def configuracion_desde_argumentos(argumentos: argparse.Namespace) -> dict:
    configuracion_base = cargar_configuracion_yaml(argumentos.configuracion)
    return aplicar_sobreescrituras(configuracion_base, argumentos.fijar)
