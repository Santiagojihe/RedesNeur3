"""Pronóstico de los próximos H días con los modelos GUARDADOS (sin reentrenar). Lo usa la aplicación web."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from modulo1_demanda.calendario_colombia import VARIABLES_CALENDARIO_PARA_MODELOS, construir_calendario_colombia
from modulo1_demanda.conjunto_ventanas import GeneradorVentanas
from modulo1_demanda.construir_series import cargar_serie_diaria
from modulo1_demanda.entrenamiento_redes import DISPOSITIVO, pronosticar_con_red
from modulo1_demanda.redes_neuronales_series import construir_red
from utilidades_comunes.rutas_proyecto import DIRECTORIO_MODELOS_ENTRENADOS

LONGITUD_VENTANA_MAXIMA = 84
MODELOS_DISPONIBLES = ["red_secuencial_recurrente", "red_perceptron_multicapa", "regresion_poisson_rezagos_calendario"]


@lru_cache(maxsize=4)
def cargar_red_guardada(nombre_modelo: str, modo: str = "completo"):
    directorio = DIRECTORIO_MODELOS_ENTRENADOS / "modulo1" / modo
    with open(directorio / f"{nombre_modelo}.json", encoding="utf-8") as archivo:
        metadatos = json.load(archivo)
    red = construir_red(metadatos["familia"], metadatos["hiperparametros"], metadatos["horizonte"], len(metadatos["cuantiles"]), len(metadatos["rutas"]))
    red.load_state_dict(torch.load(directorio / f"{nombre_modelo}.pt", map_location=DISPOSITIVO))
    return red.to(DISPOSITIVO).eval(), metadatos


@lru_cache(maxsize=1)
def generador_con_todos_los_datos() -> tuple[GeneradorVentanas, tuple[str, ...]]:
    serie = cargar_serie_diaria()
    rutas = tuple(serie["identificador_ruta"].drop_duplicates())
    return GeneradorVentanas(serie, list(rutas)), rutas


def pronosticar_proximos_dias(nombre_modelo: str = "red_secuencial_recurrente", modo: str = "completo", horizonte: int = 30) -> pd.DataFrame:
    generador, _ = generador_con_todos_los_datos()
    fecha_inicio = pd.Timestamp(generador.fechas[-1]) + pd.Timedelta(days=1)
    fechas_futuras = pd.date_range(fecha_inicio, periods=horizonte, freq="D")
    calendario = construir_calendario_colombia(str(fecha_inicio.year - 1) + "-01-01", str(fecha_inicio.year + 1) + "-12-31").set_index("fecha")
    calendario_futuro = calendario.loc[fechas_futuras, VARIABLES_CALENDARIO_PARA_MODELOS].to_numpy(dtype=np.float32)
    ventana = generador.ventana_para_pronostico_futuro(LONGITUD_VENTANA_MAXIMA, horizonte, calendario_futuro)
    if nombre_modelo == "regresion_poisson_rezagos_calendario":
        import joblib

        modelo_lineal, calibrador = joblib.load(DIRECTORIO_MODELOS_ENTRENADOS / "modulo1" / modo / "regresion_poisson_rezagos_calendario.joblib")
        puntual = modelo_lineal.pronosticar(ventana)
        cuantiles = calibrador.cuantiles(puntual)
        rutas = generador.lista_identificadores_ruta
    else:
        red, metadatos = cargar_red_guardada(nombre_modelo, modo)
        puntual, cuantiles = pronosticar_con_red(red, ventana, metadatos["hiperparametros"]["longitud_ventana_rezagos_dias"], metadatos["cuantiles"])
        rutas = metadatos["rutas"]
    tablas = []
    for indice_ruta, identificador_ruta in enumerate(rutas):
        tabla = pd.DataFrame({"modelo": nombre_modelo, "identificador_ruta": identificador_ruta, "fecha_objetivo": fechas_futuras,
                              "horizonte_dias": np.arange(1, horizonte + 1), "pasajeros_pronosticados": puntual[indice_ruta]})
        for tau, valores in cuantiles.items():
            tabla[f"cuantil_{float(tau):.2f}"] = valores[indice_ruta]
        tablas.append(tabla)
    return pd.concat(tablas, ignore_index=True)


def historia_reciente(dias: int = 90) -> pd.DataFrame:
    serie = cargar_serie_diaria()
    return serie[serie["fecha"] > serie["fecha"].max() - pd.Timedelta(days=dias)][["fecha", "identificador_ruta", "pasajeros_observados", "es_valor_imputado"]]
