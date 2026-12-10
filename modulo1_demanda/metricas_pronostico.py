"""Métricas de evaluación del pronóstico (solo sobre días válidos, mascara_objetivo = 1).

MASE (Hyndman & Koehler, 2006): MAE del modelo / MAE dentro de muestra del pronóstico ingenuo estacional
(rezago 7) calculado en el periodo de ENTRENAMIENTO de cada ruta.
Cobertura del cuantil τ: fracción de días con y <= q_τ (idealmente τ).
Pérdida cuantílica (pinball): ρ_τ(u) = max(τ·u, (τ-1)·u), con u = y - q_τ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDAS_DE_HORIZONTE = {"dias_1_a_7": (1, 7), "dias_8_a_14": (8, 14), "dias_15_a_30": (15, 30)}


def denominador_mase_por_ruta(pasajeros_observados_entrenamiento: np.ndarray, excluir_de_la_perdida: np.ndarray, rezago_estacional: int = 7) -> np.ndarray:
    """(rutas, dias) -> MAE del ingenuo estacional dentro de muestra, solo con pares de días válidos."""
    denominadores = []
    for valores, exclusion in zip(pasajeros_observados_entrenamiento, excluir_de_la_perdida):
        validos = (exclusion[rezago_estacional:] == 0) & (exclusion[:-rezago_estacional] == 0)
        diferencias = np.abs(valores[rezago_estacional:] - valores[:-rezago_estacional])[validos]
        denominadores.append(np.nanmean(diferencias))
    return np.array(denominadores)


def perdida_cuantilica(valores_reales: np.ndarray, cuantil_pronosticado: np.ndarray, tau: float) -> np.ndarray:
    residuo = valores_reales - cuantil_pronosticado
    return np.maximum(tau * residuo, (tau - 1) * residuo)


def tabla_errores_por_dia(nombre_modelo: str, conjunto, pronostico_puntual: np.ndarray, pronostico_cuantiles: dict[float, np.ndarray],
                          lista_identificadores_ruta: list[str]) -> pd.DataFrame:
    """Formato largo: una fila por (origen, ruta, horizonte) válido."""
    numero_muestras, horizonte = pronostico_puntual.shape
    indices_validos = np.where(conjunto.mascara_objetivo > 0)
    tabla = pd.DataFrame({
        "modelo": nombre_modelo,
        "identificador_ruta": np.array(lista_identificadores_ruta)[conjunto.indice_ruta[indices_validos[0]]],
        "fecha_origen": conjunto.fecha_origen[indices_validos[0]],
        "horizonte_dias": indices_validos[1] + 1,
        "pasajeros_reales": conjunto.objetivo_pasajeros[indices_validos],
        "pasajeros_pronosticados": pronostico_puntual[indices_validos],
    })
    tabla["fecha_objetivo"] = pd.to_datetime(tabla["fecha_origen"]) + pd.to_timedelta(tabla["horizonte_dias"], unit="D")
    for tau, valores_cuantil in pronostico_cuantiles.items():
        tabla[f"cuantil_{tau:.2f}"] = valores_cuantil[indices_validos]
    return tabla


def resumir_metricas(tabla_errores: pd.DataFrame, denominador_mase: dict[str, float], cuantil_alto: float = 0.9,
                     agrupar_por: list[str] | None = None) -> pd.DataFrame:
    agrupar_por = agrupar_por or ["modelo", "identificador_ruta"]
    tabla = tabla_errores.copy()
    tabla["error_absoluto"] = (tabla["pasajeros_reales"] - tabla["pasajeros_pronosticados"]).abs()
    tabla["error_cuadratico"] = (tabla["pasajeros_reales"] - tabla["pasajeros_pronosticados"]) ** 2
    tabla["error_absoluto_escalado"] = tabla["error_absoluto"] / tabla["identificador_ruta"].map(denominador_mase)
    columna_cuantil = f"cuantil_{cuantil_alto:.2f}"
    if columna_cuantil in tabla:
        tabla["cubierto_por_cuantil_alto"] = (tabla["pasajeros_reales"] <= tabla[columna_cuantil]).astype(float)
        tabla["perdida_cuantilica_alta"] = perdida_cuantilica(tabla["pasajeros_reales"], tabla[columna_cuantil], cuantil_alto)
        tabla["perdida_cuantilica_alta_escalada"] = tabla["perdida_cuantilica_alta"] / tabla["identificador_ruta"].map(denominador_mase)
    agregaciones = {"MAE": ("error_absoluto", "mean"), "RMSE": ("error_cuadratico", lambda x: float(np.sqrt(x.mean()))),
                    "MASE": ("error_absoluto_escalado", "mean"), "numero_dias_evaluados": ("error_absoluto", "size")}
    if columna_cuantil in tabla:
        agregaciones.update({f"cobertura_P{int(cuantil_alto * 100)}": ("cubierto_por_cuantil_alto", "mean"),
                             f"perdida_cuantilica_P{int(cuantil_alto * 100)}": ("perdida_cuantilica_alta", "mean"),
                             f"perdida_cuantilica_P{int(cuantil_alto * 100)}_escalada": ("perdida_cuantilica_alta_escalada", "mean")})
    return tabla.groupby(agrupar_por).agg(**agregaciones).reset_index()


def metricas_por_banda_de_horizonte(tabla_errores: pd.DataFrame, denominador_mase: dict[str, float], cuantil_alto: float = 0.9) -> pd.DataFrame:
    tabla = tabla_errores.copy()
    tabla["banda_horizonte"] = pd.cut(tabla["horizonte_dias"], bins=[0, 7, 14, 30], labels=list(BANDAS_DE_HORIZONTE))
    return resumir_metricas(tabla, denominador_mase, cuantil_alto, agrupar_por=["modelo", "banda_horizonte"])


def metricas_agregadas(tabla_errores: pd.DataFrame, denominador_mase: dict[str, float], cuantil_alto: float = 0.9) -> pd.DataFrame:
    """Métricas agregadas sobre todas las rutas (MASE promedia errores escalados: comparable entre rutas)."""
    return resumir_metricas(tabla_errores, denominador_mase, cuantil_alto, agrupar_por=["modelo"])
