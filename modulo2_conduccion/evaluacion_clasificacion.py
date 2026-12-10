"""Métricas de clasificación y análisis del umbral de alerta.

Precisión_c = VP_c / (VP_c + FP_c);  Sensibilidad_c = VP_c / (VP_c + FN_c);  F1_c = 2·P·S / (P + S);
F1 macro = promedio simple de F1_c (cada clase pesa igual, aunque esté desbalanceada).

Alerta: P(alerta | x) = Σ_{c ∈ clases con alerta} p_c(x). Se dispara si P(alerta | x) >= umbral.
Por cada 1.000 imágenes:  falsas alarmas = 1000·#{sin alerta real y P >= u}/N,
                          distracciones no detectadas = 1000·#{con alerta real y P < u}/N.
Costo relativo = falsas_alarmas + k · no_detectadas, con k = costo(no detectada) / costo(falsa alarma).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def metricas_clasificacion(etiquetas_reales: np.ndarray, probabilidades: np.ndarray, clases: list[str]) -> dict:
    predicciones = probabilidades.argmax(1)
    precision, sensibilidad, f1_por_clase, soporte = precision_recall_fscore_support(etiquetas_reales, predicciones, labels=range(len(clases)), zero_division=0)
    return {
        "exactitud": float(accuracy_score(etiquetas_reales, predicciones)),
        "f1_macro": float(f1_score(etiquetas_reales, predicciones, average="macro")),
        "por_clase": [{"clase": clase, "precision": float(precision[i]), "sensibilidad": float(sensibilidad[i]), "f1": float(f1_por_clase[i]), "soporte": int(soporte[i])}
                      for i, clase in enumerate(clases)],
        "matriz_confusion": confusion_matrix(etiquetas_reales, predicciones, labels=range(len(clases))),
    }


def probabilidad_de_alerta(probabilidades: np.ndarray, clases: list[str], clases_sin_alerta: list[str]) -> np.ndarray:
    indices_con_alerta = [indice for indice, clase in enumerate(clases) if clase not in clases_sin_alerta]
    return probabilidades[:, indices_con_alerta].sum(axis=1)


def analisis_de_alertas(etiquetas_reales: np.ndarray, probabilidades: np.ndarray, clases: list[str], configuracion_alertas: dict) -> tuple[pd.DataFrame, dict]:
    probabilidad_alerta = probabilidad_de_alerta(probabilidades, clases, configuracion_alertas["clases_sin_alerta"])
    indices_con_alerta = [indice for indice, clase in enumerate(clases) if clase not in configuracion_alertas["clases_sin_alerta"]]
    es_alerta_real = np.isin(etiquetas_reales, indices_con_alerta)
    numero_imagenes = len(etiquetas_reales)
    costo_relativo = configuracion_alertas["costo_relativo_distraccion_no_detectada"]
    filas = []
    umbrales = sorted(set(configuracion_alertas["umbrales_evaluados"]) | {configuracion_alertas["umbral_probabilidad_alerta"]})
    for umbral in umbrales:
        alerta_disparada = probabilidad_alerta >= umbral
        falsas_alarmas = int((alerta_disparada & ~es_alerta_real).sum())
        no_detectadas = int((~alerta_disparada & es_alerta_real).sum())
        filas.append({
            "umbral": umbral,
            "falsas_alarmas_por_1000_imagenes": 1000 * falsas_alarmas / numero_imagenes,
            "distracciones_no_detectadas_por_1000_imagenes": 1000 * no_detectadas / numero_imagenes,
            "sensibilidad_alerta": float(alerta_disparada[es_alerta_real].mean()),
            "especificidad_alerta": float((~alerta_disparada[~es_alerta_real]).mean()),
            "precision_alerta": float(es_alerta_real[alerta_disparada].mean()) if alerta_disparada.any() else float("nan"),
            "costo_relativo_por_1000_imagenes": 1000 * (falsas_alarmas + costo_relativo * no_detectadas) / numero_imagenes,
        })
    tabla = pd.DataFrame(filas)
    fila_minimo_costo = tabla.loc[tabla["costo_relativo_por_1000_imagenes"].idxmin()]
    return tabla, {"umbral_de_minimo_costo": float(fila_minimo_costo["umbral"]), "costo_relativo_distraccion_no_detectada": costo_relativo,
                   "falsas_alarmas_por_1000": float(fila_minimo_costo["falsas_alarmas_por_1000_imagenes"]),
                   "no_detectadas_por_1000": float(fila_minimo_costo["distracciones_no_detectadas_por_1000_imagenes"])}
