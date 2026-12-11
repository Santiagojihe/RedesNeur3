"""Métricas de recomendación top-K.

Para cada usuario evaluado se ordenan los destinos no excluidos por puntaje y se toman los K primeros. Con R = destinos relevantes
del usuario en el conjunto evaluado (la prueba tiene 1 por usuario; los usuarios nuevos pueden tener varios):
  hits_K        = |top-K ∩ R|
  Precision@K   = hits_K / K
  Recall@K      = hits_K / |R|
  NDCG@K        = DCG@K / IDCG@K,  DCG@K = Σ_{i<=K} rel_i / log2(i + 1),  IDCG@K = Σ_{i<=min(|R|,K)} 1 / log2(i + 1)
Cobertura del catálogo@K = (destinos distintos recomendados a algún usuario) / (destinos del catálogo).
Concentración (Gini@K) = coeficiente de Gini de cuántas veces se recomendó cada destino (0 = parejo, 1 = todo en un destino).
Los empates de puntaje se resuelven con un orden aleatorio fijo (semilla), para que el orden de los identificadores no favorezca a nadie.
"""
from __future__ import annotations

import numpy as np

from modulo3_recomendacion.datos_recomendacion import ConjuntoDeEvaluacion


def coeficiente_de_gini(valores: np.ndarray) -> float:
    ordenados = np.sort(valores.astype(float))
    n, total = len(ordenados), ordenados.sum()
    return float((2 * np.arange(1, n + 1) - n - 1) @ ordenados / (n * total)) if total > 0 else 0.0


def ranking_top_k(puntuaciones: np.ndarray, excluidos: np.ndarray, k_maximo: int, semilla_desempate: int) -> np.ndarray:
    """Posiciones de los k_maximo mejores destinos por usuario (n_usuarios x k_maximo), con empates al azar y los excluidos al final."""
    permutacion = np.random.default_rng(semilla_desempate).permutation(puntuaciones.shape[1])
    ajustadas = np.where(excluidos, -np.inf, puntuaciones.astype(np.float64))[:, permutacion]
    orden = np.argsort(-ajustadas, axis=1, kind="stable")[:, :k_maximo]
    return permutacion[orden]


def metricas_por_usuario(top: np.ndarray, relevantes: np.ndarray, k: int) -> dict[str, np.ndarray]:
    aciertos = np.take_along_axis(relevantes, top[:, :k], axis=1)
    numero_relevantes = relevantes.sum(axis=1)
    descuento = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (aciertos * descuento).sum(axis=1)
    idcg = np.array([descuento[: min(int(n), k)].sum() for n in numero_relevantes])
    hits = aciertos.sum(axis=1)
    return {"precision": hits / k, "recall": hits / numero_relevantes, "ndcg": dcg / idcg, "hit": (hits > 0).astype(float)}


def evaluar(puntuaciones: np.ndarray, conjunto: ConjuntoDeEvaluacion, valores_de_k: list[int], semilla_desempate: int) -> dict:
    """Métricas promedio por K, cobertura y concentración. `puntuaciones` tiene una fila por usuario de `conjunto.usuarios`."""
    k_maximo = max(valores_de_k)
    top = ranking_top_k(puntuaciones, conjunto.excluidos, k_maximo, semilla_desempate)
    resultado = {"top": top, "por_k": {}}
    numero_destinos = puntuaciones.shape[1]
    for k in valores_de_k:
        por_usuario = metricas_por_usuario(top, conjunto.relevantes, k)
        conteos = np.bincount(top[:, :k].ravel(), minlength=numero_destinos)
        resultado["por_k"][k] = {**{nombre: float(valores.mean()) for nombre, valores in por_usuario.items()},
                                 "cobertura": float((conteos > 0).sum() / numero_destinos), "gini_recomendaciones": coeficiente_de_gini(conteos),
                                 "por_usuario": por_usuario}
    return resultado


def evaluar_por_actividad(puntuaciones: np.ndarray, conjunto: ConjuntoDeEvaluacion, k: int, semilla_desempate: int, maximo_pocas: int) -> dict[str, dict]:
    """Métricas separadas para usuarios con pocas (<= maximo_pocas) y muchas interacciones de entrenamiento."""
    por_usuario = evaluar(puntuaciones, conjunto, [k], semilla_desempate)["por_k"][k]["por_usuario"]
    salida = {}
    for nombre, mascara in (("pocas_interacciones", conjunto.interacciones_entrenamiento <= maximo_pocas),
                            ("muchas_interacciones", conjunto.interacciones_entrenamiento > maximo_pocas)):
        salida[nombre] = {"usuarios": int(mascara.sum()), **{m: float(v[mascara].mean()) if mascara.any() else float("nan") for m, v in por_usuario.items()}}
    return salida
