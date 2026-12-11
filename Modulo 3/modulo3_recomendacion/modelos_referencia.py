"""Modelos de referencia del módulo 3 (sin redes neuronales).

Cada función devuelve una matriz de puntajes (n_usuarios_evaluados x n_destinos); un puntaje mayor = se recomienda antes.
  azar           puntajes aleatorios (límite inferior: lo que se obtiene sin saber nada)
  popularidad    cuántas interacciones de entrenamiento tiene cada destino (empates: Popularity del catálogo)
  preferencias   cuántas de las preferencias declaradas del usuario coinciden con el tipo del destino (solo contenido; sirve sin historial)
  vecinos        filtrado colaborativo ítem-ítem: similitud coseno entre destinos según quién los visitó; puntaje = suma de similitudes con los destinos que el usuario ya conoce
  factorizacion  filtrado colaborativo por factorización: SVD truncada de la matriz usuario-destino, puntaje = (U Σ) Vᵀ
Los modelos colaborativos no saben qué recomendar a un usuario sin historial: sus puntajes son 0 y quedan ordenados por popularidad.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from modulo3_recomendacion.datos_recomendacion import DatosRecomendacion

PESO_DESEMPATE = 1e-6


def puntaje_popularidad(datos: DatosRecomendacion) -> np.ndarray:
    """Interacciones de entrenamiento por destino; los empates se rompen con la popularidad del catálogo (siempre por debajo de 1 interacción)."""
    conteos = np.asarray(datos.matriz_entrenamiento.sum(axis=0)).ravel()
    return conteos + 0.01 * datos.popularidad_catalogo / (np.abs(datos.popularidad_catalogo).max() + 1e-9)


def puntuaciones_azar(numero_usuarios: int, numero_destinos: int, semilla: int) -> np.ndarray:
    return np.random.default_rng(semilla).random((numero_usuarios, numero_destinos))


def puntuaciones_popularidad(datos: DatosRecomendacion, numero_usuarios: int) -> np.ndarray:
    return np.tile(puntaje_popularidad(datos), (numero_usuarios, 1))


def puntuaciones_preferencias(datos: DatosRecomendacion, usuarios: np.ndarray) -> np.ndarray:
    columnas = {n.replace("prefiere_", ""): i for i, n in enumerate(datos.nombres_caracteristicas_usuario) if n.startswith("prefiere_")}
    indice_tipo = np.array([columnas[t] for t in datos.tipo_destino])
    coincidencias = datos.caracteristicas_usuario[usuarios][:, indice_tipo]
    return coincidencias + PESO_DESEMPATE * puntaje_popularidad(datos)[None, :]


class VecinosItemItem:
    def __init__(self, datos: DatosRecomendacion, numero_vecinos: int):
        matriz = datos.matriz_entrenamiento
        normas = np.sqrt(np.asarray(matriz.multiply(matriz).sum(axis=0)).ravel()) + 1e-12
        similitud = (matriz.T @ matriz).toarray() / np.outer(normas, normas)
        np.fill_diagonal(similitud, 0.0)
        if numero_vecinos < similitud.shape[0]:  # se conservan solo los k vecinos más similares de cada destino
            umbral = -np.sort(-similitud, axis=0)[numero_vecinos - 1]
            similitud = np.where(similitud >= umbral[None, :], similitud, 0.0)
        self.similitud = sparse.csr_matrix(similitud)
        self.datos = datos
        self.numero_parametros = 0  # no tiene parámetros entrenados por gradiente

    def puntuaciones(self, usuarios: np.ndarray) -> np.ndarray:
        puntajes = (self.datos.matriz_entrenamiento[usuarios] @ self.similitud).toarray()
        return puntajes + PESO_DESEMPATE * puntaje_popularidad(self.datos)[None, :]


class FactorizacionSVD:
    def __init__(self, datos: DatosRecomendacion, numero_factores: int, semilla: int):
        matriz = datos.matriz_entrenamiento.astype(np.float64)
        numero_factores = min(numero_factores, min(matriz.shape) - 1)
        u, s, vt = svds(matriz, k=numero_factores, v0=np.random.default_rng(semilla).standard_normal(min(matriz.shape)))
        self.factores_usuario, self.factores_destino = u * s[None, :], vt
        self.datos = datos
        self.numero_parametros = int(u.size + s.size + vt.size)

    def puntuaciones(self, usuarios: np.ndarray) -> np.ndarray:
        return self.factores_usuario[usuarios] @ self.factores_destino + PESO_DESEMPATE * puntaje_popularidad(self.datos)[None, :]
