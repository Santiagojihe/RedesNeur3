"""Datos del módulo 3 en forma de matrices, listos para los modelos y la evaluación.

Índices: cada usuario y cada destino de las tablas originales recibe una posición fija (el orden de `usuarios.csv` y `destinos.csv`).
Positivos: según `datos.definicion_positivo` (toda interacción, o solo las de calificación >= calificacion_minima_positivo).
Los destinos ya vistos por el usuario en entrenamiento (y en validación, al evaluar la prueba) se excluyen de las recomendaciones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from modulo3_recomendacion.comun import cargar_particion, cargar_tablas_procesadas


@dataclass
class ConjuntoDeEvaluacion:
    nombre: str
    usuarios: np.ndarray              # posiciones de los usuarios evaluados
    relevantes: np.ndarray            # matriz booleana (n_usuarios_evaluados x n_destinos): destinos positivos de ese usuario en este conjunto
    excluidos: np.ndarray             # matriz booleana: destinos que no se pueden recomendar a ese usuario (ya vistos)
    interacciones_entrenamiento: np.ndarray  # cuántas interacciones de entrenamiento tiene cada usuario evaluado


@dataclass
class DatosRecomendacion:
    usuarios: pd.DataFrame
    destinos: pd.DataFrame
    matriz_entrenamiento: sparse.csr_matrix        # usuarios x destinos, binaria
    caracteristicas_usuario: np.ndarray            # (n_usuarios x f_u), float32
    caracteristicas_destino: np.ndarray            # (n_destinos x f_d), float32
    nombres_caracteristicas_usuario: list[str]
    nombres_caracteristicas_destino: list[str]
    tipo_destino: np.ndarray                       # nombre del tipo de cada destino
    popularidad_catalogo: np.ndarray               # variable Popularity del catálogo, estandarizada
    conjuntos: dict[str, ConjuntoDeEvaluacion]

    @property
    def numero_usuarios(self) -> int:
        return len(self.usuarios)

    @property
    def numero_destinos(self) -> int:
        return len(self.destinos)

    @property
    def tiene_historial(self) -> np.ndarray:
        return np.asarray(self.matriz_entrenamiento.sum(axis=1)).ravel() > 0


def _matriz_binaria(pares: pd.DataFrame, indice_usuario: dict, indice_destino: dict, forma: tuple[int, int]) -> np.ndarray:
    matriz = np.zeros(forma, dtype=bool)
    if len(pares):
        matriz[pares["UserID"].map(indice_usuario).to_numpy(), pares["DestinationID"].map(indice_destino).to_numpy()] = True
    return matriz


def cargar_datos(configuracion: dict) -> DatosRecomendacion:
    tablas = cargar_tablas_procesadas()
    usuarios, destinos = tablas["usuarios"].reset_index(drop=True), tablas["destinos"].reset_index(drop=True)
    particion = cargar_particion()
    if configuracion["datos"]["definicion_positivo"] == "calificacion_minima":
        particion = particion[particion["Calificacion"] >= configuracion["datos"]["calificacion_minima_positivo"]]
    indice_usuario = {u: i for i, u in enumerate(usuarios["UserID"])}
    indice_destino = {d: i for i, d in enumerate(destinos["DestinationID"])}
    forma = (len(usuarios), len(destinos))
    por_particion = {nombre: particion[particion["particion"] == nombre] for nombre in particion["particion"].unique()}
    vacia = particion.iloc[0:0]
    entrenamiento = _matriz_binaria(por_particion.get("entrenamiento", vacia), indice_usuario, indice_destino, forma)
    validacion = _matriz_binaria(por_particion.get("validacion", vacia), indice_usuario, indice_destino, forma)
    prueba = _matriz_binaria(por_particion.get("prueba", vacia), indice_usuario, indice_destino, forma)
    nuevos = _matriz_binaria(por_particion.get("prueba_usuarios_nuevos", vacia), indice_usuario, indice_destino, forma)

    conjuntos = {}
    for nombre, relevantes, excluidos in (("validacion", validacion, entrenamiento), ("prueba", prueba, entrenamiento | validacion),
                                          ("usuarios_nuevos", nuevos, np.zeros(forma, dtype=bool))):
        posiciones = np.flatnonzero(relevantes.any(axis=1))
        conjuntos[nombre] = ConjuntoDeEvaluacion(nombre, posiciones, relevantes[posiciones], excluidos[posiciones], entrenamiento[posiciones].sum(axis=1))

    # --- Variables de contenido ------------------------------------------------------------------------------------------
    columnas_preferencia = [c for c in usuarios.columns if c.startswith("prefiere_")]
    genero = (usuarios["Gender"] == "Male").astype(float).to_numpy()[:, None]
    adultos = usuarios["NumberOfAdults"].to_numpy(float)[:, None]
    ninos = usuarios["NumberOfChildren"].to_numpy(float)[:, None]
    estandarizar = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    caracteristicas_usuario = np.hstack([usuarios[columnas_preferencia].to_numpy(float), genero, estandarizar(adultos), estandarizar(ninos)]).astype(np.float32)
    nombres_usuario = columnas_preferencia + ["genero_masculino", "adultos_estandarizado", "ninos_estandarizado"]

    bloques, nombres_destino = [], []
    for columna in ("Type", "State", "BestTimeToVisit"):
        uno_a_uno = pd.get_dummies(destinos[columna], prefix=columna.lower()).astype(float)
        bloques.append(uno_a_uno.to_numpy()); nombres_destino += list(uno_a_uno.columns)
    popularidad = estandarizar(destinos["Popularity"].to_numpy(float))
    bloques.append(popularidad[:, None]); nombres_destino.append("popularidad_catalogo_estandarizada")
    caracteristicas_destino = np.hstack(bloques).astype(np.float32)

    return DatosRecomendacion(usuarios, destinos, sparse.csr_matrix(entrenamiento.astype(np.float32)), caracteristicas_usuario, caracteristicas_destino,
                              nombres_usuario, nombres_destino, destinos["Type"].to_numpy(), popularidad, conjuntos)
