"""Servicio de recomendación del módulo 3: usa SOLO el modelo guardado (no reentrena). Lo consume la aplicación web.

  - recomendar_usuario(id)      : usuario del conjunto de datos (si tuvo historial de entrenamiento se usa su identificador; si no, solo su contenido).
  - recomendar_perfil(...)      : usuario nuevo descrito solo por sus preferencias (identificador «desconocido» + características).
Los destinos ya visitados por el usuario no se recomiendan. Devuelve tablas de pandas listas para mostrar.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modulo3_recomendacion.comun import ARCHIVO_CONFIGURACION, DIRECTORIO_MODELOS_MODULO3, cargar_tablas_procesadas
from modulo3_recomendacion.datos_recomendacion import DatosRecomendacion, cargar_datos
from modulo3_recomendacion.recomendador_neuronal import DosTorres
from utilidades_comunes.configuracion import cargar_configuracion_yaml

TIPOS_DE_DESTINO = ["Adventure", "Beach", "City", "Historical", "Nature"]
NOMBRES_TIPO = {"Adventure": "Aventura", "Beach": "Playa", "City": "Ciudad", "Historical": "Histórico", "Nature": "Naturaleza"}
ADVERTENCIA_SENAL = ("Con este conjunto de datos (sintético) ninguna técnica supera al azar de forma distinguible: el modelo se usa para demostrar el flujo de "
                     "recomendación, no como evidencia de que acierte mejor que una selección aleatoria.")


def modo_modelo_disponible() -> str:
    return "completo" if (DIRECTORIO_MODELOS_MODULO3 / "completo" / "red_dos_torres.pt").exists() else "demostracion"


@dataclass
class ServicioRecomendacion:
    datos: DatosRecomendacion
    modelo: DosTorres
    metadatos: dict
    interacciones: pd.DataFrame
    modo: str

    # ------------------------------------------------------------------ construcción
    @classmethod
    def cargar(cls, modo: str | None = None, nombre_modelo: str = "red_dos_torres") -> "ServicioRecomendacion":
        modo = modo or modo_modelo_disponible()
        directorio = DIRECTORIO_MODELOS_MODULO3 / modo
        with open(directorio / f"{nombre_modelo}.json", encoding="utf-8") as archivo:
            metadatos = json.load(archivo)
        configuracion = cargar_configuracion_yaml(ARCHIVO_CONFIGURACION)
        configuracion["datos"]["definicion_positivo"] = metadatos.get("definicion_positivo", configuracion["datos"]["definicion_positivo"])
        datos = cargar_datos(configuracion)
        h = metadatos["hiperparametros"]
        modelo = DosTorres(datos.caracteristicas_usuario, datos.caracteristicas_destino, h["dimension_embedding"], h["capas_ocultas"], h["tasa_dropout"], h["usar_contenido"])
        modelo.load_state_dict(torch.load(directorio / f"{nombre_modelo}.pt", map_location="cpu"))
        modelo.eval()
        return cls(datos, modelo, metadatos, cargar_tablas_procesadas()["interacciones"], modo)

    # ------------------------------------------------------------------ consultas
    def usuarios_disponibles(self) -> pd.DataFrame:
        return self.datos.usuarios[["UserID", "Name", "Preferences"]]

    def historial(self, id_usuario: int) -> pd.DataFrame:
        vistos = self.interacciones[self.interacciones["UserID"] == id_usuario]["DestinationID"].unique()
        return self.datos.destinos[self.datos.destinos["DestinationID"].isin(vistos)][["DestinationID", "Name", "State", "Type"]].reset_index(drop=True)

    def _tabla(self, puntajes: np.ndarray, excluir: np.ndarray, k: int) -> pd.DataFrame:
        puntajes = puntajes.astype(np.float64).copy()
        puntajes[excluir] = -np.inf
        orden = np.argsort(-puntajes, kind="stable")[:k]
        tabla = self.datos.destinos.iloc[orden][["DestinationID", "Name", "State", "Type", "BestTimeToVisit"]].copy()
        tabla.insert(0, "rango", np.arange(1, len(orden) + 1))
        tabla["puntaje"] = puntajes[orden]
        return tabla.reset_index(drop=True)

    @torch.no_grad()
    def recomendar_usuario(self, id_usuario: int, k: int = 10) -> pd.DataFrame:
        posicion = int(np.flatnonzero(self.datos.usuarios["UserID"].to_numpy() == id_usuario)[0])
        ocultar = torch.as_tensor([not self.datos.tiene_historial[posicion]])
        vector = self.modelo.vectores_usuario(torch.as_tensor([posicion]), ocultar)
        puntajes = (vector @ self.modelo.vectores_destino().T).numpy()[0]
        vistos = self.datos.destinos["DestinationID"].isin(self.historial(id_usuario)["DestinationID"]).to_numpy()
        return self._tabla(puntajes, vistos, k)

    def caracteristicas_de_perfil(self, preferencias: list[str], genero: str, adultos: int, ninos: int) -> np.ndarray:
        usuarios = self.datos.usuarios
        preferido = [1.0 if tipo in preferencias else 0.0 for tipo in TIPOS_DE_DESTINO]
        # Mismo cálculo que datos_recomendacion.cargar_datos (desviación típica de numpy, ddof=0)
        z = lambda valor, columna: (valor - usuarios[columna].to_numpy(float).mean()) / (usuarios[columna].to_numpy(float).std() + 1e-9)
        vector = preferido + [1.0 if genero == "Male" else 0.0, z(adultos, "NumberOfAdults"), z(ninos, "NumberOfChildren")]
        return np.asarray(vector, dtype=np.float32)

    @torch.no_grad()
    def recomendar_perfil(self, preferencias: list[str], genero: str = "Female", adultos: int = 2, ninos: int = 0, k: int = 10,
                          tipos_a_excluir: list[str] | None = None) -> pd.DataFrame:
        caracteristicas = torch.as_tensor(self.caracteristicas_de_perfil(preferencias, genero, adultos, ninos))[None]
        vector = self.modelo.vectores_usuario_desde_caracteristicas(caracteristicas)
        puntajes = (vector @ self.modelo.vectores_destino().T).numpy()[0]
        excluir = np.zeros(len(puntajes), dtype=bool) if not tipos_a_excluir else np.isin(self.datos.tipo_destino, tipos_a_excluir)
        return self._tabla(puntajes, excluir, k)
