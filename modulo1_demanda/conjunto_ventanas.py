"""Ventanas de entrada/salida para pronóstico directo multi-horizonte con origen rodante.

Para una ruta r y un origen T (último día observado), cada muestra contiene:
- historial (T-L+1 ... T): pasajeros escalados, indicador de valor imputado y calendario de esos días;
- futuro (T+1 ... T+H): calendario conocido de antemano (festivos, puentes, temporadas);
- objetivo (T+1 ... T+H): pasajeros observados y máscara (0 en días faltantes, anómalos o excluidos);
- escala de la ruta en el origen = media de los últimos 364 días de 'pasajeros_para_entradas' (causal).

Todos los modelos del módulo (referencia y redes) usan exactamente estas ventanas: misma información,
mismas particiones (regla de comparación justa).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modulo1_demanda.calendario_colombia import VARIABLES_CALENDARIO_PARA_MODELOS

DIAS_PARA_ESCALA = 364


@dataclass
class ConjuntoVentanas:
    historial_pasajeros_escalados: np.ndarray      # (n, L)
    historial_indicador_imputado: np.ndarray       # (n, L)
    historial_calendario: np.ndarray               # (n, L, C)
    futuro_calendario: np.ndarray                  # (n, H, C)
    objetivo_pasajeros: np.ndarray                 # (n, H)  conteos originales (NaN si no hay dato)
    mascara_objetivo: np.ndarray                   # (n, H)  1 = cuenta en pérdida y métricas
    escala_ruta: np.ndarray                        # (n,)
    indice_ruta: np.ndarray                        # (n,)
    fecha_origen: np.ndarray                       # (n,)   datetime64
    historial_pasajeros_sin_escalar: np.ndarray    # (n, L) para modelos de referencia

    def __len__(self) -> int:
        return len(self.escala_ruta)

    @property
    def objetivo_escalado(self) -> np.ndarray:
        return np.nan_to_num(self.objetivo_pasajeros / self.escala_ruta[:, None], nan=0.0)

    def subconjunto(self, indices: np.ndarray) -> "ConjuntoVentanas":
        return ConjuntoVentanas(**{nombre: valor[indices] for nombre, valor in self.__dict__.items()})


class GeneradorVentanas:
    """Precalcula arreglos por ruta para extraer ventanas con indexación vectorizada."""

    def __init__(self, serie_diaria: pd.DataFrame, lista_identificadores_ruta: list[str]):
        self.lista_identificadores_ruta = lista_identificadores_ruta
        self.fechas = np.array(sorted(serie_diaria["fecha"].unique()), dtype="datetime64[D]")
        self.posicion_por_fecha = {fecha: posicion for posicion, fecha in enumerate(self.fechas)}
        numero_rutas, numero_dias = len(lista_identificadores_ruta), len(self.fechas)
        self.pasajeros_para_entradas = np.zeros((numero_rutas, numero_dias))
        self.pasajeros_observados = np.full((numero_rutas, numero_dias), np.nan)
        self.indicador_imputado = np.zeros((numero_rutas, numero_dias))
        self.excluir_de_la_perdida = np.ones((numero_rutas, numero_dias))
        for indice_ruta, identificador_ruta in enumerate(lista_identificadores_ruta):
            serie_ruta = serie_diaria[serie_diaria["identificador_ruta"] == identificador_ruta].sort_values("fecha")
            self.pasajeros_para_entradas[indice_ruta] = serie_ruta["pasajeros_para_entradas"].to_numpy()
            self.pasajeros_observados[indice_ruta] = serie_ruta["pasajeros_observados"].to_numpy()
            self.indicador_imputado[indice_ruta] = serie_ruta["es_valor_imputado"].to_numpy()
            self.excluir_de_la_perdida[indice_ruta] = serie_ruta["excluir_de_la_perdida"].to_numpy()
        calendario_por_fecha = serie_diaria.drop_duplicates("fecha").sort_values("fecha")
        self.calendario = calendario_por_fecha[VARIABLES_CALENDARIO_PARA_MODELOS].to_numpy(dtype=np.float32)
        # Suma acumulada para calcular la escala (media móvil de 364 días) en O(1).
        self._suma_acumulada_pasajeros = np.concatenate(
            [np.zeros((numero_rutas, 1)), np.cumsum(self.pasajeros_para_entradas, axis=1)], axis=1
        )

    def escala_en_origen(self, indice_ruta: np.ndarray, posicion_origen: np.ndarray) -> np.ndarray:
        inicio = np.maximum(posicion_origen + 1 - DIAS_PARA_ESCALA, 0)
        suma = self._suma_acumulada_pasajeros[indice_ruta, posicion_origen + 1] - self._suma_acumulada_pasajeros[indice_ruta, inicio]
        return np.maximum(suma / (posicion_origen + 1 - inicio), 1.0)

    def posiciones_de_origen(self, primer_dia_objetivo: str, ultimo_dia_objetivo: str, horizonte: int,
                             paso_dias: int, longitud_ventana_maxima: int, dias_minimos_historia: int = 0) -> np.ndarray:
        """Orígenes T con T+1 >= primer_dia_objetivo y T+H <= ultimo_dia_objetivo, generados hacia atrás desde el último."""
        posicion_primer_objetivo = int(np.searchsorted(self.fechas, np.datetime64(primer_dia_objetivo)))
        posicion_ultimo_objetivo = int(np.searchsorted(self.fechas, np.datetime64(ultimo_dia_objetivo)))
        ultimo_origen = posicion_ultimo_objetivo - horizonte
        primer_origen = max(posicion_primer_objetivo - 1, longitud_ventana_maxima - 1, dias_minimos_historia)
        return np.arange(ultimo_origen, primer_origen - 1, -paso_dias)[::-1]

    def construir(self, posiciones_origen: np.ndarray, longitud_ventana: int, horizonte: int,
                  fraccion_minima_objetivo_valido: float = 0.0, indices_rutas: list[int] | None = None) -> ConjuntoVentanas:
        indices_rutas = list(range(len(self.lista_identificadores_ruta))) if indices_rutas is None else indices_rutas
        malla_rutas, malla_origenes = np.meshgrid(indices_rutas, posiciones_origen, indexing="ij")
        indice_ruta = malla_rutas.ravel()
        posicion_origen = malla_origenes.ravel()
        desplazamientos_historial = np.arange(-longitud_ventana + 1, 1)
        desplazamientos_futuro = np.arange(1, horizonte + 1)
        posiciones_historial = posicion_origen[:, None] + desplazamientos_historial[None, :]
        posiciones_futuro = posicion_origen[:, None] + desplazamientos_futuro[None, :]

        escala = self.escala_en_origen(indice_ruta, posicion_origen)
        historial_sin_escalar = self.pasajeros_para_entradas[indice_ruta[:, None], posiciones_historial]
        objetivo = self.pasajeros_observados[indice_ruta[:, None], posiciones_futuro]
        mascara = 1.0 - self.excluir_de_la_perdida[indice_ruta[:, None], posiciones_futuro]
        mascara = mascara * ~np.isnan(objetivo)

        conjunto = ConjuntoVentanas(
            historial_pasajeros_escalados=(historial_sin_escalar / escala[:, None]).astype(np.float32),
            historial_indicador_imputado=self.indicador_imputado[indice_ruta[:, None], posiciones_historial].astype(np.float32),
            historial_calendario=self.calendario[posiciones_historial],
            futuro_calendario=self.calendario[posiciones_futuro],
            objetivo_pasajeros=objetivo,
            mascara_objetivo=mascara.astype(np.float32),
            escala_ruta=escala.astype(np.float32),
            indice_ruta=indice_ruta,
            fecha_origen=self.fechas[posicion_origen],
            historial_pasajeros_sin_escalar=historial_sin_escalar,
        )
        if fraccion_minima_objetivo_valido > 0:
            conjunto = conjunto.subconjunto(np.where(mascara.mean(axis=1) >= fraccion_minima_objetivo_valido)[0])
        return conjunto

    def ventana_para_pronostico_futuro(self, longitud_ventana: int, horizonte: int, calendario_futuro: np.ndarray) -> ConjuntoVentanas:
        """Ventana con origen en el último día disponible, para pronosticar días posteriores a los datos (aplicación web)."""
        posicion_ultimo_dia = len(self.fechas) - 1
        indices_rutas = np.arange(len(self.lista_identificadores_ruta))
        posiciones_historial = posicion_ultimo_dia + np.arange(-longitud_ventana + 1, 1)
        escala = self.escala_en_origen(indices_rutas, np.full(len(indices_rutas), posicion_ultimo_dia))
        historial_sin_escalar = self.pasajeros_para_entradas[:, posiciones_historial]
        numero_rutas = len(indices_rutas)
        return ConjuntoVentanas(
            historial_pasajeros_escalados=(historial_sin_escalar / escala[:, None]).astype(np.float32),
            historial_indicador_imputado=self.indicador_imputado[:, posiciones_historial].astype(np.float32),
            historial_calendario=np.repeat(self.calendario[posiciones_historial][None], numero_rutas, axis=0),
            futuro_calendario=np.repeat(calendario_futuro[None].astype(np.float32), numero_rutas, axis=0),
            objetivo_pasajeros=np.full((numero_rutas, horizonte), np.nan),
            mascara_objetivo=np.zeros((numero_rutas, horizonte), dtype=np.float32),
            escala_ruta=escala.astype(np.float32),
            indice_ruta=indices_rutas,
            fecha_origen=np.repeat(self.fechas[posicion_ultimo_dia], numero_rutas),
            historial_pasajeros_sin_escalar=historial_sin_escalar,
        )
