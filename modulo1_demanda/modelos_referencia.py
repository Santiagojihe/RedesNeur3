"""Modelos de referencia del módulo 1.

1. Ingenuo estacional: ŷ(T+h) = y(T+h-7·⌈h/7⌉), es decir, repite la última semana observada.
2. Regresión de Poisson (GLM con enlace log) con rezagos y calendario: log E[y_{T+h}] = log(escala) + xᵀβ.
   Se ajusta con y/escala como objetivo y 'escala' como peso, lo que equivale a usar log(escala) como offset.
3. Suavizamiento exponencial Holt-Winters (tendencia aditiva amortiguada + estacionalidad semanal aditiva sobre
   log(1+y)), reajustado en cada origen con los últimos 2 años.

Cuantiles de los modelos de referencia: no los producen de forma nativa, así que se calibran con residuos
multiplicativos de VALIDACIÓN por banda de horizonte: q_τ = ŷ · Quantil_τ(y/ŷ | banda) (Lei et al., 2018, idea
de calibración conformal dividida).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.linear_model import PoissonRegressor

from modulo1_demanda.conjunto_ventanas import ConjuntoVentanas
from modulo1_demanda.calendario_colombia import VARIABLES_CALENDARIO_PARA_MODELOS

LIMITES_BANDAS_HORIZONTE = [(1, 7), (8, 14), (15, 30)]


# ----------------------------------------------------------------------------------------------
# 1. Ingenuo estacional
# ----------------------------------------------------------------------------------------------
def pronosticar_ingenuo_estacional(conjunto: ConjuntoVentanas, horizonte: int) -> np.ndarray:
    historial = conjunto.historial_pasajeros_sin_escalar
    longitud_ventana = historial.shape[1]
    posiciones_misma_semana = longitud_ventana - 7 + (np.arange(horizonte) % 7)
    return historial[:, posiciones_misma_semana]


# ----------------------------------------------------------------------------------------------
# 2. Regresión de Poisson con rezagos y calendario
# ----------------------------------------------------------------------------------------------
def construir_matriz_caracteristicas_lineal(conjunto: ConjuntoVentanas, horizonte: int, numero_rutas: int) -> np.ndarray:
    """Una fila por (muestra, horizonte). Rezagos en logaritmo: efecto multiplicativo bajo enlace log."""
    historial = conjunto.historial_pasajeros_escalados.astype(np.float64)
    longitud_ventana = historial.shape[1]
    numero_muestras = len(conjunto)
    indices_horizonte = np.arange(horizonte)

    def logaritmo_seguro(valores):
        return np.log(np.maximum(valores, 1e-3))

    promedio_ultimos_7_dias = logaritmo_seguro(historial[:, -7:].mean(axis=1))
    promedio_ultimos_28_dias = logaritmo_seguro(historial[:, -28:].mean(axis=1))
    ultimo_dia = logaritmo_seguro(historial[:, -1])
    posiciones_misma_semana = longitud_ventana - 7 + (indices_horizonte % 7)
    mismo_dia_semana_anterior = logaritmo_seguro(historial[:, posiciones_misma_semana])                       # (n, H)
    promedio_mismo_dia_ultimas_4_semanas = logaritmo_seguro(np.stack(
        [historial[:, posiciones_misma_semana - 7 * semana] for semana in range(4)], axis=0).mean(axis=0))   # (n, H)
    fraccion_imputada_reciente = conjunto.historial_indicador_imputado[:, -28:].mean(axis=1)

    bloques = [
        np.repeat(np.eye(numero_rutas)[conjunto.indice_ruta], horizonte, axis=0),
        np.repeat(np.stack([promedio_ultimos_7_dias, promedio_ultimos_28_dias, ultimo_dia, fraccion_imputada_reciente], axis=1), horizonte, axis=0),
        mismo_dia_semana_anterior.reshape(-1, 1),
        promedio_mismo_dia_ultimas_4_semanas.reshape(-1, 1),
        np.tile(np.stack([indices_horizonte / horizonte, (indices_horizonte < 7).astype(float)], axis=1), (numero_muestras, 1)),
        conjunto.futuro_calendario.reshape(numero_muestras * horizonte, -1),
    ]
    return np.concatenate(bloques, axis=1)


class RegresionPoissonConRezagos:
    nombre_modelo = "regresion_poisson_rezagos_calendario"

    def __init__(self, fuerza_regularizacion_l2: float = 1e-4, numero_rutas: int = 8, horizonte: int = 30):
        self.fuerza_regularizacion_l2 = fuerza_regularizacion_l2
        self.numero_rutas = numero_rutas
        self.horizonte = horizonte
        self.modelo = PoissonRegressor(alpha=fuerza_regularizacion_l2, max_iter=1000)

    def ajustar(self, conjunto_entrenamiento: ConjuntoVentanas) -> "RegresionPoissonConRezagos":
        matriz_x = construir_matriz_caracteristicas_lineal(conjunto_entrenamiento, self.horizonte, self.numero_rutas)
        objetivo_escalado = conjunto_entrenamiento.objetivo_escalado.reshape(-1)
        pesos = (conjunto_entrenamiento.mascara_objetivo * conjunto_entrenamiento.escala_ruta[:, None]).reshape(-1)
        filas_validas = pesos > 0
        self.media_x = matriz_x[filas_validas].mean(axis=0)
        self.desviacion_x = matriz_x[filas_validas].std(axis=0) + 1e-8
        self.modelo.fit((matriz_x[filas_validas] - self.media_x) / self.desviacion_x, objetivo_escalado[filas_validas],
                        sample_weight=pesos[filas_validas] / pesos[filas_validas].mean())
        return self

    def pronosticar(self, conjunto: ConjuntoVentanas) -> np.ndarray:
        matriz_x = construir_matriz_caracteristicas_lineal(conjunto, self.horizonte, self.numero_rutas)
        tasa_escalada = self.modelo.predict((matriz_x - self.media_x) / self.desviacion_x).reshape(len(conjunto), self.horizonte)
        return tasa_escalada * conjunto.escala_ruta[:, None]

    @property
    def numero_parametros(self) -> int:
        return int(self.modelo.coef_.size + 1)


# ----------------------------------------------------------------------------------------------
# 3. Suavizamiento exponencial (Holt-Winters)
# ----------------------------------------------------------------------------------------------
def pronosticar_suavizamiento_exponencial(generador_ventanas, conjunto: ConjuntoVentanas, horizonte: int,
                                          dias_de_ajuste: int = 728) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    pronosticos = np.zeros((len(conjunto), horizonte))
    for indice_muestra in range(len(conjunto)):
        indice_ruta = conjunto.indice_ruta[indice_muestra]
        posicion_origen = generador_ventanas.posicion_por_fecha[conjunto.fecha_origen[indice_muestra]]
        inicio = max(0, posicion_origen + 1 - dias_de_ajuste)
        serie_ajuste = np.log1p(generador_ventanas.pasajeros_para_entradas[indice_ruta, inicio:posicion_origen + 1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modelo = ExponentialSmoothing(serie_ajuste, trend="add", damped_trend=True, seasonal="add",
                                          seasonal_periods=7, initialization_method="estimated").fit()
        pronosticos[indice_muestra] = np.expm1(modelo.forecast(horizonte))
    return np.maximum(pronosticos, 0)


NUMERO_PARAMETROS_SUAVIZAMIENTO_EXPONENCIAL = 2 + 1 + 1 + 1 + 7  # α, β, γ, φ, nivel y tendencia iniciales + 7 estacionales (aprox.)


# ----------------------------------------------------------------------------------------------
# Calibración de cuantiles con residuos de validación
# ----------------------------------------------------------------------------------------------
class CalibradorCuantilesPorResiduos:
    def __init__(self, lista_cuantiles: list[float]):
        self.lista_cuantiles = lista_cuantiles
        self.multiplicadores_por_banda = {}

    def ajustar(self, pronostico_validacion: np.ndarray, conjunto_validacion: ConjuntoVentanas) -> "CalibradorCuantilesPorResiduos":
        cocientes = conjunto_validacion.objetivo_pasajeros / np.maximum(pronostico_validacion, 1.0)
        for indice_banda, (inicio, fin) in enumerate(LIMITES_BANDAS_HORIZONTE):
            mascara_banda = conjunto_validacion.mascara_objetivo[:, inicio - 1:fin] > 0
            cocientes_banda = cocientes[:, inicio - 1:fin][mascara_banda]
            self.multiplicadores_por_banda[indice_banda] = {tau: float(np.quantile(cocientes_banda, tau)) for tau in self.lista_cuantiles}
        return self

    def cuantiles(self, pronostico_puntual: np.ndarray) -> dict[float, np.ndarray]:
        resultado = {tau: np.zeros_like(pronostico_puntual) for tau in self.lista_cuantiles}
        for indice_banda, (inicio, fin) in enumerate(LIMITES_BANDAS_HORIZONTE):
            for tau in self.lista_cuantiles:
                resultado[tau][:, inicio - 1:fin] = pronostico_puntual[:, inicio - 1:fin] * self.multiplicadores_por_banda[indice_banda][tau]
        return resultado


def cronometrar(funcion, *argumentos, **argumentos_nombrados):
    inicio = time.perf_counter()
    resultado = funcion(*argumentos, **argumentos_nombrados)
    return resultado, time.perf_counter() - inicio
