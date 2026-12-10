"""Entrenamiento con parada temprana, búsqueda aleatoria de hiperparámetros y predicción."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

from modulo1_demanda.conjunto_ventanas import ConjuntoVentanas
from modulo1_demanda.redes_neuronales_series import construir_red, contar_parametros_entrenables, perdida_poisson_y_cuantilica
from utilidades_comunes.semillas import fijar_semilla_global

DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def conjunto_a_tensores(conjunto: ConjuntoVentanas, longitud_ventana: int) -> dict[str, torch.Tensor]:
    """Recorta el historial a la longitud de ventana del modelo y lo pasa al dispositivo."""
    return {
        "historial_pasajeros": torch.tensor(conjunto.historial_pasajeros_escalados[:, -longitud_ventana:], device=DISPOSITIVO),
        "historial_imputado": torch.tensor(conjunto.historial_indicador_imputado[:, -longitud_ventana:], device=DISPOSITIVO),
        "historial_calendario": torch.tensor(conjunto.historial_calendario[:, -longitud_ventana:], device=DISPOSITIVO),
        "futuro_calendario": torch.tensor(conjunto.futuro_calendario, device=DISPOSITIVO),
        "indice_ruta": torch.tensor(conjunto.indice_ruta, device=DISPOSITIVO, dtype=torch.long),
        "objetivo_escalado": torch.tensor(conjunto.objetivo_escalado, device=DISPOSITIVO, dtype=torch.float32),
        "mascara": torch.tensor(conjunto.mascara_objetivo, device=DISPOSITIVO),
    }


NOMBRES_ENTRADAS = ["historial_pasajeros", "historial_imputado", "historial_calendario", "futuro_calendario", "indice_ruta"]


def construir_optimizador(nombre_optimizador: str, parametros, tasa_aprendizaje: float, decaimiento_pesos_l2: float):
    if nombre_optimizador == "adamw":
        return torch.optim.AdamW(parametros, lr=tasa_aprendizaje, weight_decay=decaimiento_pesos_l2)
    if nombre_optimizador == "adam":
        return torch.optim.Adam(parametros, lr=tasa_aprendizaje, weight_decay=decaimiento_pesos_l2)
    if nombre_optimizador == "rmsprop":
        return torch.optim.RMSprop(parametros, lr=tasa_aprendizaje, weight_decay=decaimiento_pesos_l2)
    if nombre_optimizador == "sgd_momentum":
        return torch.optim.SGD(parametros, lr=tasa_aprendizaje, momentum=0.9, nesterov=True, weight_decay=decaimiento_pesos_l2)
    raise ValueError(nombre_optimizador)


@torch.no_grad()
def evaluar_perdida(modelo, tensores, lista_cuantiles_tensor, peso_perdida_cuantilica, tamano_lote=2048) -> float:
    modelo.eval()
    suma_perdida, suma_dias = 0.0, 0.0
    numero_muestras = tensores["indice_ruta"].shape[0]
    for inicio in range(0, numero_muestras, tamano_lote):
        lote = {nombre: valor[inicio:inicio + tamano_lote] for nombre, valor in tensores.items()}
        log_tasa, cuantiles = modelo(*[lote[nombre] for nombre in NOMBRES_ENTRADAS])
        perdida, _, _ = perdida_poisson_y_cuantilica(log_tasa, cuantiles, lote["objetivo_escalado"], lote["mascara"], lista_cuantiles_tensor, peso_perdida_cuantilica)
        dias_lote = lote["mascara"].sum().item()
        suma_perdida += perdida.item() * dias_lote
        suma_dias += dias_lote
    return suma_perdida / max(suma_dias, 1.0)


def entrenar_red(familia: str, hiperparametros: dict, conjunto_entrenamiento: ConjuntoVentanas, conjunto_validacion: ConjuntoVentanas,
                 lista_cuantiles: list[float], numero_rutas: int, horizonte: int, semilla: int, mostrar_progreso: bool = False) -> dict:
    fijar_semilla_global(semilla)
    longitud_ventana = hiperparametros["longitud_ventana_rezagos_dias"]
    modelo = construir_red(familia, hiperparametros, horizonte, len(lista_cuantiles), numero_rutas).to(DISPOSITIVO)
    optimizador = construir_optimizador(hiperparametros["optimizador"], modelo.parameters(), hiperparametros["tasa_aprendizaje"], hiperparametros["decaimiento_pesos_l2"])
    tensores_entrenamiento = conjunto_a_tensores(conjunto_entrenamiento, longitud_ventana)
    tensores_validacion = conjunto_a_tensores(conjunto_validacion, longitud_ventana)
    lista_cuantiles_tensor = torch.tensor(lista_cuantiles, device=DISPOSITIVO)
    peso_cuantilico = hiperparametros["peso_perdida_cuantilica"]
    generador_permutaciones = torch.Generator(device="cpu").manual_seed(semilla)

    numero_muestras = len(conjunto_entrenamiento)
    tamano_lote = hiperparametros["tamano_lote"]
    historial_perdida_entrenamiento, historial_perdida_validacion = [], []
    mejor_perdida_validacion, mejor_epoca, epocas_sin_mejora = math.inf, 0, 0
    mejores_pesos = copy.deepcopy(modelo.state_dict())
    inicio_tiempo = time.perf_counter()

    for epoca in range(1, hiperparametros["epocas_maximas"] + 1):
        modelo.train()
        permutacion = torch.randperm(numero_muestras, generator=generador_permutaciones).to(DISPOSITIVO)
        suma_perdida_epoca, suma_dias_epoca = 0.0, 0.0
        for inicio in range(0, numero_muestras, tamano_lote):
            indices_lote = permutacion[inicio:inicio + tamano_lote]
            lote = {nombre: valor[indices_lote] for nombre, valor in tensores_entrenamiento.items()}
            log_tasa, cuantiles = modelo(*[lote[nombre] for nombre in NOMBRES_ENTRADAS])
            perdida, _, _ = perdida_poisson_y_cuantilica(log_tasa, cuantiles, lote["objetivo_escalado"], lote["mascara"], lista_cuantiles_tensor, peso_cuantilico)
            optimizador.zero_grad(set_to_none=True)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=5.0)
            optimizador.step()
            dias_lote = lote["mascara"].sum().item()
            suma_perdida_epoca += perdida.item() * dias_lote
            suma_dias_epoca += dias_lote
        perdida_validacion = evaluar_perdida(modelo, tensores_validacion, lista_cuantiles_tensor, peso_cuantilico)
        historial_perdida_entrenamiento.append(suma_perdida_epoca / max(suma_dias_epoca, 1.0))
        historial_perdida_validacion.append(perdida_validacion)
        if perdida_validacion < mejor_perdida_validacion - 1e-5:
            mejor_perdida_validacion, mejor_epoca, epocas_sin_mejora = perdida_validacion, epoca, 0
            mejores_pesos = copy.deepcopy(modelo.state_dict())
        else:
            epocas_sin_mejora += 1
        if mostrar_progreso and epoca % 10 == 0:
            print(f"    época {epoca:3d}  pérdida entrenamiento={historial_perdida_entrenamiento[-1]:.4f}  validación={perdida_validacion:.4f}")
        if epocas_sin_mejora >= hiperparametros["paciencia_parada_temprana"]:
            break

    modelo.load_state_dict(mejores_pesos)
    return {
        "modelo": modelo,
        "familia": familia,
        "hiperparametros": hiperparametros,
        "semilla": semilla,
        "mejor_perdida_validacion": mejor_perdida_validacion,
        "mejor_epoca": mejor_epoca,
        "epocas_entrenadas": len(historial_perdida_entrenamiento),
        "historial_perdida_entrenamiento": historial_perdida_entrenamiento,
        "historial_perdida_validacion": historial_perdida_validacion,
        "segundos_entrenamiento": time.perf_counter() - inicio_tiempo,
        "numero_parametros_entrenables": contar_parametros_entrenables(modelo),
    }


@torch.no_grad()
def pronosticar_con_red(modelo, conjunto: ConjuntoVentanas, longitud_ventana: int, lista_cuantiles: list[float]) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    modelo.eval()
    tensores = conjunto_a_tensores(conjunto, longitud_ventana)
    log_tasa, cuantiles = modelo(*[tensores[nombre] for nombre in NOMBRES_ENTRADAS])
    escala = conjunto.escala_ruta[:, None]
    pronostico_media = torch.exp(log_tasa).cpu().numpy() * escala
    cuantiles_numpy = cuantiles.cpu().numpy()
    pronostico_cuantiles = {tau: cuantiles_numpy[..., indice] * escala for indice, tau in enumerate(lista_cuantiles)}
    return pronostico_media, pronostico_cuantiles


# ----------------------------------------------------------------------------------------------
# Búsqueda aleatoria de hiperparámetros (Bergstra & Bengio, 2012)
# ----------------------------------------------------------------------------------------------
ESPACIO_BUSQUEDA = {
    "mlp": {
        "longitud_ventana_rezagos_dias": [28, 56, 84],
        "capas_ocultas": [[128], [256, 128], [512, 256], [256, 256, 128]],
        "funcion_activacion": ["relu", "gelu", "elu"],
        "tasa_dropout": [0.0, 0.1, 0.2, 0.3],
        "decaimiento_pesos_l2": ("log_uniforme", 1e-6, 1e-3),
        "optimizador": ["adamw", "adam", "rmsprop"],
        "tasa_aprendizaje": ("log_uniforme", 2e-4, 3e-3),
        "tamano_lote": [64, 128, 256],
    },
    "secuencial": {
        "tipo_celda_recurrente": ["lstm", "gru"],
        "longitud_ventana_rezagos_dias": [28, 56, 84],
        "unidades_ocultas_recurrentes": [32, 64, 128],
        "numero_capas_recurrentes": [1, 2],
        "capas_ocultas_cabeza": [[64], [128], [128, 64]],
        "funcion_activacion": ["relu", "gelu"],
        "tasa_dropout": [0.0, 0.1, 0.2, 0.3],
        "decaimiento_pesos_l2": ("log_uniforme", 1e-6, 1e-3),
        "optimizador": ["adamw", "adam", "rmsprop"],
        "tasa_aprendizaje": ("log_uniforme", 2e-4, 3e-3),
        "tamano_lote": [64, 128, 256],
    },
}


def muestrear_configuracion(familia: str, generador_aleatorio: np.random.Generator, configuracion_base: dict) -> dict:
    configuracion = dict(configuracion_base)
    for nombre, espacio in ESPACIO_BUSQUEDA[familia].items():
        if isinstance(espacio, tuple) and espacio[0] == "log_uniforme":
            configuracion[nombre] = float(np.exp(generador_aleatorio.uniform(np.log(espacio[1]), np.log(espacio[2]))))
        else:
            configuracion[nombre] = espacio[int(generador_aleatorio.integers(len(espacio)))]
    return configuracion
