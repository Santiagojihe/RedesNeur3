"""Entrenamiento de las redes del módulo 2 (precisión mixta en GPU, parada temprana con la pérdida de validación)."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn

from modulo2_conduccion.datos_imagenes import aumentar_lote_en_gpu, preparar_lote_evaluacion
from modulo2_conduccion.modelos_imagenes import DISPOSITIVO, construir_red_imagenes, contar_parametros_entrenables
from utilidades_comunes.semillas import fijar_semilla_global


def construir_optimizador_imagenes(modelo, hiperparametros: dict):
    tasa = hiperparametros["tasa_aprendizaje"]
    if hasattr(modelo, "grupos_de_parametros"):
        parametros = modelo.grupos_de_parametros(tasa, hiperparametros.get("factor_tasa_aprendizaje_base", 1.0))
    else:
        parametros = [{"params": modelo.parameters(), "lr": tasa}]
    nombre = hiperparametros["optimizador"]
    decaimiento = hiperparametros["decaimiento_pesos_l2"]
    if nombre == "adamw":
        return torch.optim.AdamW(parametros, lr=tasa, weight_decay=decaimiento)
    if nombre == "adam":
        return torch.optim.Adam(parametros, lr=tasa, weight_decay=decaimiento)
    if nombre == "sgd_momentum":
        return torch.optim.SGD(parametros, lr=tasa, momentum=0.9, nesterov=True, weight_decay=decaimiento)
    raise ValueError(nombre)


@torch.no_grad()
def predecir_probabilidades(modelo, imagenes_uint8_dispositivo: torch.Tensor, lado: int = 224, tamano_lote: int = 128) -> np.ndarray:
    modelo.eval()
    lista_probabilidades = []
    for inicio in range(0, imagenes_uint8_dispositivo.shape[0], tamano_lote):
        lote = preparar_lote_evaluacion(imagenes_uint8_dispositivo[inicio:inicio + tamano_lote], lado)
        with torch.autocast(device_type=DISPOSITIVO.type, dtype=torch.float16, enabled=DISPOSITIVO.type == "cuda"):
            logitos = modelo(lote)
        lista_probabilidades.append(torch.softmax(logitos.float(), dim=1).cpu())
    return torch.cat(lista_probabilidades).numpy()


@torch.no_grad()
def perdida_media(modelo, imagenes_uint8_dispositivo, etiquetas_dispositivo, lado, tamano_lote=128) -> tuple[float, float]:
    modelo.eval()
    funcion_perdida = nn.CrossEntropyLoss(reduction="sum")
    suma_perdida, aciertos = 0.0, 0
    for inicio in range(0, imagenes_uint8_dispositivo.shape[0], tamano_lote):
        lote = preparar_lote_evaluacion(imagenes_uint8_dispositivo[inicio:inicio + tamano_lote], lado)
        etiquetas = etiquetas_dispositivo[inicio:inicio + tamano_lote]
        with torch.autocast(device_type=DISPOSITIVO.type, dtype=torch.float16, enabled=DISPOSITIVO.type == "cuda"):
            logitos = modelo(lote)
        suma_perdida += funcion_perdida(logitos.float(), etiquetas).item()
        aciertos += (logitos.argmax(1) == etiquetas).sum().item()
    numero = imagenes_uint8_dispositivo.shape[0]
    return suma_perdida / numero, aciertos / numero


def entrenar_red_imagenes(familia: str, hiperparametros: dict, imagenes_entrenamiento, etiquetas_entrenamiento, imagenes_validacion, etiquetas_validacion,
                          numero_clases: int, semilla: int, lado: int = 224, mostrar_progreso: bool = False) -> dict:
    fijar_semilla_global(semilla)
    modelo = construir_red_imagenes(familia, hiperparametros, numero_clases).to(DISPOSITIVO)  # sin channels_last: con torch 2.14+cu130 en esta GPU es ~10 veces más lento (medido)
    optimizador = construir_optimizador_imagenes(modelo, hiperparametros)
    epocas_maximas = hiperparametros["epocas_maximas"]
    pasos_por_epoca = math.ceil(imagenes_entrenamiento.shape[0] / hiperparametros["tamano_lote"])
    planificador = torch.optim.lr_scheduler.OneCycleLR(optimizador, max_lr=[grupo["lr"] for grupo in optimizador.param_groups],
                                                       total_steps=epocas_maximas * pasos_por_epoca, pct_start=0.15)
    escalador = torch.amp.GradScaler(enabled=DISPOSITIVO.type == "cuda")
    funcion_perdida = nn.CrossEntropyLoss(label_smoothing=hiperparametros["suavizado_etiquetas"])
    generador = torch.Generator(device="cpu").manual_seed(semilla)

    historial = {"perdida_entrenamiento": [], "perdida_validacion": [], "exactitud_validacion": []}
    mejor_perdida, mejor_epoca, epocas_sin_mejora = math.inf, 0, 0
    mejores_pesos = copy.deepcopy(modelo.state_dict())
    inicio_tiempo = time.perf_counter()
    for epoca in range(1, epocas_maximas + 1):
        modelo.train()
        permutacion = torch.randperm(imagenes_entrenamiento.shape[0], generator=generador).to(DISPOSITIVO)
        suma_perdida, numero_vistas = 0.0, 0
        for inicio in range(0, len(permutacion), hiperparametros["tamano_lote"]):
            indices = permutacion[inicio:inicio + hiperparametros["tamano_lote"]]
            if len(indices) < 2:
                continue
            lote = aumentar_lote_en_gpu(imagenes_entrenamiento[indices], hiperparametros["aumento_datos"], generador, lado)
            with torch.autocast(device_type=DISPOSITIVO.type, dtype=torch.float16, enabled=DISPOSITIVO.type == "cuda"):
                perdida = funcion_perdida(modelo(lote), etiquetas_entrenamiento[indices])
            optimizador.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.unscale_(optimizador)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
            escalador.step(optimizador)
            escalador.update()
            if planificador.last_epoch < planificador.total_steps - 1:
                planificador.step()
            suma_perdida += perdida.item() * len(indices)
            numero_vistas += len(indices)
        perdida_validacion, exactitud_validacion = perdida_media(modelo, imagenes_validacion, etiquetas_validacion, lado)
        historial["perdida_entrenamiento"].append(suma_perdida / numero_vistas)
        historial["perdida_validacion"].append(perdida_validacion)
        historial["exactitud_validacion"].append(exactitud_validacion)
        if mostrar_progreso:
            print(f"    época {epoca:2d}  pérdida entrenamiento={suma_perdida / numero_vistas:.3f}  validación={perdida_validacion:.3f}  exactitud val={exactitud_validacion:.3f}")
        if perdida_validacion < mejor_perdida - 1e-4:
            mejor_perdida, mejor_epoca, epocas_sin_mejora = perdida_validacion, epoca, 0
            mejores_pesos = copy.deepcopy(modelo.state_dict())
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= hiperparametros["paciencia_parada_temprana"]:
                break
    modelo.load_state_dict(mejores_pesos)
    return {"modelo": modelo, "familia": familia, "hiperparametros": hiperparametros, "semilla": semilla, "mejor_epoca": mejor_epoca,
            "mejor_perdida_validacion": mejor_perdida, "historial": historial, "segundos_entrenamiento": time.perf_counter() - inicio_tiempo,
            "numero_parametros_entrenables": contar_parametros_entrenables(modelo)}


ESPACIO_BUSQUEDA_IMAGENES = {
    "desde_cero": {
        "canales_por_bloque": [[32, 64, 128, 256], [16, 32, 64, 128, 256], [32, 64, 128, 256, 256]],
        "convoluciones_por_bloque": [1, 2],
        "tasa_dropout": [0.2, 0.3, 0.5],
        "decaimiento_pesos_l2": ("log_uniforme", 1e-5, 1e-3),
        "optimizador": ["adamw", "sgd_momentum"],
        "tasa_aprendizaje": ("log_uniforme", 5e-4, 5e-3),
        "tamano_lote": [32, 64],
    },
    "transferencia": {
        "capas_descongeladas": ["todas", "ultimos_bloques"],
        "tasa_dropout": [0.2, 0.3, 0.5],
        "decaimiento_pesos_l2": ("log_uniforme", 1e-5, 1e-3),
        "optimizador": ["adamw", "adam", "sgd_momentum"],
        "tasa_aprendizaje": ("log_uniforme", 1e-4, 2e-3),
        "factor_tasa_aprendizaje_base": [0.1, 0.3, 1.0],
        "tamano_lote": [32, 64],
    },
    "aumento_datos": {
        "rotacion_maxima_grados": [0, 8, 15],
        "escala_minima_recorte": [0.6, 0.75, 0.9],
        "probabilidad_reflejo_horizontal": [0.0, 0.5],
        "intensidad_color": [0.0, 0.2, 0.4],
    },
}


def muestrear_configuracion_imagenes(familia: str, generador_aleatorio: np.random.Generator, configuracion_base: dict) -> dict:
    def muestrear(espacio):
        if isinstance(espacio, tuple) and espacio[0] == "log_uniforme":
            return float(np.exp(generador_aleatorio.uniform(np.log(espacio[1]), np.log(espacio[2]))))
        return espacio[int(generador_aleatorio.integers(len(espacio)))]

    configuracion = copy.deepcopy(configuracion_base)
    for nombre, espacio in ESPACIO_BUSQUEDA_IMAGENES[familia].items():
        configuracion[nombre] = muestrear(espacio)
    configuracion["aumento_datos"] = {nombre: muestrear(espacio) for nombre, espacio in ESPACIO_BUSQUEDA_IMAGENES["aumento_datos"].items()}
    if configuracion["optimizador"] == "sgd_momentum":
        configuracion["tasa_aprendizaje"] *= 10  # SGD requiere tasas ~10 veces mayores que Adam
    return configuracion
