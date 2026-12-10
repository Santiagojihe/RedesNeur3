"""Carga de imágenes procesadas y aumento de datos en GPU.

Aumento (solo entrenamiento), por imagen, con una transformación afín aleatoria y ajustes de color:
  - rotación θ ~ U(-θmax, θmax)
  - recorte aleatorio: escala s ~ U(√a_min, 1) del lado (a_min = fracción mínima de área) y traslación uniforme
    dentro de la imagen; el recorte se remuestrea a 224x224 (bilineal)
  - reflejo horizontal con probabilidad p (0 por defecto: el lado del volante es información de la escena)
  - brillo, contraste y saturación multiplicativos ~ U(1-c, 1+c)
Evaluación: la imagen completa de 256 px se reescala a 224 px (sin recorte, para no cortar manos ni teléfono).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F

from utilidades_comunes.rutas_proyecto import DIRECTORIO_DATOS_PROCESADOS

RUTA_INVENTARIO = DIRECTORIO_DATOS_PROCESADOS / "modulo2" / "inventario_imagenes.csv"
RUTA_PARTICION = DIRECTORIO_DATOS_PROCESADOS / "modulo2" / "particion_imagenes.csv"
RUTA_CACHE_TENSOR = DIRECTORIO_DATOS_PROCESADOS / "modulo2" / "cache_imagenes_256_uint8.npy"
MEDIA_IMAGENET = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESVIACION_IMAGENET = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cargar_inventario_legible() -> pd.DataFrame:
    inventario = pd.read_csv(RUTA_INVENTARIO)
    return inventario[inventario["es_archivo_legible"] == 1].reset_index(drop=True)


def cargar_particion() -> pd.DataFrame:
    return pd.read_csv(RUTA_PARTICION)


def cargar_tensor_imagenes(tabla_imagenes: pd.DataFrame) -> np.ndarray:
    """(n, 256, 256, 3) uint8 en el orden de la tabla. Usa una caché local (no versionada) para acelerar."""
    if RUTA_CACHE_TENSOR.exists():
        cache = np.load(RUTA_CACHE_TENSOR, mmap_mode="r")
        identificadores_cache = pd.read_csv(RUTA_CACHE_TENSOR.with_suffix(".csv"))["identificador_imagen"]
        posicion = pd.Series(np.arange(len(identificadores_cache)), index=identificadores_cache)
        if set(tabla_imagenes["identificador_imagen"]).issubset(posicion.index):
            return np.ascontiguousarray(cache[posicion.loc[tabla_imagenes["identificador_imagen"]].to_numpy()])
    inventario = cargar_inventario_legible()
    imagenes = np.stack([np.asarray(Image.open(DIRECTORIO_DATOS_PROCESADOS / ruta).convert("RGB")) for ruta in inventario["ruta_imagen_procesada"]])
    np.save(RUTA_CACHE_TENSOR, imagenes)
    inventario[["identificador_imagen"]].to_csv(RUTA_CACHE_TENSOR.with_suffix(".csv"), index=False)
    return cargar_tensor_imagenes(tabla_imagenes)


def normalizar_para_red(imagenes_float_0_1: torch.Tensor) -> torch.Tensor:
    return (imagenes_float_0_1 - MEDIA_IMAGENET.to(imagenes_float_0_1.device)) / DESVIACION_IMAGENET.to(imagenes_float_0_1.device)


def preparar_lote_evaluacion(lote_uint8: torch.Tensor, lado_salida: int = 224) -> torch.Tensor:
    """lote_uint8 (n, H, W, 3) en el dispositivo -> tensor normalizado (n, 3, lado, lado)."""
    imagenes = lote_uint8.permute(0, 3, 1, 2).float() / 255.0
    imagenes = F.interpolate(imagenes, size=(lado_salida, lado_salida), mode="bilinear", antialias=True, align_corners=False)
    return normalizar_para_red(imagenes)


def aumentar_lote_en_gpu(lote_uint8: torch.Tensor, parametros_aumento: dict, generador: torch.Generator, lado_salida: int = 224) -> torch.Tensor:
    dispositivo = lote_uint8.device
    numero_imagenes = lote_uint8.shape[0]
    imagenes = lote_uint8.permute(0, 3, 1, 2).float() / 255.0

    def uniforme(minimo, maximo):
        return torch.rand(numero_imagenes, generator=generador, device="cpu").to(dispositivo) * (maximo - minimo) + minimo

    angulo = uniforme(-1, 1) * math.radians(parametros_aumento["rotacion_maxima_grados"])
    escala = uniforme(math.sqrt(parametros_aumento["escala_minima_recorte"]), 1.0)
    traslacion_x = uniforme(-1, 1) * (1 - escala)
    traslacion_y = uniforme(-1, 1) * (1 - escala)
    signo_reflejo = torch.where(uniforme(0, 1) < parametros_aumento["probabilidad_reflejo_horizontal"], -1.0, 1.0)
    matriz_afin = torch.zeros(numero_imagenes, 2, 3, device=dispositivo)
    matriz_afin[:, 0, 0] = escala * torch.cos(angulo) * signo_reflejo
    matriz_afin[:, 0, 1] = -escala * torch.sin(angulo)
    matriz_afin[:, 1, 0] = escala * torch.sin(angulo) * signo_reflejo
    matriz_afin[:, 1, 1] = escala * torch.cos(angulo)
    matriz_afin[:, 0, 2] = traslacion_x
    matriz_afin[:, 1, 2] = traslacion_y
    rejilla = F.affine_grid(matriz_afin, (numero_imagenes, 3, lado_salida, lado_salida), align_corners=False)
    imagenes = F.grid_sample(imagenes, rejilla, mode="bilinear", padding_mode="reflection", align_corners=False)

    intensidad = parametros_aumento["intensidad_color"]
    if intensidad > 0:
        factor_brillo = uniforme(1 - intensidad, 1 + intensidad).view(-1, 1, 1, 1)
        factor_contraste = uniforme(1 - intensidad, 1 + intensidad).view(-1, 1, 1, 1)
        factor_saturacion = uniforme(1 - intensidad, 1 + intensidad).view(-1, 1, 1, 1)
        imagenes = imagenes * factor_brillo
        media_gris = imagenes.mean(dim=(1, 2, 3), keepdim=True)
        imagenes = (imagenes - media_gris) * factor_contraste + media_gris
        gris = imagenes.mean(dim=1, keepdim=True)
        imagenes = (imagenes - gris) * factor_saturacion + gris
        imagenes = imagenes.clamp(0, 1)
    return normalizar_para_red(imagenes)
