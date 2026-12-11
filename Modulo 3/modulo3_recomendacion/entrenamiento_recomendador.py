"""Entrenamiento del recomendador de dos torres con muestreo de negativos y parada temprana.

Por cada interacción positiva (usuario, destino) se muestrean `negativos_por_positivo` destinos al azar entre los que el usuario NO tiene en
entrenamiento. Se elige la época con mayor NDCG@K de validación y se restauran esos pesos. Se registran por época la pérdida de entrenamiento,
la pérdida de validación (con negativos fijos) y el NDCG@K de validación.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from modulo3_recomendacion.datos_recomendacion import DatosRecomendacion
from modulo3_recomendacion.metricas_recomendacion import evaluar
from modulo3_recomendacion.recomendador_neuronal import DosTorres, contar_parametros_entrenables, puntuar


def calcular_perdida(nombre: str, puntaje_positivo: torch.Tensor, puntaje_negativo: torch.Tensor) -> torch.Tensor:
    if nombre == "bpr":
        return -F.logsigmoid(puntaje_positivo[:, None] - puntaje_negativo).mean()
    if nombre == "bce":
        return (F.binary_cross_entropy_with_logits(puntaje_positivo, torch.ones_like(puntaje_positivo))
                + F.binary_cross_entropy_with_logits(puntaje_negativo, torch.zeros_like(puntaje_negativo)))
    raise ValueError(f"Pérdida desconocida: {nombre}")


def muestrear_negativos(usuarios: torch.Tensor, cantidad: int, es_positivo: torch.Tensor, numero_destinos: int, generador: torch.Generator) -> torch.Tensor:
    negativos = torch.randint(0, numero_destinos, (len(usuarios), cantidad), generator=generador)
    for _ in range(3):  # se vuelven a sortear los que cayeron en un positivo del usuario
        invalidos = es_positivo[usuarios[:, None], negativos]
        if not invalidos.any():
            break
        negativos = torch.where(invalidos, torch.randint(0, numero_destinos, negativos.shape, generator=generador), negativos)
    return negativos


def muestrear_configuracion(generador_aleatorio: np.random.Generator, base: dict) -> dict:
    """Una configuración aleatoria del espacio de búsqueda (el resto de parámetros se hereda de `base`)."""
    configuracion = dict(base)
    configuracion.update({
        "dimension_embedding": int(generador_aleatorio.choice([8, 16, 32, 64])),
        "capas_ocultas": [[], [64], [128], [128, 64]][int(generador_aleatorio.integers(4))],
        "perdida": str(generador_aleatorio.choice(["bpr", "bce"])),
        "negativos_por_positivo": int(generador_aleatorio.choice([1, 2, 4, 8])),
        "tasa_aprendizaje": float(10 ** generador_aleatorio.uniform(np.log10(3e-4), np.log10(1e-2))),
        "decaimiento_pesos_l2": float(10 ** generador_aleatorio.uniform(-6, -2)),
        "tasa_dropout": float(generador_aleatorio.choice([0.0, 0.1, 0.3])),
        "tamano_lote": int(generador_aleatorio.choice([64, 128, 256])),
        "probabilidad_olvido_id_usuario": float(generador_aleatorio.choice([0.0, 0.2, 0.5])),
    })
    return configuracion


def entrenar_dos_torres(datos: DatosRecomendacion, hiperparametros: dict, semilla: int, k_principal: int, semilla_desempate: int,
                        epocas_maximas: int | None = None) -> dict:
    inicio = time.perf_counter()
    torch.manual_seed(semilla)
    generador = torch.Generator().manual_seed(semilla)
    modelo = DosTorres(datos.caracteristicas_usuario, datos.caracteristicas_destino, hiperparametros["dimension_embedding"], list(hiperparametros["capas_ocultas"]),
                       hiperparametros["tasa_dropout"], hiperparametros["usar_contenido"])
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=hiperparametros["tasa_aprendizaje"], weight_decay=hiperparametros["decaimiento_pesos_l2"])
    coo = datos.matriz_entrenamiento.tocoo()
    usuarios_positivos, destinos_positivos = torch.as_tensor(coo.row, dtype=torch.long), torch.as_tensor(coo.col, dtype=torch.long)
    es_positivo = torch.as_tensor(datos.matriz_entrenamiento.toarray() > 0)
    conjunto_validacion = datos.conjuntos["validacion"]
    pares_validacion = np.nonzero(conjunto_validacion.relevantes)
    usuarios_val = torch.as_tensor(conjunto_validacion.usuarios[pares_validacion[0]], dtype=torch.long)
    destinos_val = torch.as_tensor(pares_validacion[1], dtype=torch.long)
    generador_validacion = torch.Generator().manual_seed(12345)  # negativos de validación fijos: la pérdida es comparable entre épocas
    negativos_val = muestrear_negativos(usuarios_val, hiperparametros["negativos_por_positivo"], es_positivo, datos.numero_destinos, generador_validacion)

    historial, mejor_ndcg, mejor_estado, mejor_epoca, sin_mejora = [], -1.0, None, 0, 0
    epocas = epocas_maximas or hiperparametros["epocas_maximas"]
    for epoca in range(1, epocas + 1):
        modelo.train()
        orden = torch.randperm(len(usuarios_positivos), generator=generador)
        perdidas = []
        for inicio_lote in range(0, len(orden), hiperparametros["tamano_lote"]):
            lote = orden[inicio_lote:inicio_lote + hiperparametros["tamano_lote"]]
            usuarios, positivos = usuarios_positivos[lote], destinos_positivos[lote]
            negativos = muestrear_negativos(usuarios, hiperparametros["negativos_por_positivo"], es_positivo, datos.numero_destinos, generador)
            ocultar = torch.rand(len(usuarios), generator=generador) < hiperparametros["probabilidad_olvido_id_usuario"]
            vector_usuario = modelo.vectores_usuario(usuarios, ocultar)
            puntaje_positivo = (vector_usuario * modelo.vectores_destino(positivos)).sum(-1)
            puntaje_negativo = (vector_usuario[:, None, :] * modelo.vectores_destino(negativos.reshape(-1)).reshape(len(usuarios), -1, vector_usuario.shape[-1])).sum(-1)
            perdida = calcular_perdida(hiperparametros["perdida"], puntaje_positivo, puntaje_negativo)
            optimizador.zero_grad(); perdida.backward(); optimizador.step()
            perdidas.append(float(perdida.detach()))
        modelo.eval()
        with torch.no_grad():
            vector_usuario_val = modelo.vectores_usuario(usuarios_val)
            perdida_val = float(calcular_perdida(hiperparametros["perdida"], (vector_usuario_val * modelo.vectores_destino(destinos_val)).sum(-1),
                                                 (vector_usuario_val[:, None, :] * modelo.vectores_destino(negativos_val.reshape(-1)).reshape(len(usuarios_val), -1, vector_usuario_val.shape[-1])).sum(-1)))
        ndcg_val = evaluar(puntuar(modelo, datos, conjunto_validacion.usuarios), conjunto_validacion, [k_principal], semilla_desempate)["por_k"][k_principal]["ndcg"]
        historial.append({"epoca": epoca, "perdida_entrenamiento": float(np.mean(perdidas)), "perdida_validacion": perdida_val, "ndcg_validacion": ndcg_val})
        if ndcg_val > mejor_ndcg:
            mejor_ndcg, mejor_epoca, sin_mejora, mejor_estado = ndcg_val, epoca, 0, copy.deepcopy(modelo.state_dict())
        else:
            sin_mejora += 1
            if sin_mejora >= hiperparametros["paciencia_parada_temprana"]:
                break
    modelo.load_state_dict(mejor_estado)
    return {"modelo": modelo, "historial": historial, "mejor_epoca": mejor_epoca, "ndcg_validacion": mejor_ndcg,
            "segundos": time.perf_counter() - inicio, "numero_parametros_entrenables": contar_parametros_entrenables(modelo), "semilla": semilla,
            "hiperparametros": hiperparametros}
