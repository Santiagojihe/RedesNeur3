"""Fijación de semillas aleatorias para que los experimentos sean reproducibles."""
import os
import random

import numpy as np

SEMILLA_GLOBAL_POR_DEFECTO = 20262


def fijar_semilla_global(semilla: int = SEMILLA_GLOBAL_POR_DEFECTO, determinismo_estricto: bool = False) -> None:
    """Fija las semillas de random, numpy y torch (si está instalado)."""
    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch

        torch.manual_seed(semilla)
        torch.cuda.manual_seed_all(semilla)
        if determinismo_estricto:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def lista_de_semillas_independientes(numero_de_semillas: int = 30, semilla_base: int = 1000) -> list[int]:
    """Semillas documentadas para las corridas independientes: 1000, 1001, ..., 1000+n-1."""
    return [semilla_base + indice for indice in range(numero_de_semillas)]
