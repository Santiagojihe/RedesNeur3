"""Recomendador neuronal de dos torres (módulo 3).

Torre de usuario : [embedding del identificador (d) ‖ características del usuario]  ->  MLP  ->  vector u ∈ R^d
Torre de destino : [embedding del identificador (d) ‖ características del destino]  ->  MLP  ->  vector v ∈ R^d
Puntaje          : s(u, i) = u · v_i        (producto punto; se recomiendan los destinos de mayor puntaje)
Características de usuario: preferencias declaradas (5), género, número de adultos y de niños. De destino: tipo, estado, mejor época, popularidad.
El identificador de usuario puede ocultarse (índice «desconocido»): así la torre aprende a recomendar solo con las preferencias, que es lo
único que se conoce de un usuario nuevo.
Pérdidas: BPR      L = -mean log σ(s_+ - s_-)                          (Rendle et al., 2009)
          BCE      L = BCE(s_+, 1) + BCE(s_-, 0)  con negativos muestreados  (He et al., 2017)
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from modulo3_recomendacion.datos_recomendacion import DatosRecomendacion


def construir_mlp(entrada: int, ocultas: list[int], salida: int, dropout: float) -> nn.Sequential:
    capas, anterior = [], entrada
    for unidades in ocultas:
        capas += [nn.Linear(anterior, unidades), nn.ReLU(), nn.Dropout(dropout)]
        anterior = unidades
    capas.append(nn.Linear(anterior, salida))
    return nn.Sequential(*capas)


class DosTorres(nn.Module):
    def __init__(self, caracteristicas_usuario: np.ndarray, caracteristicas_destino: np.ndarray, dimension: int, ocultas: list[int],
                 dropout: float, usar_contenido: bool):
        super().__init__()
        self.numero_usuarios, self.numero_destinos = len(caracteristicas_usuario), len(caracteristicas_destino)
        self.usar_contenido = usar_contenido
        self.embedding_usuario = nn.Embedding(self.numero_usuarios + 1, dimension)  # la última fila = usuario desconocido
        self.embedding_destino = nn.Embedding(self.numero_destinos, dimension)
        nn.init.normal_(self.embedding_usuario.weight, std=0.1); nn.init.normal_(self.embedding_destino.weight, std=0.1)
        with torch.no_grad():
            self.embedding_usuario.weight[-1].zero_()
        self.register_buffer("caracteristicas_usuario", torch.as_tensor(caracteristicas_usuario, dtype=torch.float32))
        self.register_buffer("caracteristicas_destino", torch.as_tensor(caracteristicas_destino, dtype=torch.float32))
        extra_usuario = caracteristicas_usuario.shape[1] if usar_contenido else 0
        extra_destino = caracteristicas_destino.shape[1] if usar_contenido else 0
        self.torre_usuario = construir_mlp(dimension + extra_usuario, ocultas, dimension, dropout)
        self.torre_destino = construir_mlp(dimension + extra_destino, ocultas, dimension, dropout)

    def vectores_usuario(self, posiciones: torch.Tensor, ocultar_id: torch.Tensor | None = None, caracteristicas: torch.Tensor | None = None) -> torch.Tensor:
        identificador = posiciones if ocultar_id is None else torch.where(ocultar_id, torch.full_like(posiciones, self.numero_usuarios), posiciones)
        entrada = self.embedding_usuario(identificador)
        if self.usar_contenido:
            entrada = torch.cat([entrada, self.caracteristicas_usuario[posiciones] if caracteristicas is None else caracteristicas], dim=-1)
        return self.torre_usuario(entrada)

    def vectores_usuario_desde_caracteristicas(self, caracteristicas: torch.Tensor) -> torch.Tensor:
        """Vector de un usuario que no está en la tabla (perfil nuevo): identificador desconocido + sus características."""
        desconocido = self.embedding_usuario.weight[-1].expand(len(caracteristicas), -1)
        entrada = torch.cat([desconocido, caracteristicas], dim=-1) if self.usar_contenido else desconocido
        return self.torre_usuario(entrada)

    def vectores_destino(self, posiciones: torch.Tensor | None = None) -> torch.Tensor:
        if posiciones is None:
            posiciones = torch.arange(self.numero_destinos, device=self.embedding_destino.weight.device)
        entrada = self.embedding_destino(posiciones)
        if self.usar_contenido:
            entrada = torch.cat([entrada, self.caracteristicas_destino[posiciones]], dim=-1)
        return self.torre_destino(entrada)


def contar_parametros_entrenables(modelo: nn.Module) -> int:
    return int(sum(p.numel() for p in modelo.parameters() if p.requires_grad))


@torch.no_grad()
def puntuar(modelo: DosTorres, datos: DatosRecomendacion, usuarios: np.ndarray) -> np.ndarray:
    """Puntajes (n_usuarios x n_destinos). Los usuarios sin historial de entrenamiento se puntúan con el identificador oculto."""
    modelo.eval()
    posiciones = torch.as_tensor(usuarios, dtype=torch.long)
    ocultar = torch.as_tensor(~datos.tiene_historial[usuarios])
    return (modelo.vectores_usuario(posiciones, ocultar) @ modelo.vectores_destino().T).numpy()
