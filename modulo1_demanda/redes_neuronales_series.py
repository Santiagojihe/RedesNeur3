"""Redes neuronales para pronóstico directo multi-horizonte (MIMO) de conteos de pasajeros.

Salida de ambas redes, para cada día h = 1..H:
  η_h                 log-tasa escalada  -> λ_h = escala · exp(η_h)   (media de una Poisson)
  q_{τ1,h} < ... < q_{τK,h}  cuantiles escalados, no cruzados por construcción:
      q_{τ1} = softplus(a_1),  q_{τk} = q_{τk-1} + softplus(a_k)

Pérdida (por día válido, sobre valores escalados y_s = y / escala):
  Poisson NLL:   λ_s - y_s · log λ_s           (= NLL de Poisson en conteos originales / escala + constante)
  Pinball:       Σ_τ max(τ·(y_s - q_τ), (τ-1)·(y_s - q_τ))
  Total:         Poisson + peso_perdida_cuantilica · Pinball
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

NUMERO_VARIABLES_CALENDARIO = 13

FUNCIONES_ACTIVACION = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "elu": nn.ELU}


def construir_perceptron(dimension_entrada: int, capas_ocultas: list[int], dimension_salida: int,
                         funcion_activacion: str, tasa_dropout: float) -> nn.Sequential:
    capas = []
    dimension_anterior = dimension_entrada
    for unidades in capas_ocultas:
        capas += [nn.Linear(dimension_anterior, unidades), FUNCIONES_ACTIVACION[funcion_activacion](), nn.Dropout(tasa_dropout)]
        dimension_anterior = unidades
    capas.append(nn.Linear(dimension_anterior, dimension_salida))
    return nn.Sequential(*capas)


def separar_media_y_cuantiles(salida_cruda: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """salida_cruda (n, H, 1+K) -> log_tasa (n, H), cuantiles crecientes (n, H, K)."""
    log_tasa_escalada = salida_cruda[..., 0].clamp(-10, 6)
    incrementos_cuantiles = F.softplus(salida_cruda[..., 1:])
    cuantiles_escalados = torch.cumsum(incrementos_cuantiles, dim=-1)
    return log_tasa_escalada, cuantiles_escalados


class PerceptronMulticapaVentanas(nn.Module):
    """MLP sobre la ventana de rezagos aplanada + calendario futuro aplanado + ruta (one-hot)."""

    def __init__(self, longitud_ventana: int, horizonte: int, numero_cuantiles: int, numero_rutas: int,
                 capas_ocultas: list[int], funcion_activacion: str = "relu", tasa_dropout: float = 0.2):
        super().__init__()
        self.horizonte = horizonte
        self.numero_cuantiles = numero_cuantiles
        self.numero_rutas = numero_rutas
        dimension_entrada = 2 * longitud_ventana + horizonte * NUMERO_VARIABLES_CALENDARIO + numero_rutas
        self.red = construir_perceptron(dimension_entrada, capas_ocultas, horizonte * (1 + numero_cuantiles), funcion_activacion, tasa_dropout)

    def forward(self, historial_pasajeros, historial_imputado, historial_calendario, futuro_calendario, indice_ruta):
        entrada = torch.cat([
            torch.log1p(historial_pasajeros), historial_imputado,
            futuro_calendario.flatten(1), F.one_hot(indice_ruta, self.numero_rutas).float(),
        ], dim=1)
        salida = self.red(entrada).view(-1, self.horizonte, 1 + self.numero_cuantiles)
        return separar_media_y_cuantiles(salida)


class RedSecuencialCodificadora(nn.Module):
    """Codificador recurrente (LSTM o GRU) sobre el historial + cabeza MLP compartida por cada día futuro.

    Paso t del codificador recibe [log(1+y_s,t), imputado_t, calendario_t].  El estado final h_T se concatena con
    el calendario del día objetivo, la posición relativa h/H y la ruta, y pasa por la cabeza para producir (1+K) salidas.
    """

    def __init__(self, horizonte: int, numero_cuantiles: int, numero_rutas: int, tipo_celda_recurrente: str = "lstm",
                 unidades_ocultas_recurrentes: int = 64, numero_capas_recurrentes: int = 1, capas_ocultas_cabeza: list[int] = (128,),
                 funcion_activacion: str = "relu", tasa_dropout: float = 0.2):
        super().__init__()
        self.horizonte = horizonte
        self.numero_cuantiles = numero_cuantiles
        self.numero_rutas = numero_rutas
        clase_celda = {"lstm": nn.LSTM, "gru": nn.GRU}[tipo_celda_recurrente]
        self.codificador = clase_celda(
            input_size=2 + NUMERO_VARIABLES_CALENDARIO, hidden_size=unidades_ocultas_recurrentes,
            num_layers=numero_capas_recurrentes, batch_first=True,
            dropout=tasa_dropout if numero_capas_recurrentes > 1 else 0.0,
        )
        dimension_entrada_cabeza = unidades_ocultas_recurrentes + NUMERO_VARIABLES_CALENDARIO + 1 + numero_rutas
        self.cabeza = construir_perceptron(dimension_entrada_cabeza, list(capas_ocultas_cabeza), 1 + numero_cuantiles, funcion_activacion, tasa_dropout)
        self.abandono_estado = nn.Dropout(tasa_dropout)

    def forward(self, historial_pasajeros, historial_imputado, historial_calendario, futuro_calendario, indice_ruta):
        entrada_secuencia = torch.cat([torch.log1p(historial_pasajeros).unsqueeze(-1), historial_imputado.unsqueeze(-1), historial_calendario], dim=-1)
        salidas_recurrentes, _ = self.codificador(entrada_secuencia)
        estado_final = self.abandono_estado(salidas_recurrentes[:, -1, :])                      # (n, U)
        numero_muestras = estado_final.shape[0]
        posicion_relativa = (torch.arange(1, self.horizonte + 1, device=estado_final.device).float() / self.horizonte)
        entrada_cabeza = torch.cat([
            estado_final.unsqueeze(1).expand(-1, self.horizonte, -1),
            futuro_calendario,
            posicion_relativa.view(1, -1, 1).expand(numero_muestras, -1, -1),
            F.one_hot(indice_ruta, self.numero_rutas).float().unsqueeze(1).expand(-1, self.horizonte, -1),
        ], dim=-1)
        return separar_media_y_cuantiles(self.cabeza(entrada_cabeza))


def perdida_poisson_y_cuantilica(log_tasa_escalada, cuantiles_escalados, objetivo_escalado, mascara, lista_cuantiles_tensor, peso_perdida_cuantilica):
    numero_dias_validos = mascara.sum().clamp_min(1.0)
    perdida_poisson = ((torch.exp(log_tasa_escalada) - objetivo_escalado * log_tasa_escalada) * mascara).sum() / numero_dias_validos
    residuo = objetivo_escalado.unsqueeze(-1) - cuantiles_escalados
    pinball = torch.maximum(lista_cuantiles_tensor * residuo, (lista_cuantiles_tensor - 1) * residuo).sum(-1)
    perdida_cuantilica = (pinball * mascara).sum() / numero_dias_validos
    return perdida_poisson + peso_perdida_cuantilica * perdida_cuantilica, perdida_poisson, perdida_cuantilica


def contar_parametros_entrenables(modelo: nn.Module) -> int:
    return sum(parametro.numel() for parametro in modelo.parameters() if parametro.requires_grad)


def construir_red(familia: str, hiperparametros: dict, horizonte: int, numero_cuantiles: int, numero_rutas: int) -> nn.Module:
    if familia == "mlp":
        return PerceptronMulticapaVentanas(
            longitud_ventana=hiperparametros["longitud_ventana_rezagos_dias"], horizonte=horizonte,
            numero_cuantiles=numero_cuantiles, numero_rutas=numero_rutas, capas_ocultas=hiperparametros["capas_ocultas"],
            funcion_activacion=hiperparametros["funcion_activacion"], tasa_dropout=hiperparametros["tasa_dropout"],
        )
    if familia == "secuencial":
        return RedSecuencialCodificadora(
            horizonte=horizonte, numero_cuantiles=numero_cuantiles, numero_rutas=numero_rutas,
            tipo_celda_recurrente=hiperparametros["tipo_celda_recurrente"],
            unidades_ocultas_recurrentes=hiperparametros["unidades_ocultas_recurrentes"],
            numero_capas_recurrentes=hiperparametros["numero_capas_recurrentes"],
            capas_ocultas_cabeza=hiperparametros["capas_ocultas_cabeza"],
            funcion_activacion=hiperparametros["funcion_activacion"], tasa_dropout=hiperparametros["tasa_dropout"],
        )
    raise ValueError(f"Familia de red desconocida: {familia}")
