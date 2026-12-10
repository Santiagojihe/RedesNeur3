"""Arquitecturas del módulo 2 y utilidades (embeddings congelados y Grad-CAM).

(a) RedConvolucionalDesdeCero: bloques [Conv3x3 - BatchNorm - ReLU] x k + MaxPool 2x2, luego promedio global,
    dropout y capa lineal a 5 clases.
(b) Transferencia: EfficientNet-B0 preentrenada en ImageNet-1k (Tan & Le, 2019); se reemplaza el clasificador
    por Dropout + Linear(1280, 5) y se ajusta toda la red (o solo los últimos bloques) con una tasa de aprendizaje
    menor para la base.
Referencia: regresión logística multinomial sobre los embeddings (1280-d) de la misma EfficientNet-B0 congelada.
Grad-CAM (Selvaraju et al., 2017): L = ReLU(Σ_k α_k A^k), α_k = promedio espacial de ∂y_c/∂A^k.
"""
from __future__ import annotations

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F

from modulo2_conduccion.datos_imagenes import preparar_lote_evaluacion
from utilidades_comunes.rutas_proyecto import DIRECTORIO_MODELOS_ENTRENADOS

RUTA_PESOS_PREENTRENADOS = DIRECTORIO_MODELOS_ENTRENADOS / "modulo2" / "pesos_preentrenados" / "efficientnet_b0_imagenet1k_v1.pth"
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RedConvolucionalDesdeCero(nn.Module):
    def __init__(self, numero_clases: int, canales_por_bloque: list[int], convoluciones_por_bloque: int = 2, tasa_dropout: float = 0.3):
        super().__init__()
        capas = []
        canales_entrada = 3
        for canales_salida in canales_por_bloque:
            for _ in range(convoluciones_por_bloque):
                capas += [nn.Conv2d(canales_entrada, canales_salida, kernel_size=3, padding=1, bias=False),
                          nn.BatchNorm2d(canales_salida), nn.ReLU(inplace=True)]
                canales_entrada = canales_salida
            capas.append(nn.MaxPool2d(2))
        self.extractor_caracteristicas = nn.Sequential(*capas)
        self.clasificador = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(tasa_dropout), nn.Linear(canales_entrada, numero_clases))

    def forward(self, imagenes):
        return self.clasificador(self.extractor_caracteristicas(imagenes))

    @property
    def capa_objetivo_grad_cam(self) -> nn.Module:
        return self.extractor_caracteristicas[-2]   # última ReLU antes del último MaxPool


def cargar_efficientnet_b0_preentrenada() -> nn.Module:
    modelo = torchvision.models.efficientnet_b0(weights=None)
    if RUTA_PESOS_PREENTRENADOS.exists():
        modelo.load_state_dict(torch.load(RUTA_PESOS_PREENTRENADOS, map_location="cpu"))
    else:  # primera vez: descarga y guarda una copia local para no depender de internet
        modelo = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        RUTA_PESOS_PREENTRENADOS.parent.mkdir(parents=True, exist_ok=True)
        torch.save(modelo.state_dict(), RUTA_PESOS_PREENTRENADOS)
    return modelo


class RedTransferenciaEfficientNet(nn.Module):
    def __init__(self, numero_clases: int, tasa_dropout: float = 0.3, capas_descongeladas: str = "todas", cargar_pesos: bool = True):
        super().__init__()
        base = cargar_efficientnet_b0_preentrenada() if cargar_pesos else torchvision.models.efficientnet_b0(weights=None)
        self.extractor_caracteristicas = base.features
        self.agrupamiento = base.avgpool
        self.clasificador = nn.Sequential(nn.Dropout(tasa_dropout), nn.Linear(1280, numero_clases))
        if capas_descongeladas == "ultimos_bloques":
            for indice_bloque, bloque in enumerate(self.extractor_caracteristicas):
                for parametro in bloque.parameters():
                    parametro.requires_grad = indice_bloque >= 6

    def forward(self, imagenes):
        return self.clasificador(torch.flatten(self.agrupamiento(self.extractor_caracteristicas(imagenes)), 1))

    @property
    def capa_objetivo_grad_cam(self) -> nn.Module:
        return self.extractor_caracteristicas[-1]   # Conv 1x1 + BN + SiLU final (7x7x1280)

    def grupos_de_parametros(self, tasa_aprendizaje: float, factor_tasa_base: float):
        return [
            {"params": [p for p in self.extractor_caracteristicas.parameters() if p.requires_grad], "lr": tasa_aprendizaje * factor_tasa_base},
            {"params": self.clasificador.parameters(), "lr": tasa_aprendizaje},
        ]


def construir_red_imagenes(familia: str, hiperparametros: dict, numero_clases: int, cargar_pesos: bool = True) -> nn.Module:
    if familia == "desde_cero":
        return RedConvolucionalDesdeCero(numero_clases, hiperparametros["canales_por_bloque"], hiperparametros["convoluciones_por_bloque"], hiperparametros["tasa_dropout"])
    if familia == "transferencia":
        return RedTransferenciaEfficientNet(numero_clases, hiperparametros["tasa_dropout"], hiperparametros["capas_descongeladas"], cargar_pesos)
    raise ValueError(familia)


@torch.no_grad()
def extraer_embeddings_congelados(imagenes_uint8: np.ndarray, incluir_reflejo: bool = False, tamano_lote: int = 256):
    """Embeddings L2-normalizados (n, 1280) de EfficientNet-B0 congelada (y de la imagen reflejada si se pide)."""
    base = cargar_efficientnet_b0_preentrenada()
    base.classifier = nn.Identity()
    base = base.to(DISPOSITIVO).eval()
    lista_embeddings, lista_reflejados = [], []
    for inicio in range(0, len(imagenes_uint8), tamano_lote):
        lote = preparar_lote_evaluacion(torch.from_numpy(np.ascontiguousarray(imagenes_uint8[inicio:inicio + tamano_lote])).to(DISPOSITIVO))
        lista_embeddings.append(base(lote).cpu())
        if incluir_reflejo:
            lista_reflejados.append(base(torch.flip(lote, dims=[3])).cpu())
    embeddings = F.normalize(torch.cat(lista_embeddings), dim=1).numpy()
    if incluir_reflejo:
        return embeddings, F.normalize(torch.cat(lista_reflejados), dim=1).numpy()
    return embeddings


def calcular_grad_cam(modelo: nn.Module, imagen_normalizada: torch.Tensor, indice_clase: int | None = None) -> tuple[np.ndarray, int]:
    """Mapa Grad-CAM (H, W) en [0, 1] para una imagen (1, 3, H, W)."""
    modelo.eval()
    activaciones, gradientes = {}, {}
    capa = modelo.capa_objetivo_grad_cam
    def guardar_activacion_y_su_gradiente(modulo, entrada, salida):
        activaciones["valor"] = salida
        salida.register_hook(lambda gradiente: gradientes.__setitem__("valor", gradiente))

    gancho_adelante = capa.register_forward_hook(guardar_activacion_y_su_gradiente)
    try:
        imagen_normalizada = imagen_normalizada.clone().requires_grad_(True)
        logitos = modelo(imagen_normalizada)
        indice_clase = int(logitos.argmax(1).item()) if indice_clase is None else indice_clase
        modelo.zero_grad()
        logitos[0, indice_clase].backward()
        pesos_canal = gradientes["valor"].mean(dim=(2, 3), keepdim=True)
        mapa = F.relu((pesos_canal * activaciones["valor"]).sum(dim=1, keepdim=True))
        mapa = F.interpolate(mapa, size=imagen_normalizada.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
    finally:
        gancho_adelante.remove()

    return mapa.detach().cpu().numpy(), indice_clase


def contar_parametros_entrenables(modelo: nn.Module) -> int:
    return sum(parametro.numel() for parametro in modelo.parameters() if parametro.requires_grad)
