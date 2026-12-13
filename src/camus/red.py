"""U-Net compacta adaptada de Álvarez Taboada y Cobián, TP3, src/tp3/dl/unet.py."""

import torch
import numpy as np
import cv2
from torch import nn
from torch.nn import functional as F
from . import preproceso


def bloque(entrada, salida):
    return nn.Sequential(
        nn.Conv2d(entrada, salida, 3, padding=1, bias=False),
        nn.BatchNorm2d(salida),
        nn.ReLU(inplace=True),
        nn.Conv2d(salida, salida, 3, padding=1, bias=False),
        nn.BatchNorm2d(salida),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, canales=16, skips=True):
        super().__init__()
        a, b, c, d = [canales * 2**i for i in range(4)]
        self.skips = skips
        self.bajada = nn.ModuleList([bloque(1, a), bloque(a, b), bloque(b, c)])
        self.puente = bloque(c, d)
        self.subida = nn.ModuleList(
            [nn.ConvTranspose2d(x, y, 2, stride=2) for x, y in ((d, c), (c, b), (b, a))]
        )
        # Mismo ancho y número de parámetros en la ablación. El segundo bloque
        # de canales recibe ceros cuando no hay conexiones desde el encoder.
        self.dec = nn.ModuleList([bloque(2 * y, y) for y in (c, b, a)])
        self.salida = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        niveles = []
        for capa in self.bajada:
            x = capa(x)
            niveles.append(x)
            x = F.max_pool2d(x, 2)
        x = self.puente(x)
        for subir, capa, salto in zip(self.subida, self.dec, reversed(niveles)):
            x = subir(x)
            x = capa(
                torch.cat((x, salto if self.skips else torch.zeros_like(x)), dim=1)
            )
        return self.salida(x)


def perdida(logits, y):
    p = logits.sigmoid()
    dims = (1, 2, 3)
    dice = (2 * (p * y).sum(dims) + 1) / (p.sum(dims) + y.sum(dims) + 1)
    return 0.5 * (F.binary_cross_entropy_with_logits(logits, y) + 1 - dice.mean())


def binaria(prob, umbral, mayor):
    m = prob >= umbral
    if mayor and m.any():
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            m.astype("uint8"), connectivity=8
        )
        m = labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    return m


@torch.inference_mode()
def predecir(modelo, imagen, cfg):
    e = preproceso.preparar(imagen, config=cfg["config"])
    x = torch.from_numpy(e["x"])[None, None].to(next(modelo.parameters()).device)
    p = modelo(x).sigmoid()[0, 0].cpu().numpy()
    prob = preproceso.restaurar_probabilidad(p, e["transformacion"])
    return binaria(prob, cfg["umbral"], cfg["mayor"])
