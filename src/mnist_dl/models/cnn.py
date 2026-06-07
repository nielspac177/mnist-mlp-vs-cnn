"""Red Neuronal Convolucional (CNN) — Parte B.

Arquitectura tipo LeNet moderna. Cumple los requisitos minimos del enunciado:
  - al menos dos capas convolucionales,
  - al menos una capa de pooling,
  - al menos una capa totalmente conectada,
  - salida de 10 logits.

Cada bloque convolucional es: Conv(3x3, pad=1) -> [BatchNorm] -> ReLU -> MaxPool(2).
Para una entrada 28x28, tras dos bloques con pooling el mapa espacial es 7x7.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

NUM_CLASSES = 10
IMG_SIZE = 28


class CNN(nn.Module):
    """CNN configurable para MNIST.

    Args:
        channels: Canales de salida de cada bloque convolucional (>= 2 elementos
            para satisfacer "al menos dos capas convolucionales").
        fc_hidden: Neuronas de la capa totalmente conectada intermedia.
        dropout: Dropout antes de la capa de salida (0.0 lo desactiva).
        batchnorm: Si se usa Batch Normalization tras cada convolucion.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64),
        fc_hidden: int = 128,
        dropout: float = 0.0,
        batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError("La CNN requiere al menos dos capas convolucionales.")

        conv_layers: list[nn.Module] = []
        in_channels = 1  # MNIST es escala de grises
        for out_channels in channels:
            conv_layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            )
            if batchnorm:
                conv_layers.append(nn.BatchNorm2d(out_channels))
            conv_layers.append(nn.ReLU(inplace=True))
            conv_layers.append(nn.MaxPool2d(kernel_size=2))  # reduce a la mitad
            in_channels = out_channels
        self.features = nn.Sequential(*conv_layers)

        # Tamano espacial tras len(channels) reducciones de pooling.
        spatial = IMG_SIZE // (2 ** len(channels))
        flat_dim = channels[-1] * spatial * spatial

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(fc_hidden, NUM_CLASSES),  # 10 logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
