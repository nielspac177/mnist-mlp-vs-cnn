"""Modelo base: Perceptron Multicapa (MLP) — Parte A.

Recibe la imagen aplanada (28x28 = 784) y la procesa con capas totalmente
conectadas. Cumple los requisitos minimos del enunciado:
  - entrada de dimension 784,
  - al menos dos capas ocultas,
  - activaciones no lineales (ReLU),
  - salida de 10 logits.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

INPUT_DIM = 28 * 28
NUM_CLASSES = 10


class MLP(nn.Module):
    """Perceptron multicapa configurable.

    Args:
        hidden_sizes: Tamanos de las capas ocultas (>= 2 elementos).
        dropout: Probabilidad de dropout aplicada tras cada activacion
            (0.0 desactiva el dropout, como en el modelo base).
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (512, 256),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(hidden_sizes) < 2:
            raise ValueError("El MLP requiere al menos dos capas ocultas.")

        layers: list[nn.Module] = [nn.Flatten()]
        in_features = INPUT_DIM
        for hidden in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden
        layers.append(nn.Linear(in_features, NUM_CLASSES))  # 10 logits

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
