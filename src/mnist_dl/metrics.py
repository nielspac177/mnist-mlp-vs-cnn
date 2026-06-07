"""Metricas de evaluacion: exactitud, matriz de confusion y conteo de parametros."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

NUM_CLASSES = 10


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Cuenta los parametros de un modelo.

    Args:
        model: Modelo de PyTorch.
        trainable_only: Si solo se cuentan los parametros entrenables.

    Returns:
        Numero total de parametros (escalares).
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Exactitud (fraccion de aciertos) de un lote a partir de logits."""
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Calcula la matriz de confusion ``num_classes x num_classes``.

    Filas = clase verdadera, columnas = clase predicha.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[int(t), int(p)] += 1
    return cm


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    """Exactitud por clase a partir de la matriz de confusion."""
    correct = np.diag(cm)
    total = cm.sum(axis=1)
    # Evita division por cero para clases ausentes.
    return np.divide(correct, total, out=np.zeros_like(correct, dtype=float), where=total > 0)
