"""Bucles de entrenamiento y evaluacion, con early stopping e historial.

Diseñado para ser independiente de la arquitectura: recibe cualquier ``nn.Module``
y los DataLoaders, y devuelve un historial reproducible de metricas por epoca.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mnist_dl.metrics import confusion_matrix


@dataclass
class History:
    """Historial de entrenamiento, una entrada por epoca."""

    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)

    def append(self, tl, ta, vl, va, lr) -> None:
        self.train_loss.append(tl)
        self.train_acc.append(ta)
        self.val_loss.append(vl)
        self.val_acc.append(va)
        self.lr.append(lr)

    def to_dict(self) -> dict:
        return {
            "train_loss": self.train_loss,
            "train_acc": self.train_acc,
            "val_loss": self.val_loss,
            "val_acc": self.val_acc,
            "lr": self.lr,
        }


def _build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    name = cfg.get("optimizer", "adam").lower()
    lr = cfg["lr"]
    wd = cfg.get("weight_decay", 0.0)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    raise ValueError(f"Optimizer desconocido: {name!r}")


def _build_scheduler(optimizer, cfg: dict):
    name = cfg.get("scheduler", "none").lower()
    if name in ("none", ""):
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    raise ValueError(f"Scheduler desconocido: {name!r}")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Ejecuta una epoca. Si ``optimizer`` es None, opera en modo evaluacion.

    Returns:
        (loss_promedio, accuracy) ponderados por numero de muestras.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    with torch.set_grad_enabled(is_train):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_n = targets.size(0)
            total_loss += loss.item() * batch_n
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_n += batch_n

    return total_loss / total_n, total_correct / total_n


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: dict,
    device: torch.device,
    verbose: bool = True,
) -> tuple[History, dict]:
    """Entrena un modelo con early stopping sobre la exactitud de validacion.

    Args:
        model: Modelo a entrenar (ya en el dispositivo o se movera aqui).
        train_loader / val_loader: DataLoaders.
        cfg: Bloque ``training`` de la configuracion.
        device: Dispositivo de computo.
        verbose: Imprime el progreso por epoca.

    Returns:
        (history, info) donde ``info`` incluye la mejor epoca y la mejor val_acc.
        Tras entrenar, el modelo queda con los PESOS de la mejor epoca cargados.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)
    patience = cfg.get("early_stopping_patience", 5)

    history = History()
    best_val_acc = -1.0
    best_epoch = -1
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improve = 0

    for epoch in range(1, cfg["epochs"] + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device, optimizer=None)
        history.append(train_loss, train_acc, val_loss, val_acc, lr_now)

        if scheduler is not None:
            scheduler.step()

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if verbose:
            flag = " *" if improved else ""
            print(
                f"  epoca {epoch:02d}/{cfg['epochs']} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} acc={val_acc:.4f} | lr={lr_now:.2e}{flag}"
            )

        if epochs_without_improve >= patience:
            if verbose:
                print(f"  early stopping en epoca {epoch} (sin mejora en {patience} epocas)")
            break

    # Restaura los pesos de la mejor epoca para la evaluacion final.
    model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "best_val_acc": best_val_acc, "epochs_run": len(history.val_acc)}
    return history, info


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Evalua el modelo en un loader y devuelve metricas + predicciones.

    Returns:
        Diccionario con ``loss``, ``accuracy``, la ``confusion_matrix`` y los
        arrays ``y_true``, ``y_pred`` para analisis posterior.
    """
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss, total_n = 0.0, 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)
        total_loss += loss.item() * targets.size(0)
        total_n += targets.size(0)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    cm = confusion_matrix(y_true_arr, y_pred_arr)
    accuracy = float((y_true_arr == y_pred_arr).mean())

    return {
        "loss": total_loss / total_n,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
    }
