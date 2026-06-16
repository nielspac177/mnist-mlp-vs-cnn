"""Visualizaciones para el reporte: curvas de entrenamiento, matrices de confusion
y ejemplos de predicciones correctas e incorrectas.

Todas las figuras se guardan a disco (PNG, 150 dpi) con estilo limpio y paletas
seguras para daltonismo (Blues / Viridis).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin ventana, apto para ejecucion por lotes
import matplotlib.pyplot as plt
import numpy as np
import torch

from mnist_dl.data import MNIST_MEAN, MNIST_STD
from mnist_dl.engine import History
from mnist_dl.metrics import per_class_accuracy

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_training_curves(history: History, title: str, path: str | Path) -> Path:
    """Dibuja loss y accuracy de train/val frente a las epocas."""
    h = history.to_dict()
    epochs = range(1, len(h["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))

    ax_loss.plot(epochs, h["train_loss"], "o-", label="train", color="#1f77b4")
    ax_loss.plot(epochs, h["val_loss"], "s--", label="val", color="#d62728")
    ax_loss.set_xlabel("Epoca")
    ax_loss.set_ylabel("Perdida (cross-entropy)")
    ax_loss.set_title("Curva de perdida")
    ax_loss.legend()

    ax_acc.plot(epochs, h["train_acc"], "o-", label="train", color="#1f77b4")
    ax_acc.plot(epochs, h["val_acc"], "s--", label="val", color="#d62728")
    ax_acc.set_xlabel("Epoca")
    ax_acc.set_ylabel("Exactitud")
    ax_acc.set_title("Curva de exactitud")
    ax_acc.legend()

    fig.suptitle(title, fontweight="bold")
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, title: str, path: str | Path) -> Path:
    """Dibuja la matriz de confusion con anotaciones numericas."""
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n = cm.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Clase verdadera")
    ax.set_title(title, fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if val > thresh else "black",
                )
    ax.grid(False)
    return _save(fig, path)


def _denormalize(img: torch.Tensor) -> np.ndarray:
    """Revierte la normalizacion para visualizar la imagen en [0, 1]."""
    img = img.cpu() * MNIST_STD + MNIST_MEAN
    return img.squeeze().clamp(0, 1).numpy()


def plot_sample_predictions(
    images: torch.Tensor,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    path: str | Path,
    n: int = 12,
) -> Path:
    """Muestra una rejilla de ejemplos con su etiqueta real y predicha.

    El color del titulo indica acierto (verde) o error (rojo).
    """
    n = min(n, len(images))
    cols = 6
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.8 * rows))
    axes = np.array(axes).reshape(-1)

    for k in range(len(axes)):
        ax = axes[k]
        ax.axis("off")
        if k >= n:
            continue
        ax.imshow(_denormalize(images[k]), cmap="gray")
        ok = y_true[k] == y_pred[k]
        ax.set_title(
            f"real {y_true[k]} / pred {y_pred[k]}",
            color="#2ca02c" if ok else "#d62728",
            fontsize=9,
        )

    fig.suptitle(title, fontweight="bold")
    return _save(fig, path)


def plot_per_class_accuracy(cm: np.ndarray, title: str, path: str | Path) -> Path:
    """Barra de exactitud por clase (0-9)."""
    acc = per_class_accuracy(cm)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(range(len(acc)), acc, color="#4c72b0")
    ax.set_ylim(min(0.9, acc.min() - 0.02), 1.0)
    ax.set_xticks(range(len(acc)))
    ax.set_xlabel("Digito")
    ax.set_ylabel("Exactitud")
    ax.set_title(title, fontweight="bold")
    for i, v in enumerate(acc):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    return _save(fig, path)


def plot_reg_ablation(
    names: list[str],
    errors: list[int],
    path: str | Path,
) -> Path:
    """Ablacion individual de regularizacion: errores en test por configuracion.

    El primer elemento es la CNN base (gris, sin regularizacion) y el ultimo es la
    CNN con las cuatro tecnicas (verde); en medio, cada tecnica activada por separado.
    """
    n = len(names)
    colors = ["#888888"] + ["#4c72b0"] * (n - 2) + ["#55a868"]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(n), errors, color=colors[:n])
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Errores en test (de 10 000)")
    ax.set_title("Ablación individual de regularización", fontweight="bold")
    ax.set_ylim(0, max(errors) * 1.18)
    for bar, e in zip(bars, errors, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, e, str(e),
                ha="center", va="bottom", fontsize=9)
    return _save(fig, path)


def plot_model_comparison(
    names: list[str],
    test_accs: list[float],
    params: list[int],
    path: str | Path,
) -> Path:
    """Compara modelos: exactitud de test vs numero de parametros."""
    fig, (ax_acc, ax_par) = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"][: len(names)]

    ax_acc.bar(names, test_accs, color=colors)
    ax_acc.set_ylabel("Test accuracy")
    ax_acc.set_ylim(min(test_accs) - 0.02, 1.0)
    ax_acc.set_title("Exactitud en test")
    for i, v in enumerate(test_accs):
        ax_acc.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax_acc.tick_params(axis="x", rotation=15)

    ax_par.bar(names, [p / 1e6 for p in params], color=colors)
    ax_par.set_ylabel("Parametros (millones)")
    ax_par.set_title("Tamano del modelo")
    for i, p in enumerate(params):
        ax_par.text(i, p / 1e6, f"{p/1e6:.2f}M", ha="center", va="bottom", fontsize=8)
    ax_par.tick_params(axis="x", rotation=15)

    return _save(fig, path)
