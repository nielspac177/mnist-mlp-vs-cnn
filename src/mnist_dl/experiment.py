"""Orquestacion de un experimento completo de principio a fin.

Un "experimento" = una configuracion -> entrenar -> evaluar en test ->
generar figuras y artefactos. Se reutiliza tanto desde ``scripts/train.py``
(un modelo) como desde ``scripts/run_all.py`` (todos los modelos + ablacion).
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from mnist_dl.data import get_dataloaders
from mnist_dl.engine import evaluate_model, train_model
from mnist_dl.metrics import count_parameters, per_class_accuracy
from mnist_dl.models import build_model
from mnist_dl.utils import RESULTS_DIR, get_device, set_seed, timer
from mnist_dl.viz import (
    plot_confusion_matrix,
    plot_per_class_accuracy,
    plot_sample_predictions,
    plot_training_curves,
)

FIG_DIR = RESULTS_DIR / "figures"
HIST_DIR = RESULTS_DIR / "history"


def _save_history_csv(history, path: Path) -> None:
    """Guarda el historial por epoca como CSV (auditable y graficable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h = history.to_dict()
    n = len(h["train_loss"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
        for i in range(n):
            writer.writerow(
                [i + 1, h["train_loss"][i], h["train_acc"][i], h["val_loss"][i],
                 h["val_acc"][i], h["lr"][i]]
            )


def _collect_examples(eval_out, loader, n=12, correct=True):
    """Recupera imagenes de ejemplos correctos o incorrectos desde el test set."""
    y_true = eval_out["y_true"]
    y_pred = eval_out["y_pred"]
    mask = (y_true == y_pred) if correct else (y_true != y_pred)
    idxs = mask.nonzero()[0][:n]

    # El test loader no baraja, asi que el indice global mapea al dataset subyacente.
    dataset = loader.dataset
    images = torch.stack([dataset[i][0] for i in idxs]) if len(idxs) else torch.empty(0)
    return images, y_true[idxs], y_pred[idxs]


def run_experiment(
    cfg: dict,
    device: torch.device | None = None,
    make_figures: bool = True,
    verbose: bool = True,
    checkpoint_path: str | Path | None = None,
) -> dict:
    """Ejecuta un experimento completo y devuelve un resumen serializable.

    Args:
        cfg: Configuracion ya cargada (dict con ``name``, ``model``, ``training``, ``seed``).
        device: Dispositivo; si es None se autodetecta (MPS > CUDA > CPU).
        make_figures: Si genera y guarda las figuras del experimento.
        verbose: Imprime progreso por epoca.
        checkpoint_path: Si se indica, guarda los pesos del mejor modelo en esa ruta.

    Returns:
        Diccionario con hiperparametros, metricas (val/test), conteo de parametros,
        tiempo de entrenamiento y matriz de confusion.
    """
    name = cfg["name"]
    seed = cfg.get("seed", 42)
    device = device or get_device()
    train_cfg = cfg["training"]

    set_seed(seed)
    data = get_dataloaders(
        batch_size=train_cfg["batch_size"],
        augment=train_cfg.get("augment", False),
        seed=seed,
    )

    model = build_model(cfg["model"])
    n_params = count_parameters(model)

    if verbose:
        print(f"\n=== Experimento: {name} | device={device} | params={n_params:,} ===")

    with timer() as elapsed:
        history, info = train_model(model, data.train, data.val, train_cfg, device, verbose)
    train_time = elapsed()

    test_out = evaluate_model(model, data.test, device)
    cm = test_out["confusion_matrix"]

    if verbose:
        print(
            f"  -> mejor epoca {info['best_epoch']} | val_acc={info['best_val_acc']:.4f} | "
            f"test_acc={test_out['accuracy']:.4f} | tiempo={train_time:.1f}s"
        )

    figures: dict[str, str] = {}
    if make_figures:
        figures["curves"] = str(
            plot_training_curves(history, f"Curvas de entrenamiento — {name}",
                                 FIG_DIR / f"curves_{name}.png")
        )
        figures["confusion"] = str(
            plot_confusion_matrix(cm, f"Matriz de confusion — {name} (test)",
                                  FIG_DIR / f"confusion_{name}.png")
        )
        figures["per_class"] = str(
            plot_per_class_accuracy(cm, f"Exactitud por clase — {name} (test)",
                                    FIG_DIR / f"per_class_{name}.png")
        )
        imgs_ok, t_ok, p_ok = _collect_examples(test_out, data.test, n=12, correct=True)
        imgs_bad, t_bad, p_bad = _collect_examples(test_out, data.test, n=12, correct=False)
        if len(imgs_ok):
            figures["correct"] = str(
                plot_sample_predictions(imgs_ok, t_ok, p_ok,
                                        f"Predicciones correctas — {name}",
                                        FIG_DIR / f"correct_{name}.png")
            )
        if len(imgs_bad):
            figures["incorrect"] = str(
                plot_sample_predictions(imgs_bad, t_bad, p_bad,
                                        f"Predicciones incorrectas — {name}",
                                        FIG_DIR / f"incorrect_{name}.png")
            )

    _save_history_csv(history, HIST_DIR / f"{name}.csv")

    if checkpoint_path is not None:
        ckpt_path = Path(checkpoint_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": cfg}, ckpt_path)
        if verbose:
            print(f"  -> checkpoint guardado en {ckpt_path}")

    return {
        "name": name,
        "seed": seed,
        "device": str(device),
        "hyperparameters": {"model": cfg["model"], "training": train_cfg},
        "n_params": n_params,
        "best_epoch": info["best_epoch"],
        "epochs_run": info["epochs_run"],
        "val_acc": info["best_val_acc"],
        "test_acc": test_out["accuracy"],
        "test_loss": test_out["loss"],
        "train_time_sec": train_time,
        "n_train": data.n_train,
        "n_val": data.n_val,
        "n_test": data.n_test,
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": per_class_accuracy(cm).tolist(),
        "history": history.to_dict(),
        "figures": figures,
    }
