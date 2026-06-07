#!/usr/bin/env python
"""Evalua un checkpoint entrenado sobre el conjunto de prueba.

Ejemplo:
    uv run python scripts/evaluate.py --checkpoint checkpoints/cnn.pt
"""

from __future__ import annotations

import argparse

import torch

from mnist_dl.data import get_dataloaders
from mnist_dl.engine import evaluate_model
from mnist_dl.metrics import count_parameters, per_class_accuracy
from mnist_dl.models import build_model
from mnist_dl.utils import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalua un checkpoint en el test set de MNIST.")
    parser.add_argument("--checkpoint", required=True, help="Ruta al archivo .pt.")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    args = parser.parse_args()

    device = get_device(args.device)
    # weights_only=True: carga segura. El checkpoint solo contiene tensores y un
    # dict de configuracion con tipos primitivos (ver experiment.run_experiment).
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    model = build_model(cfg["model"])
    model.load_state_dict(ckpt["state_dict"])

    data = get_dataloaders(batch_size=cfg["training"]["batch_size"], augment=False, seed=cfg["seed"])
    out = evaluate_model(model, data.test, device)

    print(f"Modelo: {cfg['name']} | parametros: {count_parameters(model):,}")
    print(f"Test loss:     {out['loss']:.4f}")
    print(f"Test accuracy: {out['accuracy']:.4f}")
    print("Exactitud por clase:")
    for digit, acc in enumerate(per_class_accuracy(out["confusion_matrix"])):
        print(f"  digito {digit}: {acc:.4f}")


if __name__ == "__main__":
    main()
