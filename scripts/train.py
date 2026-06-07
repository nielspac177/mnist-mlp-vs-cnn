#!/usr/bin/env python
"""Entrena un unico modelo a partir de un archivo de configuracion.

Ejemplos:
    uv run python scripts/train.py --config configs/mlp.yaml
    uv run python scripts/train.py --config configs/cnn_reg.yaml --device cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mnist_dl.config import load_config
from mnist_dl.experiment import run_experiment
from mnist_dl.utils import RESULTS_DIR, get_device, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena un modelo MNIST (MLP o CNN).")
    parser.add_argument("--config", required=True, help="Ruta al YAML de configuracion.")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument(
        "--no-figures", action="store_true", help="No generar figuras (solo metricas)."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(args.device)
    ckpt = Path("checkpoints") / f"{cfg['name']}.pt"

    result = run_experiment(
        cfg, device=device, make_figures=not args.no_figures, checkpoint_path=ckpt
    )

    # Guarda el resumen individual del modelo.
    out = RESULTS_DIR / f"metrics_{cfg['name']}.json"
    summary = {k: v for k, v in result.items() if k != "history"}
    save_json(summary, out)
    print(f"\nResumen guardado en {out}")
    print(f"  test_acc = {result['test_acc']:.4f} | params = {result['n_params']:,}")


if __name__ == "__main__":
    main()
