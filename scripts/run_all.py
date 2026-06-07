#!/usr/bin/env python
"""Reproduce TODOS los experimentos de la tarea de principio a fin.

Flujo (autoresearch):
  1. Entrena los tres modelos principales: MLP, CNN y CNN+Regularizacion.
  2. Ejecuta una ablacion acotada del ANCHO del MLP (256 / 512 / 1024 neuronas
     en la primera capa oculta) para sustentar el analisis "como afecta el
     numero de neuronas por capa".
  3. Agrega todo en results/metrics.json y genera la figura de comparacion y la
     tabla comparativa en LaTeX (results/tables/comparison.tex).

Uso:
    uv run python scripts/run_all.py                 # todo
    uv run python scripts/run_all.py --quick         # 2 epocas (humo)
    uv run python scripts/run_all.py --skip-ablation # solo los 3 modelos
"""

from __future__ import annotations

import argparse
import copy
import platform
from pathlib import Path

import torch

from mnist_dl.config import load_config
from mnist_dl.experiment import run_experiment
from mnist_dl.utils import RESULTS_DIR, get_device, save_json
from mnist_dl.viz import plot_model_comparison

CONFIGS = ["configs/mlp.yaml", "configs/cnn.yaml", "configs/cnn_reg.yaml"]
MAIN_LABELS = {"mlp": "MLP", "cnn": "CNN", "cnn_reg": "CNN + Regularizacion"}


def _strip(result: dict) -> dict:
    """Quita el historial pesado para el JSON agregado (queda en los CSV)."""
    return {k: v for k, v in result.items() if k != "history"}


def _latex_table(results: list[dict]) -> str:
    """Genera la tabla comparativa en formato LaTeX (booktabs)."""
    rows = []
    for r in results:
        label = MAIN_LABELS.get(r["name"], r["name"])
        rows.append(
            f"{label} & {r['n_params']:,} & {r['val_acc']*100:.2f}\\% & "
            f"{r['test_acc']*100:.2f}\\% & {r['train_time_sec']:.0f} s \\\\"
        )
    body = "\n".join(rows)
    return (
        "\\begin{tabular}{lrrrr}\n\\toprule\n"
        "Modelo & Par\\'ametros & Val Acc & Test Acc & Tiempo \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def run_ablation(device, quick: bool) -> list[dict]:
    """Ablacion del ancho de la primera capa oculta del MLP."""
    base = load_config("configs/mlp.yaml")
    results = []
    for width in (256, 512, 1024):
        cfg = copy.deepcopy(base)
        cfg["name"] = f"mlp_w{width}"
        cfg["model"]["hidden_sizes"] = [width, width // 2]
        if quick:
            cfg["training"]["epochs"] = 2
        print(f"\n--- Ablacion MLP ancho={width} ---")
        res = run_experiment(cfg, device=device, make_figures=False, verbose=False)
        print(f"    ancho={width}: params={res['n_params']:,} test_acc={res['test_acc']:.4f}")
        results.append(_strip(res))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce todos los experimentos.")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--quick", action="store_true", help="2 epocas por modelo (prueba de humo).")
    parser.add_argument("--skip-ablation", action="store_true", help="Omite la ablacion de ancho.")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Dispositivo: {device} | torch {torch.__version__} | {platform.platform()}")

    main_results = []
    for cfg_path in CONFIGS:
        cfg = load_config(cfg_path)
        if args.quick:
            cfg["training"]["epochs"] = 2
        ckpt = Path("checkpoints") / f"{cfg['name']}.pt"
        res = run_experiment(cfg, device=device, make_figures=True, checkpoint_path=ckpt)
        main_results.append(_strip(res))

    ablation = [] if args.skip_ablation else run_ablation(device, args.quick)

    # Figura de comparacion de los tres modelos principales.
    plot_model_comparison(
        [MAIN_LABELS[r["name"]] for r in main_results],
        [r["test_acc"] for r in main_results],
        [r["n_params"] for r in main_results],
        RESULTS_DIR / "figures" / "comparison.png",
    )

    # Tabla comparativa en LaTeX.
    table_path = RESULTS_DIR / "tables" / "comparison.tex"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(_latex_table(main_results), encoding="utf-8")

    payload = {
        "environment": {
            "torch": torch.__version__,
            "device": str(device),
            "platform": platform.platform(),
        },
        "models": main_results,
        "ablation_mlp_width": ablation,
    }
    save_json(payload, RESULTS_DIR / "metrics.json")

    # Regenera los macros LaTeX del reporte desde los resultados recien guardados,
    # de modo que report.tex nunca pueda divergir de metrics.json.
    if not args.skip_ablation:
        from mnist_dl.report_macros import write_macros

        print(f"Macros LaTeX regenerados en {write_macros()}")

    print("\n================ RESUMEN ================")
    for r in main_results:
        print(f"  {MAIN_LABELS[r['name']]:<24} params={r['n_params']:>9,}  "
              f"val={r['val_acc']:.4f}  test={r['test_acc']:.4f}")
    cnn_reg = next((r for r in main_results if r["name"] == "cnn_reg"), None)
    if cnn_reg:
        meta = "ALCANZADA" if cnn_reg["test_acc"] >= 0.98 else "NO alcanzada"
        print(f"\n  Meta CNN >= 98% test acc: {meta} ({cnn_reg['test_acc']*100:.2f}%)")
    print(f"\nResultados en {RESULTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
