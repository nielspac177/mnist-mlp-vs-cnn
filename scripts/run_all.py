#!/usr/bin/env python
"""Reproduce TODOS los experimentos de la tarea de principio a fin.

Flujo (autoresearch):
  1. Entrena los tres modelos principales: MLP, CNN y CNN+Regularizacion.
  2. Ejecuta una ablacion acotada del ANCHO del MLP (256 / 512 / 1024 neuronas
     en la primera capa oculta) para sustentar el analisis "como afecta el
     numero de neuronas por capa".
  3. Ejecuta una ablacion INDIVIDUAL de regularizacion: parte de la CNN base y
     activa una tecnica a la vez (dropout, weight decay, data augmentation y LR
     scheduling), para aislar la contribucion marginal de cada una.
  4. Agrega todo en results/metrics.json y genera las figuras y tablas LaTeX
     (comparison.tex, reg_ablation.tex).

Uso:
    uv run python scripts/run_all.py                    # todo
    uv run python scripts/run_all.py --quick            # 2 epocas (humo)
    uv run python scripts/run_all.py --skip-ablation    # solo los 3 modelos
    uv run python scripts/run_all.py --reg-ablation-only # solo la ablacion de
        regularizacion, fusionada en el metrics.json existente (no re-entrena
        los 3 modelos principales)
"""

from __future__ import annotations

import argparse
import copy
import platform
from pathlib import Path

import numpy as np
import torch

from mnist_dl.config import load_config
from mnist_dl.experiment import run_experiment
from mnist_dl.utils import RESULTS_DIR, get_device, load_json, save_json
from mnist_dl.viz import plot_model_comparison, plot_reg_ablation

CONFIGS = ["configs/mlp.yaml", "configs/cnn.yaml", "configs/cnn_reg.yaml"]
MAIN_LABELS = {"mlp": "MLP", "cnn": "CNN", "cnn_reg": "CNN + Regularizacion"}

# Ablacion individual de regularizacion: cada tecnica activada por separado sobre
# la CNN base (configs/cnn.yaml). (nombre, etiqueta, overrides por seccion).
REG_TECHNIQUES = [
    ("cnn_drop", "+ Dropout", {"model": {"dropout": 0.25}}),
    ("cnn_wd", "+ Weight decay", {"training": {"weight_decay": 0.0005}}),
    ("cnn_aug", "+ Augmentation", {"training": {"augment": True}}),
    ("cnn_sched", "+ LR scheduling", {"training": {"scheduler": "cosine"}}),
]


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


def run_reg_ablation(device, quick: bool) -> list[dict]:
    """Ablacion individual: activa UNA tecnica de regularizacion a la vez.

    Parte de la CNN base (sin regularizacion adicional) y comparte su presupuesto
    de epocas, de modo que la diferencia frente a la base aisla la contribucion de
    cada tecnica.
    """
    base = load_config("configs/cnn.yaml")
    results = []
    for name, _label, overrides in REG_TECHNIQUES:
        cfg = copy.deepcopy(base)
        cfg["name"] = name
        for section, vals in overrides.items():
            cfg[section].update(vals)
        if quick:
            cfg["training"]["epochs"] = 2
        print(f"\n--- Ablacion regularizacion: {name} ---")
        res = run_experiment(cfg, device=device, make_figures=False, verbose=False)
        print(f"    {name}: test_acc={res['test_acc']:.4f}")
        results.append(_strip(res))
    return results


def _errors(result: dict) -> int:
    """Numero de imagenes mal clasificadas en test a partir de la matriz de confusion."""
    cm = np.array(result["confusion_matrix"])
    return int(cm.sum() - np.trace(cm))


def _reg_ablation_rows(data: dict) -> list[tuple[str, str, float, int]]:
    """Construye las filas (etiqueta, tecnica, test_acc, errores) de la ablacion.

    Ordena de menos a mas regularizacion: CNN base -> 4 tecnicas individuales ->
    CNN + Regularizacion (todas). Usa los resultados ya presentes en ``data``.
    """
    models = {m["name"]: m for m in data["models"]}
    abl = {a["name"]: a for a in data.get("ablation_regularization", [])}
    rows = [("CNN base", "ninguna", models["cnn"]["test_acc"], _errors(models["cnn"]))]
    for name, label, _ in REG_TECHNIQUES:
        if name in abl:
            rows.append((label, label.lstrip("+ "), abl[name]["test_acc"], _errors(abl[name])))
    rows.append(("CNN + Reg.", "las cuatro", models["cnn_reg"]["test_acc"],
                 _errors(models["cnn_reg"])))
    return rows


def _reg_ablation_table(data: dict) -> str:
    """Tabla LaTeX (booktabs) de la ablacion individual de regularizacion."""
    body = "\n".join(
        f"{label} & {tech} & {acc*100:.2f}\\% & {err} \\\\"
        for label, tech, acc, err in _reg_ablation_rows(data)
    )
    return (
        "\\begin{tabular}{llrr}\n\\toprule\n"
        "Configuraci\\'on & T\\'ecnica & Test Acc & Errores \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def write_reg_ablation_artifacts(data: dict) -> None:
    """Genera la figura y la tabla LaTeX de la ablacion de regularizacion."""
    rows = _reg_ablation_rows(data)
    plot_reg_ablation(
        [label for label, *_ in rows],
        [err for *_, err in rows],
        RESULTS_DIR / "figures" / "reg_ablation.png",
    )
    table_path = RESULTS_DIR / "tables" / "reg_ablation.tex"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(_reg_ablation_table(data), encoding="utf-8")


def _reg_ablation_only(device) -> None:
    """Ejecuta SOLO la ablacion de regularizacion y la fusiona en metrics.json.

    No re-entrena los 3 modelos principales: reutiliza sus resultados ya guardados,
    de modo que las cifras publicadas no cambian. Util para anadir la ablacion como
    paso final sin perturbar el resto del estudio.
    """
    metrics_path = RESULTS_DIR / "metrics.json"
    data = load_json(metrics_path)
    data["ablation_regularization"] = run_reg_ablation(device, quick=False)
    save_json(data, metrics_path)
    write_reg_ablation_artifacts(data)

    from mnist_dl.report_macros import write_macros

    print(f"Macros LaTeX regenerados en {write_macros()}")
    print("\n================ ABLACION REGULARIZACION ================")
    for label, tech, acc, err in _reg_ablation_rows(data):
        print(f"  {label:<14} ({tech:<12}) test={acc*100:.2f}%  errores={err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce todos los experimentos.")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--quick", action="store_true", help="2 epocas por modelo (prueba de humo).")
    parser.add_argument("--skip-ablation", action="store_true", help="Omite las ablaciones.")
    parser.add_argument(
        "--reg-ablation-only",
        action="store_true",
        help="Solo la ablacion de regularizacion, fusionada en el metrics.json existente.",
    )
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Dispositivo: {device} | torch {torch.__version__} | {platform.platform()}")

    if args.reg_ablation_only:
        _reg_ablation_only(device)
        return

    main_results = []
    for cfg_path in CONFIGS:
        cfg = load_config(cfg_path)
        if args.quick:
            cfg["training"]["epochs"] = 2
        ckpt = Path("checkpoints") / f"{cfg['name']}.pt"
        res = run_experiment(cfg, device=device, make_figures=True, checkpoint_path=ckpt)
        main_results.append(_strip(res))

    ablation = [] if args.skip_ablation else run_ablation(device, args.quick)
    reg_ablation = [] if args.skip_ablation else run_reg_ablation(device, args.quick)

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
        "ablation_regularization": reg_ablation,
    }
    save_json(payload, RESULTS_DIR / "metrics.json")

    # Regenera los macros LaTeX del reporte desde los resultados recien guardados,
    # de modo que report.tex nunca pueda divergir de metrics.json.
    if not args.skip_ablation:
        write_reg_ablation_artifacts(payload)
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
