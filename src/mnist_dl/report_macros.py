"""Genera los macros LaTeX del reporte directamente desde los resultados.

Esto garantiza que TODOS los numeros del reporte provienen de una unica fuente de
verdad (``results/metrics.json`` + ``results/history/*.csv``): al re-entrenar, los
macros se regeneran y el reporte no puede divergir de los datos.

Salida: ``results/tables/report_macros.tex`` (se ``\\input`` desde report.tex).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mnist_dl.utils import RESULTS_DIR, load_json


def _fmt_int(n: int) -> str:
    """Formatea un entero con separadores de miles al estilo LaTeX: 535{,}818."""
    return f"{n:,}".replace(",", "{,}")


def _fmt_pct(x: float) -> str:
    """Fraccion -> porcentaje con 2 decimales (0.9950 -> '99.50')."""
    return f"{x * 100:.2f}"


def _gaps(name: str, best_epoch: int, results_dir: Path) -> tuple[float, float]:
    """Brecha train-val (en puntos porcentuales) en la mejor epoca y en la final."""
    with open(results_dir / "history" / f"{name}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rb, rf = rows[best_epoch - 1], rows[-1]
    gap_best = (float(rb["train_acc"]) - float(rb["val_acc"])) * 100
    gap_final = (float(rf["train_acc"]) - float(rf["val_acc"])) * 100
    return gap_best, gap_final


def generate_macros(results_dir: Path = RESULTS_DIR) -> str:
    """Construye el contenido de report_macros.tex a partir de los resultados."""
    data = load_json(results_dir / "metrics.json")
    models = {m["name"]: m for m in data["models"]}
    lines = [
        "% ARCHIVO GENERADO AUTOMATICAMENTE por mnist_dl.report_macros — NO editar a mano.",
        "% Fuente de verdad: results/metrics.json y results/history/*.csv.",
    ]

    prefix = {"mlp": "MLP", "cnn": "CNN", "cnn_reg": "CNNR"}
    for name, p in prefix.items():
        m = models[name]
        gap_best, gap_final = _gaps(name, m["best_epoch"], results_dir)
        cm = np.array(m["confusion_matrix"])
        errors = int(cm.sum() - np.trace(cm))
        lines += [
            f"\\newcommand{{\\{p}params}}{{{_fmt_int(m['n_params'])}}}",
            f"\\newcommand{{\\{p}val}}{{{_fmt_pct(m['val_acc'])}}}",
            f"\\newcommand{{\\{p}test}}{{{_fmt_pct(m['test_acc'])}}}",
            f"\\newcommand{{\\{p}time}}{{{m['train_time_sec']:.0f}}}",
            f"\\newcommand{{\\{p}bestep}}{{{m['best_epoch']}}}",
            f"\\newcommand{{\\{p}gapbest}}{{{gap_best:.1f}}}",
            f"\\newcommand{{\\{p}gapfinal}}{{{gap_final:.1f}}}",
            f"\\newcommand{{\\{p}errors}}{{{errors}}}",
        ]

    abl = {a["name"]: a for a in data.get("ablation_mlp_width", [])}
    if abl:
        lines += [
            f"\\newcommand{{\\AblWsmall}}{{{_fmt_pct(abl['mlp_w256']['test_acc'])}}}",
            f"\\newcommand{{\\AblWmed}}{{{_fmt_pct(abl['mlp_w512']['test_acc'])}}}",
            f"\\newcommand{{\\AblWlarge}}{{{_fmt_pct(abl['mlp_w1024']['test_acc'])}}}",
            f"\\newcommand{{\\AblPsmall}}{{{_fmt_int(abl['mlp_w256']['n_params'])}}}",
            f"\\newcommand{{\\AblPlarge}}{{{_fmt_int(abl['mlp_w1024']['n_params'])}}}",
        ]

    reg = {a["name"]: a for a in data.get("ablation_regularization", [])}
    reg_macro = {"cnn_drop": "AblDrop", "cnn_wd": "AblWD", "cnn_aug": "AblAug",
                 "cnn_sched": "AblSched"}
    for name, mac in reg_macro.items():
        if name not in reg:
            continue
        a = reg[name]
        cm = np.array(a["confusion_matrix"])
        errors = int(cm.sum() - np.trace(cm))
        lines += [
            f"\\newcommand{{\\{mac}test}}{{{_fmt_pct(a['test_acc'])}}}",
            f"\\newcommand{{\\{mac}err}}{{{errors}}}",
        ]

    env = data["environment"]
    lines.append(f"\\newcommand{{\\EnvTorch}}{{{env['torch']}}}")
    return "\n".join(lines) + "\n"


def write_macros(results_dir: Path = RESULTS_DIR) -> Path:
    """Escribe report_macros.tex y devuelve su ruta."""
    out = results_dir / "tables" / "report_macros.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(generate_macros(results_dir), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"Macros escritos en {write_macros()}")
