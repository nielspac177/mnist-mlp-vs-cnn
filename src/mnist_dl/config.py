"""Carga y validacion ligera de archivos de configuracion YAML."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Carga una configuracion YAML y comprueba las claves obligatorias.

    Args:
        path: Ruta al archivo ``.yaml``.

    Returns:
        Diccionario de configuracion con claves ``name``, ``model``, ``training``, ``seed``.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key in ("name", "model", "training"):
        if key not in cfg:
            raise KeyError(f"La configuracion {path} no contiene la clave obligatoria {key!r}.")
    cfg.setdefault("seed", 42)
    return cfg
