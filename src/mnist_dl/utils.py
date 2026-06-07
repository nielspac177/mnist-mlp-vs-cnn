"""Utilidades transversales: reproducibilidad, dispositivo, tiempos y E/S de resultados.

Centraliza todo lo que no es ni datos, ni modelo, ni metrica, para mantener el resto
del paquete enfocado y facil de leer.
"""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

# Raiz del repositorio (este archivo vive en src/mnist_dl/utils.py).
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def set_seed(seed: int = 42) -> None:
    """Fija todas las semillas para maxima reproducibilidad.

    Nota: ni MPS (Apple Silicon) ni CUDA garantizan determinismo total con
    esta configuracion: algunas operaciones siguen siendo no deterministas
    (en CUDA se necesitaria ademas torch.use_deterministic_algorithms(True)
    y CUBLAS_WORKSPACE_CONFIG, a costa de rendimiento). Puede haber
    variaciones minimas entre ejecuciones aunque la semilla sea la misma;
    esto se documenta en el reporte.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Favorece resultados deterministas en CPU/CUDA.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer: str = "auto") -> torch.device:
    """Selecciona el dispositivo de computo.

    Args:
        prefer: 'auto' (MPS > CUDA > CPU), o forzar 'mps' / 'cuda' / 'cpu'.

    Returns:
        El :class:`torch.device` elegido.
    """
    if prefer != "auto":
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_worker(worker_id: int) -> None:  # noqa: ARG001
    """Inicializa la semilla de cada worker del DataLoader (reproducibilidad)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = 42) -> torch.Generator:
    """Crea un generador con semilla fija para barajar el DataLoader."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


@contextmanager
def timer():
    """Context manager que mide el tiempo de pared en segundos.

    Uso::

        with timer() as t:
            ...
        print(t())  # segundos transcurridos
    """
    start = time.perf_counter()
    elapsed = {}

    def read() -> float:
        return elapsed.get("value", time.perf_counter() - start)

    try:
        yield read
    finally:
        elapsed["value"] = time.perf_counter() - start


def save_json(obj, path: str | Path) -> None:
    """Guarda un objeto serializable como JSON con indentacion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path):
    """Carga un objeto desde un archivo JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
