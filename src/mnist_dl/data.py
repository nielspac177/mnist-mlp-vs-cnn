"""Carga y particion del dataset MNIST.

Divide el conjunto oficial de entrenamiento (60 000 imagenes) en *train* (54 000)
y *validacion* (6 000) de forma reproducible y SIN fuga de datos. El conjunto de
prueba (10 000) se reserva exclusivamente para la evaluacion final.

Estadisticos de normalizacion estandar de MNIST: media=0.1307, desv=0.3081.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from mnist_dl.utils import DATA_DIR, make_generator, seed_worker

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
VAL_SIZE = 6_000  # de las 60 000 imagenes de entrenamiento


def _base_transform() -> transforms.Compose:
    """Transform basico: tensor + normalizacion (sin aumento)."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )


def _augment_transform() -> transforms.Compose:
    """Transform con data augmentation para entrenamiento (Parte C).

    Rotaciones y traslaciones pequenas: aumentan la variabilidad sin cambiar
    la clase del digito. No se aplica volteo horizontal porque alteraria
    digitos (p. ej. 2 vs su espejo).
    """
    return transforms.Compose(
        [
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )


@dataclass
class DataBundle:
    """Agrupa los tres DataLoaders y metadatos del split."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    n_train: int
    n_val: int
    n_test: int


def _split_indices(n_total: int, n_val: int, seed: int) -> tuple[list[int], list[int]]:
    """Devuelve indices disjuntos (train, val) de una permutacion reproducible."""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator).tolist()
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return train_idx, val_idx


def get_dataloaders(
    batch_size: int = 128,
    augment: bool = False,
    seed: int = 42,
    num_workers: int = 2,
    data_dir=DATA_DIR,
) -> DataBundle:
    """Construye los DataLoaders de train, validacion y prueba.

    Args:
        batch_size: Tamano de lote.
        augment: Si ``True``, aplica data augmentation al subconjunto de entrenamiento.
        seed: Semilla para la particion train/val y el barajado.
        num_workers: Numero de procesos del DataLoader.
        data_dir: Carpeta donde descargar/leer MNIST.

    Returns:
        Un :class:`DataBundle` con los tres loaders y los tamanos de cada split.

    Nota sobre la fuga de datos: el conjunto de validacion se evalua SIEMPRE con el
    transform base (sin aumento); el aumento solo se aplica a las muestras de
    entrenamiento. Train y val provienen de indices disjuntos de la misma
    permutacion, por lo que no comparten imagenes.
    """
    data_dir = str(data_dir)
    train_tf = _augment_transform() if augment else _base_transform()
    eval_tf = _base_transform()

    # Dos vistas del conjunto de entrenamiento oficial: una con transform de train
    # (posible aumento) y otra con transform de evaluacion (para validacion).
    full_train = datasets.MNIST(data_dir, train=True, download=True, transform=train_tf)
    full_train_eval = datasets.MNIST(data_dir, train=True, download=True, transform=eval_tf)
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=eval_tf)

    train_idx, val_idx = _split_indices(len(full_train), VAL_SIZE, seed)
    train_subset = Subset(full_train, train_idx)
    val_subset = Subset(full_train_eval, val_idx)  # sin aumento

    # El generator seedeado controla el barajado del train loader (y, con el,
    # el orden en que se aplican las transformaciones aleatorias del augment).
    # val/test no lo necesitan: no barajan y usan transforms deterministas.
    g = make_generator(seed)
    common = dict(num_workers=num_workers, worker_init_fn=seed_worker, pin_memory=False)
    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, generator=g, **common
    )
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **common)

    return DataBundle(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        n_train=len(train_idx),
        n_val=len(val_idx),
        n_test=len(test_set),
    )
