"""Pruebas del motor de entrenamiento usando datos sinteticos (sin descargar MNIST).

La prueba clave de cordura: un modelo debe poder SOBREAJUSTAR un lote pequeno;
si no lo logra, el bucle de entrenamiento esta roto.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from mnist_dl.engine import evaluate_model, train_model
from mnist_dl.models.mlp import MLP


def _tiny_dataset(n=64, seed=0):
    """Crea un dataset sintetico separable: la etiqueta depende de la suma de pixeles."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, 28, 28, generator=g)
    # 10 clases derivadas de un estadistico simple -> aprendible por un MLP.
    y = (x.flatten(1).sum(dim=1) * 0.7).long().abs() % 10
    return TensorDataset(x, y)


def test_overfit_small_batch():
    torch.manual_seed(0)
    ds = _tiny_dataset(n=64)
    loader = DataLoader(ds, batch_size=64, shuffle=True)
    model = MLP(hidden_sizes=[256, 128])
    cfg = {
        "epochs": 60,
        "batch_size": 64,
        "lr": 0.01,
        "weight_decay": 0.0,
        "optimizer": "adam",
        "scheduler": "none",
        "early_stopping_patience": 100,
    }
    device = torch.device("cpu")
    history, info = train_model(model, loader, loader, cfg, device, verbose=False)
    # Con 60 epocas sobre 64 muestras, el modelo debe memorizarlas casi por completo.
    assert history.train_acc[-1] > 0.95, "El modelo no logro sobreajustar un lote pequeno."


def test_evaluate_returns_confusion_matrix():
    ds = _tiny_dataset(n=32)
    loader = DataLoader(ds, batch_size=16)
    model = MLP(hidden_sizes=[64, 32])
    out = evaluate_model(model, loader, torch.device("cpu"))
    assert out["confusion_matrix"].shape == (10, 10)
    assert 0.0 <= out["accuracy"] <= 1.0
    assert len(out["y_true"]) == 32
