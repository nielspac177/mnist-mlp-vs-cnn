"""Definiciones de arquitecturas: MLP (Parte A) y CNN (Parte B)."""

from mnist_dl.models.cnn import CNN
from mnist_dl.models.mlp import MLP

__all__ = ["MLP", "CNN", "build_model"]


def build_model(cfg: dict):
    """Construye un modelo a partir del bloque ``model`` de una configuracion.

    Args:
        cfg: Diccionario con la clave ``type`` ('mlp' o 'cnn') y sus hiperparametros.

    Returns:
        Una instancia de :class:`MLP` o :class:`CNN`.
    """
    model_type = cfg["type"]
    if model_type == "mlp":
        return MLP(
            hidden_sizes=cfg.get("hidden_sizes", [512, 256]),
            dropout=cfg.get("dropout", 0.0),
        )
    if model_type == "cnn":
        return CNN(
            channels=cfg.get("channels", [32, 64]),
            fc_hidden=cfg.get("fc_hidden", 128),
            dropout=cfg.get("dropout", 0.0),
            batchnorm=cfg.get("batchnorm", True),
        )
    raise ValueError(f"Tipo de modelo desconocido: {model_type!r}")
