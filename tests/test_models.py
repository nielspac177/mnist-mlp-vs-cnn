"""Pruebas de las arquitecturas: formas de salida y conteo de parametros."""

import torch

from mnist_dl.metrics import count_parameters
from mnist_dl.models import build_model
from mnist_dl.models.cnn import CNN
from mnist_dl.models.mlp import MLP


def test_mlp_output_shape():
    model = MLP(hidden_sizes=[512, 256])
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, 10), "El MLP debe producir 10 logits por muestra."


def test_cnn_output_shape():
    model = CNN(channels=[32, 64], fc_hidden=128)
    x = torch.randn(8, 1, 28, 28)
    out = model(x)
    assert out.shape == (8, 10), "La CNN debe producir 10 logits por muestra."


def test_mlp_param_count():
    # 784*512 + 512 + 512*256 + 256 + 256*10 + 10 = 535818
    model = MLP(hidden_sizes=[512, 256])
    assert count_parameters(model) == 535_818


def test_mlp_requires_two_hidden_layers():
    try:
        MLP(hidden_sizes=[128])
    except ValueError:
        return
    raise AssertionError("El MLP deberia exigir al menos dos capas ocultas.")


def test_cnn_requires_two_conv_layers():
    try:
        CNN(channels=[32])
    except ValueError:
        return
    raise AssertionError("La CNN deberia exigir al menos dos capas convolucionales.")


def test_build_model_dispatch():
    mlp = build_model({"type": "mlp", "hidden_sizes": [256, 128]})
    cnn = build_model({"type": "cnn", "channels": [16, 32]})
    assert isinstance(mlp, MLP)
    assert isinstance(cnn, CNN)
