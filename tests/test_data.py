"""Pruebas de la particion de datos: tamanos correctos y ausencia de fuga train/val."""

from mnist_dl.data import VAL_SIZE, _split_indices


def test_split_sizes():
    train_idx, val_idx = _split_indices(60_000, VAL_SIZE, seed=42)
    assert len(val_idx) == VAL_SIZE
    assert len(train_idx) == 60_000 - VAL_SIZE


def test_split_no_leakage():
    """Train y val no deben compartir ningun indice."""
    train_idx, val_idx = _split_indices(60_000, VAL_SIZE, seed=42)
    assert set(train_idx).isdisjoint(set(val_idx))
    # Y juntos cubren exactamente todo el conjunto de entrenamiento.
    assert set(train_idx) | set(val_idx) == set(range(60_000))


def test_split_is_deterministic():
    """La misma semilla produce exactamente la misma particion."""
    a = _split_indices(60_000, VAL_SIZE, seed=42)
    b = _split_indices(60_000, VAL_SIZE, seed=42)
    assert a == b


def test_split_changes_with_seed():
    a_train, _ = _split_indices(60_000, VAL_SIZE, seed=42)
    b_train, _ = _split_indices(60_000, VAL_SIZE, seed=7)
    assert a_train != b_train
