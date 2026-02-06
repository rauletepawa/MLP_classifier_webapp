import os
import sys

import numpy as np
import pytest


BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import main as backend_main  # noqa: E402


def _abs_path(relative_path):
    return os.path.join(backend_main.BASE_DIR, relative_path)


def _load_universe(path_value):
    try:
        with open(path_value, "r", encoding="utf-8") as uf:
            return uf.read(), None
    except Exception as ex:
        return None, ex


def _parse_universe(content):
    try:
        import json

        return json.loads(content)
    except Exception:
        return [line.strip() for line in content.splitlines() if line.strip()]


def _load_encoder(path_value):
    import pickle

    with open(path_value, "rb") as pf:
        return pickle.load(pf)


@pytest.mark.parametrize(
    "region,target_type,paths",
    [
        (region, ttype, paths)
        for region, targets in backend_main.MODEL_REGISTRY.items()
        for ttype, paths in targets.items()
    ],
)
def test_artifact_paths_exist(region, target_type, paths):
    for key in ("model", "encoder", "universe"):
        absolute = _abs_path(paths[key])
        assert os.path.exists(absolute), (
            f"Missing {key} for {region}:{target_type} at {absolute}"
        )


@pytest.mark.parametrize(
    "region,target_type,paths",
    [
        (region, ttype, paths)
        for region, targets in backend_main.MODEL_REGISTRY.items()
        for ttype, paths in targets.items()
    ],
)
def test_universe_parses_and_non_empty(region, target_type, paths):
    content, err = _load_universe(_abs_path(paths["universe"]))
    assert err is None, f"Failed to read universe for {region}:{target_type} ({err})"
    universe = _parse_universe(content)
    assert len(universe) > 0, f"Universe is empty for {region}:{target_type}"


@pytest.mark.parametrize(
    "region,target_type,paths",
    [
        (region, ttype, paths)
        for region, targets in backend_main.MODEL_REGISTRY.items()
        for ttype, paths in targets.items()
    ],
)
def test_encoder_loads_and_has_inverse_transform(region, target_type, paths):
    encoder = _load_encoder(_abs_path(paths["encoder"]))
    assert hasattr(encoder, "inverse_transform"), (
        f"Encoder missing inverse_transform for {region}:{target_type}"
    )


@pytest.mark.parametrize(
    "region,target_type,paths",
    [
        (region, ttype, paths)
        for region, targets in backend_main.MODEL_REGISTRY.items()
        for ttype, paths in targets.items()
    ],
)
def test_model_smoke_predict(region, target_type, paths):
    if os.getenv("RUN_MODEL_SMOKE") != "1":
        pytest.skip("Set RUN_MODEL_SMOKE=1 to enable model loading tests.")

    import tensorflow as tf

    content, err = _load_universe(_abs_path(paths["universe"]))
    assert err is None, f"Failed to read universe for {region}:{target_type} ({err})"
    universe = _parse_universe(content)
    n_features = len(universe)
    assert n_features > 0, f"Universe empty for {region}:{target_type}"

    model = tf.keras.models.load_model(_abs_path(paths["model"]))
    test_vector = np.zeros((1, n_features), dtype=float)
    preds = model.predict(test_vector)
    assert preds.shape[0] == 1, f"Unexpected batch dimension for {region}:{target_type}"
    assert preds.shape[1] > 0, (
        f"Model output has zero classes for {region}:{target_type}"
    )
