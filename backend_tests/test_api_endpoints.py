import io
import os
import sys
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient


BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import main as backend_main  # noqa: E402


class DummyEncoder:
    def __init__(self, labels):
        self.labels = list(labels)

    def inverse_transform(self, indices):
        return [self.labels[int(i)] for i in indices]


class DummyModel:
    def __init__(self, probs):
        self._probs = np.array(probs, dtype=float)

    def predict(self, vectors):
        return np.tile(self._probs, (len(vectors), 1))


@pytest.fixture()
def api_client(monkeypatch):
    monkeypatch.setattr(backend_main.app.router, "on_startup", [])

    test_registry = {
        "andalucia": {
            "association": {
                "model": "models/associations/andalucia_model.h5",
                "encoder": "encoders/associations/andalucia_encoder.pkl",
                "universe": "species_universes/associations/andalucia.txt",
            },
            "aliance": {
                "model": "models/aliances/andalucia_model.h5",
                "encoder": "encoders/aliances/andalucia_encoder.pkl",
                "universe": "species_universes/aliances/andalucia.txt",
            },
        },
        "galicia_asturias_cantabria": {
            "association": {
                "model": "models/associations/galicia_model.h5",
                "encoder": "encoders/associations/galicia_encoder.pkl",
                "universe": "species_universes/associations/galicia.txt",
            }
        },
    }

    assoc_encoder = DummyEncoder(["0001", "0002", "0003"])
    aliance_encoder = DummyEncoder(["L000", "L001", "L002"])
    assoc_model = DummyModel([0.7, 0.2, 0.1])
    aliance_model = DummyModel([0.6, 0.3, 0.1])
    assoc_universe = {"SP1": 0, "SP2": 1}

    test_loaded = {
        "andalucia": {
            "association": {
                "model": assoc_model,
                "encoder": assoc_encoder,
                "universe": assoc_universe,
            },
            "aliance": {
                "model": aliance_model,
                "encoder": aliance_encoder,
                "universe": assoc_universe,
            },
        },
        "galicia_asturias_cantabria": {
            "association": {
                "model": assoc_model,
                "encoder": assoc_encoder,
                "universe": assoc_universe,
            }
        },
    }

    monkeypatch.setattr(backend_main, "MODEL_REGISTRY", test_registry)
    monkeypatch.setattr(backend_main, "LOADED", test_loaded)
    monkeypatch.setattr(
        backend_main, "THESAURUS", {"0001": "Assoc One", "0002": "Assoc Two"}
    )
    monkeypatch.setattr(backend_main, "ALIANCE_THESAURUS", {"L000": "Aliance Zero"})

    with TestClient(backend_main.app) as client:
        yield client


def _csv_bytes(rows):
    content = "\n".join(rows) + "\n"
    return content.encode("utf-8")


def test_predict_missing_fields(api_client):
    response = api_client.post("/predict", data={"region": "andalucia"})
    assert response.status_code == 422


def test_predict_unknown_region(api_client):
    data = {"region": "unknown", "target_type": "association"}
    files = {"file": ("data.csv", _csv_bytes(["1,10,SP1"]), "text/csv")}
    response = api_client.post("/predict", data=data, files=files)
    assert response.status_code == 400
    assert "Unknown region" in response.json()["detail"]


def test_predict_target_type_not_available(api_client):
    data = {"region": "andalucia", "target_type": "habitat"}
    files = {"file": ("data.csv", _csv_bytes(["1,10,SP1"]), "text/csv")}
    response = api_client.post("/predict", data=data, files=files)
    assert response.status_code == 400
    assert "No 'habitat' model available" in response.json()["detail"]


def test_predict_region_normalization(api_client):
    data = {"region": "Asturias Cantabria Galicia", "target_type": "association"}
    files = {
        "file": (
            "data.csv",
            _csv_bytes(["1,10,SP1", "1,20,SP2"]),
            "text/csv",
        )
    }
    response = api_client.post("/predict", data=data, files=files)
    assert response.status_code == 200
    payload = response.json()
    assert payload["region"] == "galicia_asturias_cantabria"


def test_predict_association_uses_thesaurus(api_client):
    data = {"region": "andalucia", "target_type": "association"}
    files = {
        "file": (
            "data.csv",
            _csv_bytes(["1,10,SP1", "1,20,SP2"]),
            "text/csv",
        )
    }
    response = api_client.post("/predict", data=data, files=files)
    assert response.status_code == 200
    prediction = response.json()["predictions"][0]
    assert prediction["name"] == "Assoc One"
    assert len(prediction["top_3"]) == 3
    assert prediction["top_1_probability"] == prediction["top_3"][0]["probability"]


def test_predict_aliance_uses_aliance_thesaurus(api_client):
    data = {"region": "andalucia", "target_type": "aliance"}
    files = {
        "file": (
            "data.csv",
            _csv_bytes(["1,10,SP1", "1,20,SP2"]),
            "text/csv",
        )
    }
    response = api_client.post("/predict", data=data, files=files)
    assert response.status_code == 200
    prediction = response.json()["predictions"][0]
    assert prediction["name"] == "Aliance Zero"


def test_predict_empty_predictions(api_client):
    data = {"region": "andalucia", "target_type": "association"}
    files = {"file": ("data.csv", _csv_bytes(["1,10,UNKNOWN"]), "text/csv")}
    response = api_client.post("/predict", data=data, files=files)
    assert response.status_code == 200
    assert response.json()["predictions"] == []


def test_interpret_no_releves_after_preprocess(api_client):
    data = {"region": "andalucia", "target_type": "association"}
    files = {"file": ("data.csv", _csv_bytes(["1,10,UNKNOWN"]), "text/csv")}
    response = api_client.post("/interpret", data=data, files=files)
    assert response.status_code == 400
    assert "No releves found" in response.json()["detail"]


def test_interpret_zip_structure(api_client, monkeypatch):
    def _fake_ig(model, sample_vector, class_idx, steps=10):
        return np.array([0.1, -0.2])

    monkeypatch.setattr(backend_main, "integrated_gradients", _fake_ig)
    monkeypatch.setattr(backend_main, "excel_bytes_for_class", lambda *a, **k: b"x")
    monkeypatch.setattr(backend_main, "plot_topn_png_bytes", lambda *a, **k: b"y")

    data = {"region": "andalucia", "target_type": "association", "top_n": "5"}
    files = {
        "file": (
            "data.csv",
            _csv_bytes(["1,10,SP1", "1,20,SP2"]),
            "text/csv",
        )
    }
    response = api_client.post("/interpret", data=data, files=files)
    assert response.status_code == 200

    zf = zipfile.ZipFile(io.BytesIO(response.content))
    names = set(zf.namelist())
    assert "README.txt" in names
    assert "excels/0001_feature_importance.xlsx" in names
    assert "figures/0001_top5_features.png" in names
