# app.py
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import pandas as pd
import numpy as np
import pickle
import io
import json
import os

# near the top of main.py
from utils import (
    preprocess_and_vectorize,
    integrated_gradients,
    make_feature_dfs,
    excel_bytes_for_class,
    plot_topn_png_bytes,
    lookup_readable_name,
)

import zipfile
from fastapi.responses import StreamingResponse


app = FastAPI()

# Allow local React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to your domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Registry built from current encoders/models/species_universes ----
MODEL_REGISTRY = {
    "catalunya_arago": {
        "habitat": {
            "model": "models/habitats/CAT_ARG_habitat_model_1_20_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/habitats/CAT_ARG_label_encoder_habitat_model_1_20_filtered.pkl",
            "universe": "species_universes/habitats/xarxa_Catalunya_Arago_species_universe.txt",
        },
        "association_10": {
            "model": "models/associations/xarxa_Catalunya_Arago_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/xarxa_Catalunya_Arago_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/xarxa_Catalunya_Arago_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/xarxa_Catalunya_AragoALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/xarxa_Catalunya_AragoALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/xarxa_Catalunya_AragoALIAN_species_universe.txt",
        },
    },
    "andalucia": {
        "association_10": {
            "model": "models/associations/Xarxa_Andalucia_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_Andalucia_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_Andalucia_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_AndaluciaALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_AndaluciaALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/Xarxa_AndaluciaALIAN_species_universe.txt",
        },
    },
    "balears": {
        "association_10": {
            "model": "models/associations/Xarxa_Balears_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_Balears_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_Balears_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_BalearsALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_BalearsALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/Xarxa_BalearsALIAN_species_universe.txt",
        },
    },
    "canaries": {
        "association_10": {
            "model": "models/associations/xarxa_canaries_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/xarxa_canaries_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/xarxa_canaries_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/xarxa_carariesALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/xarxa_carariesALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/xarxa_carariesALIAN_species_universe.txt",
        },
    },
    "euskadi_navarra_rioja": {
        "association_10": {
            "model": "models/associations/Xarxa_euskadi_navarra_rioja_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_euskadi_navarra_rioja_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_euskadi_navarra_rioja_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_eskadi_navarra_riojaALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_eskadi_navarra_riojaALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/Xarxa_eskadi_navarra_riojaALIAN_species_universe.txt",
        },
    },
    "extremadura_castilla_mancha": {
        "association_10": {
            "model": "models/associations/xarxa_Extremadura_Castilla_mancha_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/xarxa_Extremadura_Castilla_mancha_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/xarxa_Extremadura_Castilla_mancha_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_Extremadura_Castilla_manchaALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_Extremadura_Castilla_manchaALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/xarxa_Extremadura_Castilla_manchaALIAN_species_universe.txt",
        },
    },
    "madrid_castilla_leon": {
        "association_10": {
            "model": "models/associations/Xarxa_Madrid_Castilla_leon_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_Madrid_Castilla_leon_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_Madrid_Castilla_leon_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_Madrid_Castilla_leonALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_Madrid_Castilla_leonALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/Xarxa_Madrid_Castilla_leonALIAN_species_universe.txt",
        },
    },
    "pirineus": {
        "association_10": {
            "model": "models/associations/Xarxa_Pirineus_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_Pirineus_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_Pirineus_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_PirineusALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_PirineusALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/Xarxa_PirineusALIAN_species_universe.txt",
        },
    },
    "portugal": {
        "association_10": {
            "model": "models/associations/Xarxa_Portugal_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_Portugal_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_Portugal_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_PortugalALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_PortugalALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/Xarxa_PortugalALIAN_species_universe.txt",
        },
    },
    "valencia_murcia": {
        "association_10": {
            "model": "models/associations/xarxa_Valencia_murcia_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/xarxa_Valencia_murcia_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/xarxa_Valencia_murcia_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/xarxa_Valencia_murciaALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/xarxa_Valencia_murciaALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/xarxa_Valencia_murciaALIAN_species_universe.txt",
        },
    },
    "galicia_asturias_cantabria": {
        "association_10": {
            "model": "models/associations/Xarxa_Galicia_Asturias-Cantabria_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_Galicia_Asturias-Cantabria_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_Galicia_Asturias-Cantabria_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/Xarxa_Galicia_Asturias_CantabriaALIAN_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/Xarxa_Galicia_Asturias_CantabriaALIAN_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/Xarxa_Galicia_Asturias_CantabriaALIAN_species_universe.txt",
        },
    },
    "iberia": {
        "association_10": {
            "model": "models/associations/Xarxa_Iberia_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/associations/Xarxa_Iberia_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/associations/Xarxa_Iberia_species_universe.txt",
        },
        "aliance": {
            "model": "models/aliances/xarxa_Iberia_Aliances_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/xarxa_Iberia_Aliances_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/xarxa_Iberia_Aliances_species_universe.txt",
        },
    },
    "spain": {
        "aliance": {
            "model": "models/aliances/xarxa_Iberia_Aliances_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/aliances/xarxa_Iberia_Aliances_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/aliances/xarxa_Iberia_Aliances_species_universe.txt",
        },
    },
}

# Backwards-compatible alias for regions using hyphens
REGION_ALIASES = {
    "asturias_cantabria_galicia": "galicia_asturias_cantabria",
}

# Backwards-compatible alias for association target type
for _region, _targets in MODEL_REGISTRY.items():
    if "association_10" in _targets and "association" not in _targets:
        _targets["association"] = _targets["association_10"]

# Preload models/encoders/universes at startup to avoid reloading every request
LOADED = {}

# load global thesaurus (mapping code -> readable name)
BASE_DIR = os.path.dirname(__file__)
THESAURUS = {}
ALIANCE_THESAURUS = {}

# ✅ Load association thesaurus globally
THESAURUS_PATH = os.path.join(
    BASE_DIR, "encoders", "associations", "association_thesaurus.json"
)


def _load_inline_mapping(path_value: str) -> dict:
    mapping = {}
    content = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path_value, "r", encoding=encoding) as f:
                content = f.read()
            break
        except Exception:
            continue
    if content is None:
        return {}

    # Try fast regex extraction first (handles JSON-ish files without commas)
    try:
        import re

        for key, value in re.findall(r'"([^"]+)"\s*:\s*"([^"]*)"', content):
            key = key.strip().lstrip("\ufeff")
            if key:
                mapping[key.upper()] = value.strip()
        if mapping:
            return mapping
    except Exception:
        pass

    # Fallback: line-by-line parsing
    for raw_line in content.splitlines():
        line = raw_line.strip().rstrip(",")
        if not line or line in ("{", "}"):
            continue
        if ":" not in line:
            continue
        key_part, value_part = line.split(":", 1)
        key = key_part.strip().strip('"').strip("'").strip().lstrip("\ufeff")
        value = value_part.strip().rstrip(",").strip().strip('"').strip("'").strip()
        if key:
            mapping[key.upper()] = value

    return mapping


try:
    with open(THESAURUS_PATH, "r", encoding="utf-8") as f:
        THESAURUS = json.load(f)
        # normalize keys to strings
        THESAURUS = {str(k).strip(): v.strip() for k, v in THESAURUS.items()}
    print(f"✅ Loaded thesaurus from {THESAURUS_PATH} ({len(THESAURUS)} entries)")
except Exception as ex:
    THESAURUS = {}  # ✅ define it no matter what!
    print(f"⚠️ Failed to load thesaurus from {THESAURUS_PATH}: {ex}")

# ✅ Load aliances thesaurus (file uses inline mapping style)
ALIANCE_THESAURUS_PATH = os.path.join(
    BASE_DIR, "encoders", "aliances", "tesaureAliaSIVIM.txt"
)
try:
    ALIANCE_THESAURUS = _load_inline_mapping(ALIANCE_THESAURUS_PATH)
    print(
        f"✅ Loaded aliances thesaurus from {ALIANCE_THESAURUS_PATH} "
        f"({len(ALIANCE_THESAURUS)} entries)"
    )
except Exception as ex:
    ALIANCE_THESAURUS = {}
    print(f"⚠️ Failed to load aliances thesaurus from {ALIANCE_THESAURUS_PATH}: {ex}")


def _normalize_region(region_value: str) -> str:
    normalized = (
        region_value.strip()
        .lower()
        .replace("–", "-")
        .replace("—", "-")
        .replace(" ", "_")
        .replace("-", "_")
    )
    return REGION_ALIASES.get(normalized, normalized)


@app.on_event("startup")
def startup_load():
    global LOADED
    for region_key, targets in MODEL_REGISTRY.items():
        LOADED[region_key] = {}
        for ttype, paths in targets.items():
            # load model
            model = tf.keras.models.load_model(paths["model"])
            # load encoder
            with open(paths["encoder"], "rb") as ef:
                encoder = pickle.load(ef)
            # load species universe (I'll assume it's JSON; if it's another format adjust accordingly)
            # If the species_universe files are plain lists one-per-line, try reading with json.load failing over to simple line parse.
            universe = None
            try:
                with open(paths["universe"], "r", encoding="utf-8") as uf:
                    universe = json.load(uf)
            except Exception:
                # fallback: each line is one species
                with open(paths["universe"], "r", encoding="utf-8") as uf:
                    universe = [line.strip() for line in uf if line.strip()]
            LOADED[region_key][ttype] = {
                "model": model,
                "encoder": encoder,
                "universe": universe,
            }


@app.post("/predict")
async def predict(
    region: str = Form(...),  # e.g. "andalucia", "catalunya_arago", "espana"
    target_type: str = Form(...),  # "association" or "habitat"
    file: UploadFile = File(...),
):
    region = _normalize_region(region)
    target_type = target_type.lower()

    if region not in LOADED:
        raise HTTPException(status_code=400, detail=f"Unknown region '{region}'")
    if target_type not in LOADED[region]:
        raise HTTPException(
            status_code=400,
            detail=f"No '{target_type}' model available for region '{region}'",
        )

    # Log selected route and file paths for debugging
    selected_paths = MODEL_REGISTRY[region][target_type]
    print(
        f"🔎 Using model route: region='{region}', target_type='{target_type}', "
        f"model='{selected_paths['model']}', encoder='{selected_paths['encoder']}', "
        f"universe='{selected_paths['universe']}'"
    )

    try:
        model_obj = LOADED[region][target_type]["model"]
        encoder = LOADED[region][target_type]["encoder"]
        species_universe = LOADED[region][target_type]["universe"]

        thesaurus = ALIANCE_THESAURUS if target_type == "aliance" else THESAURUS

        content = (await file.read()).decode("utf-8")
        df = pd.read_csv(
            io.StringIO(content),
            sep=",",
            header=None,
            names=["Releve_ID", "Recubrimiento", "Especie_id"],
        )

        vector_dic, sp_to_remove, indices_dict = preprocess_and_vectorize(
            df, species_universe
        )
        releve_ids = list(vector_dic.keys())
        if len(releve_ids) == 0:
            return {"predictions": []}

        vectors = np.array(list(vector_dic.values()))
        preds = model_obj.predict(vectors)  # shape (n_releves, n_classes)
        top_idxs = preds.argmax(axis=1)  # top label index

        results = []
        for i, rid in enumerate(releve_ids):
            probs = preds[i]
            top3_idx = np.argsort(probs)[::-1][:3]
            top3_labels = encoder.inverse_transform(top3_idx)
            top3_probs = probs[top3_idx]

            result = {
                "releve_id": rid,
                "prediction": str(encoder.inverse_transform([top_idxs[i]])[0]),
                "name": lookup_readable_name(
                    str(encoder.inverse_transform([top_idxs[i]])[0]), thesaurus
                ),
                "top_1_probability": round(float(probs[top_idxs[i]]), 4),
                "top_3": [
                    {
                        "label": str(top3_labels[j]),
                        "name": lookup_readable_name(str(top3_labels[j]), thesaurus),
                        "probability": round(float(top3_probs[j]), 4),
                    }
                    for j in range(len(top3_labels))
                ],
            }
            results.append(result)

        return {"region": region, "target_type": target_type, "predictions": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/interpret")
async def interpret(
    region: str = Form(...),
    target_type: str = Form(...),
    file: UploadFile = File(...),
    steps: int = Form(50),
    top_n: int = Form(15),
):
    """
    Run Integrated Gradients per predicted class on the uploaded file and return a ZIP
    with Excel (3 sheets) and PNG for each class found in the predictions.
    """
    region = _normalize_region(region)
    target_type = target_type.lower()

    if region not in LOADED:
        raise HTTPException(status_code=400, detail=f"Unknown region '{region}'")
    if target_type not in LOADED[region]:
        raise HTTPException(
            status_code=400, detail=f"No '{target_type}' model for region '{region}'"
        )

    model_obj = LOADED[region][target_type]["model"]
    encoder = LOADED[region][target_type]["encoder"]
    species_universe = LOADED[region][target_type]["universe"]

    # read uploaded content and parse into DataFrame
    content = (await file.read()).decode("utf-8")
    df = pd.read_csv(
        io.StringIO(content),
        sep=",",
        header=None,
        names=["Releve_ID", "Recubrimiento", "Especie_id"],
    )

    # vectorize as in predict
    vector_dic, sp_to_remove, indices_dict = preprocess_and_vectorize(
        df, species_universe
    )
    if len(vector_dic) == 0:
        raise HTTPException(
            status_code=400, detail="No releves found after preprocessing."
        )

    # Build X_vector DataFrame and numpy array for the model
    vectors = np.array(list(vector_dic.values()))  # shape (n_samples, n_features)

    # try to get feature names: if species_universe is a list and matches length
    try:
        feature_names = species_universe
        if len(feature_names) != vectors.shape[1]:
            # fallback: use indices_dict keys or generic names
            feature_names = [f"f{i}" for i in range(vectors.shape[1])]
    except Exception:
        feature_names = [f"f{i}" for i in range(vectors.shape[1])]

    # get model predictions to group samples by predicted class
    preds = model_obj.predict(vectors)
    pred_classes = preds.argmax(axis=1)  # integer class indices

    # prepare in-memory zip
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        # iterate over unique predicted classes present in this upload
        unique_classes = np.unique(pred_classes)
        for class_idx in unique_classes:
            # find sample indices predicted as this class
            sample_idxs = np.where(pred_classes == class_idx)[0]
            if sample_idxs.size == 0:
                continue

            # compute IG for each sample of this predicted class
            all_attrs = []
            for si in sample_idxs:
                # build a 1 x features array or DataFrame depending on your integrated_gradients implementation
                sample_vector = vectors[si : si + 1]  # keep shape (1, n_features)
                # integrated_gradients should accept model, sample_vector, class_idx, steps and return numpy array of length n_features
                attr = integrated_gradients(
                    model_obj, sample_vector, int(class_idx), steps=steps
                )
                # ensure 1D
                attr = np.array(attr).reshape(-1)
                all_attrs.append(attr)

            if len(all_attrs) == 0:
                continue

            all_attrs_array = np.vstack(all_attrs)  # (n_samples_for_class, n_features)
            mean_attr = np.mean(all_attrs_array, axis=0)  # (n_features,)

            # Build DataFrames and produce excel + png for this class
            class_name = str(encoder.inverse_transform([int(class_idx)])[0])
            importance_df, top_positive, top_negative = make_feature_dfs(
                mean_attr, feature_names
            )

            # Excel bytes
            excel_bytes = excel_bytes_for_class(
                importance_df, top_positive, top_negative, class_name
            )
            excel_filename = f"{class_name}_feature_importance.xlsx"
            zf.writestr(f"excels/{excel_filename}", excel_bytes)

            # PNG bytes
            png_bytes = plot_topn_png_bytes(importance_df, class_name, top_n=top_n)
            png_filename = f"{class_name}_top{top_n}_features.png"
            zf.writestr(f"figures/{png_filename}", png_bytes)

        # optionally include a README
        readme = (
            "This archive contains interpretability outputs generated by Integrated Gradients.\n"
            "For each predicted class in the uploaded file, there is an Excel (3 sheets) and a PNG.\n"
        )
        zf.writestr("README.txt", readme)

    zip_buffer.seek(0)
    headers = {
        "Content-Disposition": f"attachment; filename=interpretability_{region}_{target_type}.zip"
    }
    return StreamingResponse(zip_buffer, media_type="application/zip", headers=headers)
