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
from tempfile import TemporaryDirectory


app = FastAPI()

# Allow local React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to your domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Exact registry using the filenames you provided ----
MODEL_REGISTRY = {
    "catalunya_arago": {
        "habitat": {
            "model": "models/CAT_ARG_habitat_model_1_20_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/CAT_ARG_label_encoder_habitat_model_1_20_filtered.pkl",
            "universe": "species_universes/sp_universe_matriEntreno10.txt",
        },
        "association": {
            "model": "models/xarxa_Catalunya_Arago_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/xarxa_Catalunya_Arago_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/xarxa_Catalunya_Arago_species_universe.txt",
        },
    },
    "andalucia": {
        "association": {
            "model": "models/Xarxa_Andalucia_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_Andalucia_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_Andalucia_species_universe.txt",
        }
    },
    "balears": {
        "association": {
            "model": "models/Xarxa_Balears_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_Balears_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_Balears_species_universe.txt",
        }
    },
    "canaries": {
        "association": {
            "model": "models/xarxa_canaries_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/xarxa_canaries_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/xarxa_canaries_species_universe.txt",
        }
    },
    "euskadi_navarra_rioja": {
        "association": {
            "model": "models/Xarxa_euskadi_navarra_rioja_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_euskadi_navarra_rioja_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_euskadi_navarra_rioja_species_universe.txt",
        }
    },
    "extremadura_castilla_mancha": {
        "association": {
            "model": "models/xarxa_Extremadura_Castilla_mancha_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/xarxa_Extremadura_Castilla_mancha_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/xarxa_Extremadura_Castilla_mancha_species_universe.txt",
        }
    },
    "madrid_castilla_leon": {
        "association": {
            "model": "models/Xarxa_Madrid_Castilla_leon_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_Madrid_Castilla_leon_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_Madrid_Castilla_leon_species_universe.txt",
        }
    },
    "pirineus": {
        "association": {
            "model": "models/Xarxa_Pirineus_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_Pirineus_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_Pirineus_species_universe.txt",
        }
    },
    "portugal": {
        "association": {
            "model": "models/Xarxa_Portugal_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_Portugal_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_Portugal_species_universe.txt",
        }
    },
    "valencia_murcia": {
        "association": {
            "model": "models/xarxa_Valencia_murcia_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/xarxa_Valencia_murcia_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/xarxa_Valencia_murcia_species_universe.txt",
        }
    },
    "asturias-cantabria-galicia": {
        "association": {
            "model": "models/Xarxa_Galicia_Asturias-Cantabria_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_Galicia_Asturias-Cantabria_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_Galicia_Asturias-Cantabria_species_universe.txt",
        }
    },
    # Global Spanish association model (if you want a fallback)
    "iberia": {
        "association": {
            "model": "models/Xarxa_Iberia_model_1_associacio_10_filtered_van_der_marel_85_trained.h5",
            "encoder": "encoders/Xarxa_Iberia_label_encoder_associacio_model_1_10_filtered.pkl",
            "universe": "species_universes/Xarxa_Iberia_species_universe.txt",
        }
    },
}

# Preload models/encoders/universes at startup to avoid reloading every request
LOADED = {}

# load global thesaurus (mapping code -> readable name)
THESAURUS = {}
# ✅ Load thesaurus globally
THESAURUS_PATH = os.path.join("encoders", "association_thesaurus.json")

try:
    with open(THESAURUS_PATH, "r", encoding="utf-8") as f:
        THESAURUS = json.load(f)
        # normalize keys to strings
        THESAURUS = {str(k).strip(): v.strip() for k, v in THESAURUS.items()}
    print(f"✅ Loaded thesaurus from {THESAURUS_PATH} ({len(THESAURUS)} entries)")
except Exception as ex:
    THESAURUS = {}  # ✅ define it no matter what!
    print(f"⚠️ Failed to load thesaurus from {THESAURUS_PATH}: {ex}")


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
    region = region.lower()
    target_type = target_type.lower()

    if region not in LOADED:
        raise HTTPException(status_code=400, detail=f"Unknown region '{region}'")
    if target_type not in LOADED[region]:
        raise HTTPException(
            status_code=400,
            detail=f"No '{target_type}' model available for region '{region}'",
        )

    try:
        model_obj = LOADED[region][target_type]["model"]
        encoder = LOADED[region][target_type]["encoder"]
        species_universe = LOADED[region][target_type]["universe"]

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
                    str(encoder.inverse_transform([top_idxs[i]])[0]), THESAURUS
                ),
                "top_1_probability": round(float(probs[top_idxs[i]]), 4),
                "top_3": [
                    {
                        "label": str(top3_labels[j]),
                        "name": lookup_readable_name(str(top3_labels[j]), THESAURUS),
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
    region = region.lower()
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
    releve_ids = list(vector_dic.keys())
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
