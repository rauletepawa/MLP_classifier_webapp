from fastapi import FastAPI, HTTPException, File, UploadFile, Form
import tensorflow as tf
import pandas as pd
import io
import json
import numpy as np
import pickle
from utils import preprocess_and_vectorize  # your custom function

app = FastAPI()

# Load both models and species universes
MODEL_PATHS = {
    "habitat": "models/CAT_ARG_model_1_20_filtered_van_der_marel_85_trained.h5",
    "association": "models/ESP_model_1_20_filtered_van_der_marel_85_trained.h5",
}

UNIVERSE_PATHS = {
    "habitat": "species_universes/sp_universe_matriEntreno10.txt",
    "association": "species_universes/universo_sp_releve_SIVIMIA-RED.txt",
}

ENCODER_PATHS = {
    "habitat": "encoders/CAT_ARG_label_encoder_habitat_model_1_20_filtered.pkl",
    "association": "encoders/ESP_label_encoder_ass_model_1_20_filtered.pkl",
}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    target_type: str = Form(...),  # must be either 'habitat' or 'association'
):
    if target_type not in ["habitat", "association"]:
        raise HTTPException(
            status_code=400, detail="target_type must be 'habitat' or 'association'."
        )

    try:
        # Load appropriate species universe
        with open(UNIVERSE_PATHS[target_type], "r") as f:
            species_universe = json.load(f)

        # Load appropriate model
        model = tf.keras.models.load_model(MODEL_PATHS[target_type])

        # Read uploaded .txt file
        content = (await file.read()).decode("utf-8")

        # Step 2: Convert bytes to string and parse with pandas

        df = pd.read_csv(
            io.StringIO(content),
            sep=",",
            header=None,
            names=["Releve_ID", "Recubrimiento", "Especie_id"],
        )
        # Vectorize input
        vector_dic, sp_to_remove, indices_dict = preprocess_and_vectorize(
            df, species_universe
        )

        # Convert vector_dic to NumPy input
        releve_ids = list(vector_dic.keys())
        vectors = np.array(list(vector_dic.values()))

        # Predict
        predictions = model.predict(vectors)
        labels = predictions.argmax(axis=1)

        # Select correct label mapping
        with open(ENCODER_PATHS[target_type], "rb") as f:
            encoder = pickle.load(f)

        decoded_labels = encoder.inverse_transform(labels)

        # Prepare detailed response with top-3 predictions
        results = []
        for i, rid in enumerate(releve_ids):
            pred_probs = predictions[i]  # shape: (num_classes,)
            top3_idx = np.argsort(pred_probs)[::-1][:3]  # indices of top-3 predictions
            top3_labels = encoder.inverse_transform(top3_idx)
            top3_probs = pred_probs[top3_idx]

            result = {
                "releve_id": rid,
                target_type: decoded_labels[i],
                "top_1_probability": round(
                    float(pred_probs[labels[i]]), 4
                ),  # round to 4 decimals
                "top_3": [
                    {
                        "label": top3_labels[j],
                        "probability": round(float(top3_probs[j]), 4),
                    }
                    for j in range(len(top3_labels))
                ],
            }
            results.append(result)
        return {"predictions": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
