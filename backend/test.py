from fastapi import FastAPI, HTTPException, File, UploadFile, Form
import tensorflow as tf
import pandas as pd
import io
import json
import numpy as np

from utils import preprocess_and_vectorize  # your custom function


# Load both models and species universes
MODEL_PATHS = {
    "habitat": "models/CAT_ARG_model_1_20_filtered_van_der_marel_85_trained.h5",
    "association": "models/ESP_model_1_20_filtered_van_der_marel_85_trained.h5",
}

UNIVERSE_PATHS = {
    "habitat": "species_universes/sp_universe_matriEntreno10.txt",
    "association": "species_universes/universo_sp_releve_SIVIMIA-RED.txt",
}

target_type = "association"

if target_type not in ["habitat", "association"]:
    raise HTTPException(
        status_code=400, detail="target_type must be 'habitat' or 'association'."
    )

# Load appropriate species universe
with open(UNIVERSE_PATHS[target_type], "r") as f:
    species_universe = json.load(f)

# Load appropriate model
model = tf.keras.models.load_model(MODEL_PATHS[target_type])

# Read uploaded .txt file
content = "test_data/test_data.txt"

# Step 2: Convert bytes to string and parse with pandas

df = pd.read_csv(
    content,
    sep=",",
    header=None,
    names=["Releve_ID", "Recubrimiento", "Especie_id"],
)
print(df)
print(df["Especie_id"].unique())
print(list(species_universe.keys())[:10])
# Vectorize input
vector_dic, sp_to_remove, indices_dict = preprocess_and_vectorize(df, species_universe)
vectors = np.array(list(vector_dic.values()))

# Predict
predictions = model.predict(vectors)
print(predictions)
# Sort each row's prediction values (probabilities) in descending order
sorted_predictions = np.sort(predictions, axis=1)[:, ::-1]
print(sorted_predictions)

labels = predictions.argmax(axis=1)
print(labels)
# Select correct label mapping

# Prepare response
results = [
    {"releve_id": rid, target_type: label} for rid, label in zip(releve_ids, labels)
]

print({"predictions": results})
