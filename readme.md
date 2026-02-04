### 0. Install uv (once)

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 1. Creating environment

```
uv venv venv
```

### 2. Activate envirionment

```
venv\Scripts\activate

# if it does not work then try

Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\Activate.ps1

```

### 3. Install dependencies

```
uv sync
```

### 4. Add a new dependency

```
uv add <package>
```


---
### How to acces the code

Doubleclick the workspace file

---
### Run the API on LocalHost

Run this command on the terminal after activating the environment and installing the requirements to launch the API in localhost:

```
uvicorn main:app --reload
```

---
## Main.py

This is the main file of the App.

The API is built with FastAPI.

It is a very simple API that consist of a Post method where the users will upload a .txt with the relevé information. The Post method will vectorize and run a MultilayerPerceptron (Neural Network) on the processed .txt data (vectorized) and will return a json structured output with the habitat or the association corresponding to each relevé. 

### Loading paths

Here there are the different routes depending if the user selects that wants to do a '*association*' classification or a '*habitat*' classification:

```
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
```

If the user chooses '*association*' classification, it will be redirected to our BIGGEST model of all the associations of whole SPAIN.

If the user chooses '*habitat*' classification, will be redirected to a smaller model that is only able to classify relevés from **Catalonia** and **Aragon**. So we have to build a geographical verification for the data that we are classifying as 'habitat' because the model should not output habitats from releves from Andalucia or the Canary Islands, as it has not been trained for that.

### POST Method

In this POST method the user will upload the releve.txt file and will select wether if it wants to classify it using *habitat* or *association* as we explained before.

This function loads the corresponding **species_universe**, **model** and **encoder** depending of the user selection in *habitat* or *association*


```
@app.post("/predict")

async def predict(

    file: UploadFile = File(...),

    target_type: str = Form(...),  # must be either 'habitat' or 'association'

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

            pred_probs = predictions[i]  # shape: (num_classes,)

            top3_idx = np.argsort(pred_probs)[::-1][:3]  # indices of top-3 predictions

            top3_labels = encoder.inverse_transform(top3_idx)

            top3_probs = pred_probs[top3_idx]

  

            result = {

                "releve_id": rid,

                target_type: decoded_labels[i],

                "top_1_probability": round(

                    float(pred_probs[labels[i]]), 4

                ),  # round to 4 decimals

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
```

This post method reads the content of the .txt file and loads it into a dataframe that must follow this headers:

```
names=["Releve_ID", "Recubrimiento", "Especie_id"],
```

If the user uploads a .txt file with flipped columns the code will break

THE USER MUST UPLOAD THE .TXT FILE WITH COLUMNS IN THIS EXACT ORDER AND WITHOUT HEADERS

After this the preprocess_and_vectorize function transforms the .txt data into vectors, and save it in memory into a dictionary.

```
        vector_dic, sp_to_remove, indices_dict = preprocess_and_vectorize(

            df, species_universe

        )

  

        # Convert vector_dic to NumPy input

        releve_ids = list(vector_dic.keys())

        vectors = np.array(list(vector_dic.values()))

  

```

Then we get the lists of releve ids and the lists of releves vectors and we run the trained neural network (*model*) to make the corresponding predictions and we use the label encoder to decode the output.

```
  

        # Predict

        predictions = model.predict(vectors)

        labels = predictions.argmax(axis=1)
        # Select correct label mapping

        with open(ENCODER_PATHS[target_type], "rb") as f:

            encoder = pickle.load(f)

  

        decoded_labels = encoder.inverse_transform(labels)
```

Last but not least we structure the prediction results in a json

```
# Prepare detailed response with top-3 predictions

        results = []

        for i, rid in enumerate(releve_ids):

            pred_probs = predictions[i]  # shape: (num_classes,)

            top3_idx = np.argsort(pred_probs)[::-1][:3]  # indices of top-3 predictions

            top3_labels = encoder.inverse_transform(top3_idx)

            top3_probs = pred_probs[top3_idx]

  

            result = {

                "releve_id": rid,

                target_type: decoded_labels[i],

                "top_1_probability": round(

                    float(pred_probs[labels[i]]), 4

                ),  # round to 4 decimals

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
```

## Utils.py

Here we find 2 functions: 

```
def find_repetition_indices(lst):

    repetition_indices = {}

  

    current_start = 0

    current_element = None

  

    for i, element in enumerate(lst):

        if element != current_element:

            if current_element is not None:

                current_end = i - 1

                repetition_indices[current_element] = (current_start, current_end)

            current_start = i

            current_element = element

  

    # Handle the last repetition if the list ends with a repeated element

    if current_element is not None:

        current_end = len(lst) - 1

        repetition_indices[current_element] = (current_start, current_end)

  

    return repetition_indices

def preprocess_and_vectorize(df, sp_index_dic):

    sp_list = list(df["Especie_id"])

    # print(f"Type of sp_index_dic keys: {type(list(sp_index_dic.keys())[0])}")

    # print(f"Type of df Especie_id: {type(df['Especie_id'].iloc[0])}")

    values_to_remove = []

    for sp in df["Especie_id"]:

        if sp not in sp_index_dic.keys():

            values_to_remove.append(sp)

  

    df_filtered = df[~df["Especie_id"].isin(values_to_remove)]

    # print(df_filtered)

    indices_dict = find_repetition_indices(list(df_filtered["Releve_ID"]))

    sp_real_length = len(list(sp_index_dic.values()))

  

    vector_dic = {}

    for key, value in indices_dict.items():

        my_vector = np.zeros(sp_real_length)

        tuple_ = indices_dict[key]

        sp_id_list = list(df_filtered["Especie_id"])[tuple_[0] : tuple_[1] + 1]

  

        indices_to_set = [sp_index_dic[i] for i in sp_id_list]

        values_to_set = list(df_filtered["Recubrimiento"])[tuple_[0] : tuple_[1] + 1]

  

        my_vector[indices_to_set] = values_to_set

        vector_dic[key] = my_vector

  

    return vector_dic, values_to_remove, indices_dict
```

preprocess_and_vectorize is the main function that vectorizes the relevés dataframe that we obtain from a .txt file

### Test.py

Just some debuging i did to implement the code in the API

---
## Test_data

Those are some relevé .txt files to play with the API and check that works alright :)