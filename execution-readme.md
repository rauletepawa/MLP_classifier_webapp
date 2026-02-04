# Docker Image Execution Readme

## 1. Run the project with Docker Compose

START DOCKER DESTOP APPLICATION!!

From the repository root run (in the terminal):

# Build images (first time or after changes)
docker-compose build  
# Start services in background 
docker-compose up -d  
# See logs (optional) 
docker-compose logs -f  
# Stop and remove containers 
docker-compose down

> Note: the `docker-compose.yml` in this project maps Backend → port `8000` and Frontend → port `3000` on your machine.

---

## 2. Access the Backend and Frontend

- **Backend (FastAPI)**: `http://localhost:8000`
    
    - Open `http://localhost:8000/docs` to see the interactive FastAPI OpenAPI UI (if present).
        
- **Frontend (React)**: `http://localhost:3000`
    

When running services inside Docker Compose, the frontend is built to request the backend at the service name (`http://backend:8000`) — make sure the frontend build uses `REACT_APP_API_URL=http://backend:8000` (or set `REACT_APP_API_URL=http://localhost:8000` if you run frontend locally).

---

## 3. Structure of the input data

The backend expects a **CSV-like** text file (extension `.txt` or `.csv`) with **no header** and **three columns** in this exact order and in the **Van der Maarels Scale**:

`Releve_ID, Recubrimiento, Especie_id`

Example lines:

```
P-P00002,1,Achillea_odorata
P-P00002,5,Agrostis_capillaris
P-P00002,1,Artemisia_campestris
P-P00002,1,Cytisus_oromediterraneus
P-P00002,1,Dactylis_glomerata
P-P00002,5,Dianthus_carthusianorum
P-P00002,1,Eryngium_campestre
P-P00002,9,Euphorbia_cyparissias
```



- `Releve_ID` — identifier grouping rows that belong to the same sample/releve.
    
- `Recubrimiento` — coverage / numeric value (float).
    
- `Especie_id` — species code used to vectorize against the species universe.
    

The backend's `preprocess_and_vectorize` (in `utils.py`) converts these rows into per-releve feature vectors that match the chosen `species_universe`.

---

## 4. Brief summary of the main backend file

**File:** `main.py` (or `app.py`, whichever you use with `uvicorn`)

- **MODEL_REGISTRY**: a dictionary mapping region keys (e.g. `andalucia`, `catalunya_arago`) to file paths for:
    
    - Keras model (`.h5`)
        
    - encoder (`.pkl`)
        
    - species universe (JSON or newline list)
        
- **Startup preloading**: at FastAPI `startup` the app loads all registered models, encoders and species universes into a global `LOADED` dict so models are not reloaded per request.
    
- **Thesaurus**: loads `encoders/association_thesaurus.json` (mapping codes → readable names) into `THESAURUS`.
    
- **Endpoints**:
    
    - `POST /predict` — accepts `region`, `target_type`, and a `file` (multipart). Returns JSON with predictions per `Releve_ID`, top-1 code/name/probability and top-3 list.
        
    - `POST /interpret` — accepts `region`, `target_type`, `file`, optional `steps` and `top_n`. For each predicted class it runs **Integrated Gradients** (via `utils.integrated_gradients`), produces an Excel (3 sheets) and PNG per class, and returns a ZIP archive.
        
- **Utility dependency**: `utils.py` must implement the helper functions used by the API:
    
    - `preprocess_and_vectorize`, `integrated_gradients`, `make_feature_dfs`, `excel_bytes_for_class`, `plot_topn_png_bytes`, `lookup_readable_name`.
        
- **Errors**: raises HTTP errors for unknown region / missing target_type and returns 500 with exception message for unexpected errors.
    

**Important runtime note:** the `docker-compose` command uses `uvicorn main:app`. If your file is named `app.py` change the command to `uvicorn app:app` or rename the file to `main.py`.

---

## 5. Brief summary of the frontend file

**File:** `frontend/src/components/FileUploader.js`

- React functional component that:
    
    - Lets user choose a **region** and **target** (association/habitat), upload the `.txt/.csv` file, and call the backend.
        
    - Calls `POST /predict` using `FormData` and saves `res.data.predictions` into local state `results`.
        
    - Renders a table showing `Releve ID`, `Prediction Code`, `Readable Name`, `Top 1 Probability`, and `Top 3`.
        
    - Allows downloading the results as a client-side CSV.
        
    - Has interpretability controls (`IG steps`, `Top N`) and a button that calls `POST /interpret`, receiving a ZIP that is downloaded automatically.
        
- **Environment variable**:
    
    - `REACT_APP_API_URL` — should point to the backend API (e.g. `http://backend:8000` in Docker Compose, or `http://localhost:8000` for local dev).
        
- **Notes**:
    
    - The component uses both `axios` and `fetch` depending on the action; ensure CORS is allowed on backend (current backend allows `*`).
        
    - If running frontend inside Docker, build-time or runtime `REACT_APP_API_URL` must point to `http://backend:8000`.
        

---

## 6. Brief summary of the Dockerfiles & docker-compose

### `backend/Dockerfile` (typical contents)

- Base image: `python:3.x-slim` (or other).
    
- Installs system dependencies, installs `uv`, copies `requirements.txt` and runs `uv pip install -r requirements.txt`.
    
- Copies backend source (models, encoders, species_universes, `main.py`, `utils.py`).
    
- Default command: `uvicorn main:app --host 0.0.0.0 --port 8000`
    
- **Tip**: use `tensorflow-cpu` in `requirements.txt` if you don't need GPU.
    

### `frontend/Dockerfile` (multi-stage recommended)

- **Build stage**: Node image to run `npm ci` and `npm run build`.
    
- **Production stage**: Nginx image that serves the compiled `build/` folder.
    
- Compose uses `target: production-stage` to select the nginx stage.
    

### `docker-compose.yml`

- Two services:
    
    - `backend`
        
        - `build: ./backend`
            
        - `ports: ["8000:8000"]`
            
        - `volumes: - ./backend:/app` (development mount)
            
        - `command`: typically `uvicorn main:app --host 0.0.0.0 --port 8000 --reload` (remove `--reload` in production)
            
    - `frontend`
        
        - `build: ./frontend` (multi-stage)
            
        - `ports: ["3000:80"]`
            
        - `depends_on: - backend`
            
- Both services connected via `app-network` bridge so frontend inside Docker can call backend at `http://backend:8000`.
    

---

## Extra quick troubleshooting tips

- If the frontend cannot reach the backend when both run in Docker, ensure frontend was built with `REACT_APP_API_URL=http://backend:8000` (service name).
    
- If uvicorn fails to find `main:app`, change the compose `command` to `uvicorn app:app` if your file is `app.py`.
    
- If models fail to load, confirm the file paths in `MODEL_REGISTRY` match the files under `backend/models`, `backend/encoders`, and `backend/species_universes`.
    
- The interpretability endpoint can be slow — it runs Integrated Gradients synchronously and returns a ZIP when finished.