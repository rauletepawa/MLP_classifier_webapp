# SIVIM Relevé IA Classifier - Documentación Técnica Completa

## 📋 Índice
1. [Visión General](#visión-general)
2. [Arquitectura del Sistema](#arquitectura-del-sistema)
3. [Modelos de Machine Learning](#modelos-de-machine-learning)
4. [Backend (FastAPI)](#backend-fastapi)
5. [Frontend (React)](#frontend-react)
6. [Flujo de Datos](#flujo-de-datos)
7. [Interpretabilidad (IG)](#interpretabilidad-integrated-gradients)
8. [Deployment con Docker](#deployment-con-docker)
9. [Guía de Uso](#guía-de-uso)

---

## 🎯 Visión General

**SIVIM Relevé IA Classifier** es una aplicación web que clasifica inventarios vegetales (relevés fitosociológicos) en **asociaciones fitosociológicas** o **hábitats** utilizando redes neuronales multicapa (MLP). 

### Objetivo Principal
Automatizar la clasificación de relevés vegetales para distintas regiones de la Península Ibérica usando datos de especies con cobertura en escala Van der Maarel.

### Stack Tecnológico
- **Backend**: FastAPI + TensorFlow/Keras
- **Frontend**: React + Bootstrap
- **Deployment**: Docker + Docker Compose
- **ML**: Redes Neuronales Multicapa (MLP)
- **Interpretabilidad**: Integrated Gradients (IG)

---

## 🏗️ Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────┐
│                    USUARIO (Browser)                        │
└────────────────────┬────────────────────────────────────────┘
                     │
                     │ Upload .txt file + region + target
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              FRONTEND (React - Port 3000)                   │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  FileUploader Component                              │  │
│  │  - Selección región                                  │  │
│  │  - Selección target (association/habitat)            │  │
│  │  - Upload archivo .txt                               │  │
│  │  - Display resultados en tabla                       │  │
│  │  - Descarga CSV                                      │  │
│  │  - Interpretabilidad (IG)                            │  │
│  └──────────────────────────────────────────────────────┘  │
└────────────────────┬────────────────────────────────────────┘
                     │ HTTP POST
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              BACKEND (FastAPI - Port 8000)                  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Endpoints:                                          │  │
│  │  • POST /predict  → Clasificación                    │  │
│  │  • POST /interpret → Integrated Gradients            │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  MODEL REGISTRY (11 regiones x modelos)             │  │
│  │  ┌─────────────┬─────────────┬──────────────────┐   │  │
│  │  │ Model (.h5) │ Encoder     │ Species Universe │   │  │
│  │  │             │ (.pkl)      │ (.txt)           │   │  │
│  │  └─────────────┴─────────────┴──────────────────┘   │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  utils.py - Funciones Core:                         │  │
│  │  • preprocess_and_vectorize()                        │  │
│  │  • integrated_gradients()                            │  │
│  │  • make_feature_dfs()                                │  │
│  │  • plot_topn_png_bytes()                             │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 🧠 Modelos de Machine Learning

### Tipos de Modelos

#### 1. **Modelos de Asociación** (10 regiones)
Clasifican relevés en asociaciones fitosociológicas específicas por región.

#### 2. **Modelo de Hábitat** (Catalunya-Aragó)
Clasifica hábitats, disponible solo para Catalunya y Aragón.

### Cobertura Regional

| Región | Modelos Disponibles | Accuracy | Nº Clases | Nº Muestras |
|--------|---------------------|----------|-----------|-------------|
| **Catalunya-Aragó** | Association + Habitat | 82.3% / 85.4% | 553 / 351 | 24,465 / 21,715 |
| **Andalucía** | Association | 80.6% | 356 | 23,699 |
| **Balears** | Association | 96.0% | 14 | 540 |
| **Canaries** | Association | 94.2% | 31 | 1,484 |
| **Euskadi-Navarra-Rioja** | Association | 91.2% | 126 | 5,982 |
| **Extremadura-Castilla Mancha** | Association | 91.3% | 171 | 7,160 |
| **Madrid-Castilla León** | Association | 90.4% | 269 | 14,002 |
| **Pirineus** | Association | 84.2% | 303 | 20,087 |
| **Portugal** | Association | 90.8% | 144 | 5,589 |
| **Valencia-Murcia** | Association | 89.4% | 137 | 5,619 |
| **Iberia (Global)** | Association | 77.4% | 1,861 | 102,900 |

### Características de los Modelos

**Arquitectura**: MLP (Multilayer Perceptron)
- **Input**: Vectores de especies con cobertura Van der Maarel (escala 1-9)
- **Output**: Probabilidades para cada clase (asociación/hábitat)
- **Entrenamiento**: Datos filtrados (mínimo 10-20 muestras por clase)
- **Framework**: TensorFlow/Keras (.h5 format)

### Filtrado de Datos
- **Filtro 10**: Mínimo 10 muestras por asociación
- **Filtro 20**: Mínimo 20 muestras por asociación (mayor precision, menos clases)

### Componentes por Modelo

Cada modelo regional incluye **3 archivos**:

```
models/
├── {region}_model_1_associacio_10_filtered_van_der_marel_85_trained.h5
encoders/
├── {region}_label_encoder_associacio_model_1_10_filtered.pkl
species_universes/
├── {region}_species_universe.txt
```

1. **Modelo (.h5)**: Red neuronal entrenada
2. **Encoder (.pkl)**: Mapea índices a códigos de asociación/hábitat
3. **Species Universe (.txt)**: Lista de especies reconocidas por el modelo

---

## 🔧 Backend (FastAPI)

### Estructura de Archivos

```
backend/
├── main.py                 # API endpoints
├── utils.py                # Funciones de procesamiento y ML
├── pyproject.toml          # Dependencias Python (uv)
├── uv.lock                 # Lockfile de dependencias
├── Dockerfile             # Contenedor backend
├── models/                # Modelos .h5 (23 archivos)
├── encoders/              # Label encoders .pkl + thesaurus.json
├── species_universes/     # Universos de especies .txt
└── test_data/             # Datos de prueba
```

### Endpoint: `POST /predict`

**Función**: Clasifica relevés y retorna top-3 predicciones.

**Parámetros**:
- `region` (Form): Región geográfica (ej: "catalunya_arago", "andalucia")
- `target_type` (Form): "association" o "habitat"
- `file` (File): Archivo .txt con formato CSV sin header

**Formato de Entrada** (.txt):
```csv
Releve_ID,Recubrimiento,Especie_id
P-P00002,1,Achillea_odorata
P-P00002,5,Agrostis_capillaris
P-P00002,1,Artemisia_campestris
```

- **Releve_ID**: Identificador del inventario
- **Recubrimiento**: Cobertura Van der Maarel (1-9)
- **Especie_id**: Nombre científico (guión bajo en lugar de espacio)

**Respuesta JSON**:
```json
{
  "region": "catalunya_arago",
  "target_type": "association",
  "predictions": [
    {
      "releve_id": "P-P00002",
      "prediction": "0234",
      "name": "Festuco-Ononidetum striatae",
      "top_1_probability": 0.8532,
      "top_3": [
        {"label": "0234", "name": "Festuco-Ononidetum striatae", "probability": 0.8532},
        {"label": "0198", "name": "Aphyllantho-Brachypodietum ramosi", "probability": 0.0921},
        {"label": "0156", "name": "Helictotricho-Seslerietum", "probability": 0.0234}
      ]
    }
  ]
}
```

### Endpoint: `POST /interpret`

**Función**: Genera interpretabilidad usando Integrated Gradients (IG).

**Parámetros**:
- `region`, `target_type`, `file` (igual que /predict)
- `steps` (Form, default=50): Pasos de interpolación IG
- `top_n` (Form, default=15): Top N features a visualizar

**Respuesta**: ZIP file conteniendo:
```
interpretability_{region}_{target_type}.zip
├── README.txt
├── excels/
│   ├── {class_code}_feature_importance.xlsx  # 3 hojas por clase
│   └── ...
└── figures/
    ├── {class_code}_top15_features.png
    └── ...
```

**Excel (3 hojas)**:
1. **All_Features**: Todas las especies con attribution score
2. **Top_Positive**: Especies que favorecen la predicción
3. **Top_Negative**: Especies que desfavorecen la predicción

### Funciones Principales (utils.py)

#### `preprocess_and_vectorize(df, species_universe)`
Convierte relevés en vectores numéricos:
1. Filtra especies no presentes en el universo del modelo
2. Agrupa filas por Releve_ID
3. Crea vectores de longitud = #especies en universe
4. Asigna valores de cobertura a índices correspondientes

**Retorna**:
- `vector_dic`: {Releve_ID: numpy_array}
- `sp_to_remove`: Especies filtradas
- `indices_dict`: Rangos de filas por relevé

#### `integrated_gradients(model, x_input, class_index, steps=50)`
Implementa Integrated Gradients para explicabilidad:
1. Crea interpolación lineal entre baseline (ceros) y entrada
2. Calcula gradientes para cada paso
3. Promedia gradientes
4. Multiplica por diferencia entrada-baseline

**Retorna**: Array 1D de atribuciones por feature (especie)

#### `lookup_readable_name(label, thesaurus)`
Traduce códigos numéricos a nombres legibles usando `association_thesaurus.json`.

---

## 🎨 Frontend (React)

### Estructura

```
frontend/
├── src/
│   ├── App.js                    # Componente principal
│   ├── components/
│   │   └── FileUploader.js       # Componente core
│   ├── assets/
│   │   └── logo.png
│   └── App.css
├── public/
├── package.json
├── Dockerfile                    # Multi-stage build
└── nginx.conf                    # Config nginx
```

### Componente: FileUploader.js

**Estado**:
```javascript
- file: Archivo .txt seleccionado
- region: Región seleccionada
- targetType: "association" o "habitat"
- results: Array de predicciones
- loading: Booleano para UI
- interpreting: Booleano para IG
- steps: Pasos IG (default 50)
- topN: Top features IG (default 20)
```

**Funcionalidades**:

1. **handleUpload()**: 
   - Envía FormData a `/predict`
   - Muestra resultados en tabla
   - Timeout: 120 segundos

2. **downloadCSV()**:
   - Genera CSV client-side
   - Formato: Releve ID, Code, Name, Prob, Top3

3. **downloadInterpretabilityZip()**:
   - Llama `/interpret` con parámetros IG
   - Descarga ZIP automáticamente
   - Requiere confirmación (proceso lento)

**UI Bootstrap**:
- Select para región (11 opciones)
- Select para target (association/habitat condicional)
- Input file (.txt/.csv)
- Botones: Predict, Download CSV, Download IG
- Tabla responsive con resultados

### Variables de Entorno

**`.env`** (desarrollo local):
```bash
REACT_APP_API_URL=http://localhost:8000
```

**Docker Compose**:
- Backend: `http://backend:8000` (networking interno)
- Frontend usa nginx en puerto 80

---

## 🔄 Flujo de Datos

### Proceso de Predicción

```
1. Usuario selecciona región + target + archivo
                    ↓
2. Frontend: FormData → POST /predict
                    ↓
3. Backend: Lee archivo .txt
                    ↓
4. Backend: Parsea CSV → DataFrame pandas
                    ↓
5. utils.preprocess_and_vectorize()
   - Filtra especies no en universe
   - Agrupa por Releve_ID
   - Vectoriza (numpy arrays)
                    ↓
6. model.predict(vectors)
   - Calcula probabilidades
   - Shape: (n_releves, n_clases)
                    ↓
7. Selecciona top-3 por relevé
   - encoder.inverse_transform()
   - lookup_readable_name() con thesaurus
                    ↓
8. Retorna JSON con predicciones
                    ↓
9. Frontend: Renderiza tabla + permite descarga
```

### Proceso de Interpretabilidad

```
1. Usuario: Download Interpretability button
                    ↓
2. Frontend: FormData → POST /interpret
                    ↓
3. Backend: Vectoriza relevés (igual que predict)
                    ↓
4. Backend: Agrupa por clase predicha
                    ↓
5. Para cada clase única:
   ├─ Ejecuta integrated_gradients() por muestra
   ├─ Promedia atribuciones
   ├─ Genera Excel (3 hojas)
   └─ Genera PNG (top N features)
                    ↓
6. Crea ZIP en memoria con todos los archivos
                    ↓
7. StreamingResponse → descarga automática
```

---

## 📊 Interpretabilidad (Integrated Gradients)

### ¿Qué es Integrated Gradients?

Técnica de explicabilidad que calcula la **contribución de cada feature** (especie) a la predicción final.

### Algoritmo

```python
1. Baseline = vector de ceros (sin especies)
2. Input = vector del relevé real
3. Crear interpolación lineal:
   alphas = [0.0, 0.02, 0.04, ..., 1.0]  # 50 steps
   interpolated[i] = baseline + alpha[i] * (input - baseline)
4. Calcular gradientes para cada paso:
   grad[i] = ∂(output_class) / ∂(interpolated[i])
5. Promediar gradientes:
   avg_grad = mean(grad)
6. Attribution = (input - baseline) * avg_grad
```

### Interpretación de Resultados

**Attribution > 0**: La especie **favorece** la predicción de esa clase
**Attribution < 0**: La especie **desfavorece** la predicción

**Excel Output**:
- **All_Features**: Lista completa ordenada por |attribution|
- **Top_Positive**: Especies indicadoras de la clase
- **Top_Negative**: Especies que contraindican la clase

**PNG Output**: Gráfico de barras con top N especies (positivas y negativas)

---

## 🐳 Deployment con Docker

### Arquitectura Docker

```
docker-compose.yml
├── Service: backend
│   ├── Build: ./backend/Dockerfile
│   ├── Port: 8000:8000
│   ├── Volume: ./backend:/app (dev mount)
│   └── Network: app-network
│
└── Service: frontend
    ├── Build: ./frontend/Dockerfile (multi-stage)
    ├── Port: 3000:80
    ├── Depends: backend
    └── Network: app-network
```

### Backend Dockerfile

**Imagen base**: `python:3.11-slim`

**Pasos**:
1. Instala dependencias sistema (build-essential, openblas, curl)
2. Instala `uv` para gestionar dependencias
3. Instala numpy, scipy, pandas, scikit-learn primero
4. Sincroniza dependencias desde `uv.lock`
5. Copia código backend completo
6. Expone puerto 8000
7. CMD: `uvicorn main:app --host 0.0.0.0 --port 8000`

### Frontend Dockerfile (Multi-stage)

**Stage 1 - Build**:
- Imagen: `node:20`
- `npm install` + `npm run build`

**Stage 2 - Production**:
- Imagen: `nginx:alpine`
- Copia build/ a nginx html
- Copia nginx.conf custom
- Expone puerto 80

### Comandos Docker

```bash
# Build images
docker-compose build

# Start services (detached)
docker-compose up -d

# Ver logs
docker-compose logs -f

# Stop and remove
docker-compose down
```

**URLs**:
- Backend: http://localhost:8000
- Backend Docs: http://localhost:8000/docs
- Frontend: http://localhost:3000

---

## 📖 Guía de Uso

### Instalación Local (sin Docker)

**Instalar uv (una vez)**:
```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Backend**:
```bash
cd backend
uv venv venv
venv\Scripts\activate
uv sync
uvicorn main:app --reload
```

**Añadir dependencia**:
```bash
cd backend
uv add <paquete>
```

**Frontend**:
```bash
cd frontend
npm install
npm start
```

### Uso con Docker

```bash
# Desde raíz del proyecto
docker-compose build
docker-compose up -d
```
Acceder a http://localhost:3000

### Preparación de Datos

**Formato requerido**: CSV sin header, 3 columnas

```csv
Releve_ID,Cobertura,Especie
INV001,5,Quercus_ilex
INV001,3,Brachypodium_retusum
INV001,1,Thymus_vulgaris
INV002,7,Fagus_sylvatica
INV002,4,Ilex_aquifolium
```

**Escala Van der Maarel**:
- 1: <1% cobertura
- 2: 1-5%
- 3: 5-12%
- 5: 12-25%
- 7: 25-50%
- 9: >50%

**Nombres de especies**: 
- Usar guión bajo: `Quercus_ilex` (no `Quercus ilex`)
- Nomenclatura científica estándar

### Workflow Típico

1. **Seleccionar región** según procedencia geográfica del relevé
2. **Seleccionar target**: 
   - "association" para clasificación fitosociológica
   - "habitat" solo si región = Catalunya-Aragó
3. **Upload archivo** .txt con relevés
4. **Revisar predicciones** en tabla
5. **Descargar CSV** para análisis posterior
6. **Opcional**: Generar interpretabilidad (esperar 1-5 min)
7. **Analizar IG**: Excel con especies indicadoras por clase

### Limitaciones

- **Región obligatoria**: El modelo debe estar entrenado para la zona
- **Especies desconocidas**: Se filtran automáticamente
- **Hábitat**: Solo disponible para Catalunya-Aragó
- **Timeout**: Archivos muy grandes pueden exceder 120s
- **IG lento**: Proceso intensivo, evitar archivos con >100 relevés

---

## 🔑 Puntos Clave Técnicos

### MODEL_REGISTRY
Diccionario anidado que mapea:
```python
{region: {target_type: {model, encoder, universe}}}
```
Precargado al startup para evitar I/O en cada request.

### THESAURUS
JSON que traduce códigos numéricos (ej: "0234") a nombres legibles (ej: "Festuco-Ononidetum striatae").

### CORS
Backend permite `allow_origins=["*"]` para desarrollo. **Cambiar en producción**.

### Vectorización
Especies no en `species_universe` → descartadas.
Vector final = longitud del universe, valores = cobertura.

### Performance
- Modelos pequeños (Balears): 96% accuracy
- Modelos grandes (Iberia): 77.4% accuracy
- Trade-off: Especificidad regional vs. cobertura geográfica

---

## 📈 Métricas de Performance

### Precisión por Región (Filtro 10 muestras)

| Top Performers | Accuracy |
|----------------|----------|
| Balears | 94.4% |
| Canaries | 93.0% |
| Portugal | 91.3% |
| Euskadi-Navarra-Rioja | 89.5% |

### Observaciones
- **Regiones pequeñas** (Balears, Canaries): Mayor accuracy, menos clases
- **Regiones grandes** (Iberia, Catalunya-Aragó): Menor accuracy, más variabilidad
- **Promedio especies/relevé**: 12-22 especies según región

---

## 🛠️ Dependencias Principales

### Backend
```
tensorflow==2.x
fastapi==0.116.1
pandas==2.3.1
numpy==2.3.2
keras==3.11.1
openpyxl==3.1.5
matplotlib==3.10.7
uvicorn
```

### Frontend
```
react==19.2.0
axios==1.12.2
bootstrap==5.3.8
react-bootstrap==2.10.10
```

---

## 📝 Notas Finales

- **Mantenimiento**: Actualizar modelos al entrenar con nuevos datos
- **Escalabilidad**: Implementar queue system para IG si múltiples usuarios
- **Seguridad**: Validar inputs, limitar tamaño de archivos, implementar autenticación
- **Monitoreo**: Agregar logging de predicciones para análisis de uso
- **Testing**: Archivos de prueba en `backend/test_data/`

**Contacto**: Consultar repositorio GitHub para issues y actualizaciones.
